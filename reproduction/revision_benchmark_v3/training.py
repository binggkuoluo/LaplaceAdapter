"""Profile-driven, resumable feature-head fitting; real runs require the gate."""
import json
import math
from pathlib import Path
import traceback

import torch

from .data import canonical_hash, epoch_plan, file_sha256
from .permissions import require_execution
from .profiling import PhaseRecorder
from .registry import METHODS, initialize_adapter, make_adapter, method_profile
from .state import parameter_inventory


def fit(bank_path, output_dir, method, *, device='cuda', epochs=None, diagnostic=False,
        batch_seed=21001, augmentation_seed=21002, mc_seed=21003,
        initialization_seed=21004, text_seed=21005, variant='main',
        adapter_options=None, train_view_count=20, resume=False, stop_after_epoch=None,
        materialize_max_bytes=None):
    from .run_formal import SCHEMA, PROTOCOL, _bank, _cpu, _device, _rng, _sources, _write, _research_bank
    if method not in METHODS:
        raise ValueError('Unknown method')
    bank_path, out = Path(bank_path).resolve(), Path(output_dir).resolve()
    bank, info, bank_sha = _bank(bank_path,materialize_max_bytes=materialize_max_bytes)
    dev = _device(device)
    require_execution('fit',diagnostic=diagnostic,metadata=bank['metadata'],device=dev)
    if not diagnostic:
        _research_bank(bank, info)
    if isinstance(train_view_count, bool) or train_view_count not in (1,5,10,20):
        raise ValueError('Train view count must be 1/5/10/20')
    if train_view_count != 20 and (method != 'LA' or variant != 'ablation'):
        raise ValueError('Changed training-view pool requires an explicit LA ablation')
    profile = method_profile(method, bank['manifest']['dataset'], initialization_seed=initialization_seed,
                             text_seed=text_seed,variant=variant,adapter_options=adapter_options)
    if variant == 'native_optimizer' and method == 'TaskRes_regular':
        profile['default_epochs'] = 200 if (bank['manifest'].get('shot') or 16) >= 8 else 100
    planned = profile['default_epochs']
    total = planned if epochs is None else epochs
    if isinstance(total,bool) or not isinstance(total,int) or total < 1:
        raise ValueError('Positive epoch budget required')
    if total != planned and not diagnostic:
        raise ValueError('Research epoch budget must match its prespecified profile')
    if stop_after_epoch is not None and (not diagnostic or not 0 < stop_after_epoch < total):
        raise ValueError('Early stop is a synthetic engineering-resume check only')
    profile['train_view_count'] = train_view_count
    config = dict(schema=SCHEMA,protocol_id=PROTOCOL,method=method,profile=profile,
                  diagnostic_only=bool(diagnostic),formal_results=not diagnostic,epochs=total,
                  schedule_total_epochs=planned,batch_size=256,dtype='float32',TF32=False,
                  bank_path=str(bank_path),bank_sha256=bank_sha,bank_validation=info,
                  bank_metadata=bank['metadata'],batch_seed=int(batch_seed),augmentation_seed=int(augmentation_seed),
                  MC_seed=int(mc_seed),initialization_seed=int(initialization_seed),text_seed=int(text_seed),
                  materialize_max_bytes=materialize_max_bytes,
                  test_used_during_fit=False,temperature=1.,selection='last_prespecified_epoch',source_hashes=_sources())
    config_sha=canonical_hash(config)
    if resume:
        previous=json.loads((out/'config.json').read_text(encoding='utf-8'))
        if canonical_hash(previous) != config_sha:
            raise ValueError('Resume requires the exact source/config/bank identity and schedule')
        saved=torch.load(out/'latest_fit.pt',map_location='cpu',weights_only=True)
        if saved['config_sha256'] != config_sha or saved['bank_sha256'] != bank_sha:
            raise ValueError('Resume checkpoint identity mismatch')
    else:
        out.mkdir(parents=True,exist_ok=False)
        _write(out/'config.json',config)
        saved=None
    recorder=PhaseRecorder(dev)
    report=dict(schema=SCHEMA,status='running',config_sha256=config_sha,diagnostic_only=bool(diagnostic),
                formal_results=not diagnostic,method=method,device=str(dev),torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda,epochs=[] if saved is None else saved['epoch_reports'],phases=recorder.records,
                resumed_from_epoch=0 if saved is None else saved['next_epoch'])
    try:
        with recorder.phase('method_initialization_and_full_support_statistics'):
            adapter=make_adapter(profile,bank['text_prototypes'],bank['logit_scale'],dev)
            x,y=initialize_adapter(adapter,bank,dev,profile=profile)
        free=bool(getattr(adapter,'training_free',False))
        native=bool(getattr(adapter,'uses_native_solver',False))
        spec=profile['optimizer']
        if free: optimizer=None
        elif native: optimizer=adapter.optimizer
        else:
            options={k:v for k,v in spec.items() if k!='name'}
            optimizer=getattr(torch.optim,spec['name'])(adapter.parameters(),**options)
        n,a,_=x.shape
        schedule=profile['scheduler']
        steps_per_epoch=math.ceil(n/256)
        if optimizer is None or native: scheduler=None
        elif schedule=='one_epoch_constant_warmup_then_cosine':
            base_lr=spec['lr']
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda e:
                1e-5/base_lr if e==0 else .5*(1+math.cos(math.pi*(e-1)/max(1,planned-1))))
        else:
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,T_max=planned*steps_per_epoch if schedule=='cosine_per_step_no_warmup' else planned)
        report['parameters']=parameter_inventory(adapter,optimizer)
        train_rng,derived=_rng(mc_seed,method,'training')
        report['training_MC_derived_seed']=derived
        usage=dict(original_support_images=n,cached_views=n*a,
                   available_reference_bank_rows=int(bank['support_features'].shape[0]*bank['support_features'].shape[1]),
                   image_presentations=0,text_presentations=0,
                   updates=0,epochs_completed=0,identical_common_image_stream=not(native or free),
                   shared_plan_hashes=[],actual_plan_hashes=[])
        start=0
        if saved is not None:
            adapter.load_state_dict(saved['model'],strict=True)
            if native: adapter.load_solver_state(saved['native_solver'])
            elif optimizer is not None: optimizer.load_state_dict(saved['optimizer'])
            if scheduler is not None: scheduler.load_state_dict(saved['scheduler'])
            train_rng.set_state(saved['training_MC_state'])
            usage=saved['training_usage']; start=saved['next_epoch']
            if start >= total: raise ValueError('Checkpoint already completed its epoch budget')

        def checkpoint(next_epoch, name):
            state=dict(schema=SCHEMA,method=method,config_sha256=config_sha,bank_sha256=bank_sha,
                       model=_cpu(adapter.state_dict()),optimizer=None if optimizer is None else _cpu(optimizer.state_dict()),
                       scheduler=None if scheduler is None else scheduler.state_dict(),training_MC_state=train_rng.get_state(),
                       native_solver=adapter.get_solver_state() if native else None,training_usage=usage.copy(),
                       next_epoch=next_epoch,epoch_reports=report['epochs'].copy(),diagnostic_only=bool(diagnostic))
            temp=out/(name+'.tmp')
            torch.save(state,temp); temp.replace(out/name)

        if free:
            recorder.status('fitting','not_applicable','Training-free cache construction measured in initialization')
        else:
            for epoch in range(start,total):
                plan=epoch_plan(n,min(a,train_view_count),256,epoch,batch_seed,augmentation_seed)
                shared_hash=canonical_hash(plan)
                with recorder.phase('fit_epoch_%04d'%(epoch+1)) as phase:
                    adapter.train(); sums=x.new_zeros(3); rows=texts=updates=0
                    if native:
                        result=adapter.native_step(epoch=epoch,total_epochs=planned)
                        sums=torch.stack([result[k].detach() for k in ('loss','ce','regularizer')])
                        rows=int(result['image_rows']); updates=1
                        actual_hash=canonical_hash(dict(order='original_major_all_selected_views',N=n,A=a))
                    else:
                        if profile['sampling']=='flatbank_Kceil_proxy':
                            # An explicit new reading-budget proxy, never certified historical replay.
                            rng=torch.Generator().manual_seed(int(canonical_hash([batch_seed,epoch,'flat_proxy'])[:15],16))
                            flat_order=torch.randperm(n*a,generator=rng)[:min(n*a,math.ceil(n/256)*256)]
                            batches=[flat_order[k:k+256] for k in range(0,len(flat_order),256)]
                            actual_hash=canonical_hash(flat_order.tolist())
                            records=[(x.flatten(0,1)[b.to(dev)],y.repeat_interleave(a)[b.to(dev)]) for b in batches]
                        else:
                            actual_hash=shared_hash
                            records=((x[torch.tensor([i for i,_ in batch],device=dev),
                                        torch.tensor([v for _,v in batch],device=dev)],
                                      y[torch.tensor([i for i,_ in batch],device=dev)]) for batch in plan)
                        for features,labels in records:
                            optimizer.zero_grad(set_to_none=True)
                            result=adapter.training_loss(features,labels,epoch=epoch,total_epochs=planned,
                                                         mc_samples=3 if method=='BA' else None,generator=train_rng)
                            if not torch.isfinite(result['loss']): raise RuntimeError('Nonfinite loss')
                            result['loss'].backward()
                            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in adapter.parameters()):
                                raise RuntimeError('Nonfinite training gradient')
                            optimizer.step()
                            if schedule=='cosine_per_step_no_warmup': scheduler.step()
                            count=len(labels); rows+=count; updates+=1
                            texts+=int((getattr(adapter,'last_training_usage',None) or {}).get('text_rows',0))
                            sums+=torch.stack([result[k].detach() for k in ('loss','ce','regularizer')])*count
                        sums/=rows
                        if schedule!='cosine_per_step_no_warmup': scheduler.step()
                    values=sums.cpu().tolist()
                    if not all(math.isfinite(v) for v in values): raise RuntimeError('Nonfinite epoch')
                    phase.update(image_presentations=rows,text_presentations=texts,optimizer_updates=updates)
                usage['image_presentations']+=rows; usage['text_presentations']+=texts; usage['updates']+=updates
                usage['epochs_completed']=epoch+1
                usage['shared_plan_hashes'].append(shared_hash); usage['actual_plan_hashes'].append(actual_hash)
                report['epochs'].append(dict(epoch_one_based=epoch+1,loss=values[0],ce=values[1],regularizer=values[2],
                                             image_presentations=rows,text_presentations=texts,updates=updates,
                                             shared_plan_hash=shared_hash,executed_plan_hash=actual_hash,
                                             optimizer_lr_after_epoch=optimizer.param_groups[0]['lr']))
                if epoch+1 in profile['checkpoint_epochs']:
                    with recorder.phase('checkpoint_IO_epoch_%04d'%(epoch+1)): checkpoint(epoch+1,'fit_epoch_%04d.pt'%(epoch+1))
                if (epoch+1)%25==0 or epoch+1==total or epoch+1==stop_after_epoch:
                    with recorder.phase('latest_checkpoint_IO'): checkpoint(epoch+1,'latest_fit.pt')
                if epoch+1==stop_after_epoch:
                    report.update(status='fit_paused_engineering',training_usage=usage)
                    _write(out/'fit_report.json',report); return report
        usage['shared_plan_sha256']=canonical_hash(usage['shared_plan_hashes'])
        usage['actual_stream_sha256']=canonical_hash(usage['actual_plan_hashes'])
        report['training_usage']=usage
        report['fit_compute_wall_s']=sum(p['wall_s'] for p in recorder.records if p['phase'].startswith('fit_epoch_'))
        report['fit_time_scope']='this_execution_segment_only' if resume else 'complete_fit'
        with recorder.phase('final_training_checkpoint_export_excluded_from_fit_time'):
            checkpoint(usage['epochs_completed'],'final_fit.pt')
        report.update(status='fit_complete',checkpoint_sha256=file_sha256(out/'final_fit.pt'),
                      checkpoint_bytes=(out/'final_fit.pt').stat().st_size,evaluation_required=True,posterior_required=method=='LA')
        report['snapshot_sha256']={p.name:file_sha256(p) for p in out.glob('fit_epoch_*.pt')}
        if _sources()!=config['source_hashes']: raise RuntimeError('Source changed during fitting')
        _write(out/'fit_report.json',report)
        return report
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        _write(out/'fit_report.json',report)
        raise
