"""One explicitly bound controlled efficiency task per process; no scheduler."""
import argparse
import json
import os
import platform
from pathlib import Path
import time

import torch

from .benchmark import benchmark, test_session
from .data import file_sha256
from .permissions import require_execution
from .profiling import PhaseRecorder


def _hardware(device):
    from importlib.metadata import version, PackageNotFoundError
    result = dict(pid=os.getpid(), device=str(device), Python=platform.python_version(),
                  platform=platform.platform(), CPU=platform.processor(), torch=str(torch.__version__),
                  CUDA=torch.version.cuda, threads=torch.get_num_threads(), TF32=False)
    try:
        result['torchvision'] = version('torchvision')
    except PackageNotFoundError:
        result['torchvision'] = None
    if torch.device(device).type == 'cuda':
        prop = torch.cuda.get_device_properties(device)
        result.update(GPU_name=prop.name, GPU_total_memory_bytes=prop.total_memory,
                      GPU_UUID=str(getattr(prop, 'uuid', 'unavailable_requires_preflight_receipt')))
    return result


def _receipt(path, *, diagnostic):
    if diagnostic:
        return dict(scope='synthetic_CPU_engineering_only', exclusive_GPU_certified=False)
    if path is None:
        raise ValueError('Controlled research timing requires an explicit exclusive hardware receipt')
    source = Path(path)
    r = json.loads(source.read_text(encoding='utf-8'))
    if (r.get('machine') != 'LA2' or r.get('exclusive') is not True
            or not r.get('GPU_UUID') or not r.get('driver_version') or not r.get('run_session_id')):
        raise ValueError('Receipt must identify LA2, GPU UUID, driver, exclusive reservation and run session')
    return dict(path=str(source.resolve()), sha256=file_sha256(source), contents=r,
                concurrent_processes_live_monitored_by_this_function=False)


def run_head_cost(run_dir, output, *, mode, batch_size=1, device='cuda', exclusive_receipt=None,
                  center_control=False, warmup=20, repeats=100, session_repeats=3, mc_samples=1000,
                  encoder=None,image_tensor=None,encoder_identity=None,mc_sensitivity=False):
    from .run_formal import _restore, _posterior, _rng
    from .evaluation import _DeterministicCenter
    if mode not in ('feature_calls','image_tensor_calls','full_test_session'):
        raise ValueError('Unknown cost mode')
    out, cfg, checkpoint, bank, adapter, x, y, dev = _restore(run_dir, device)
    diagnostic = cfg['diagnostic_only']
    require_execution('OOD', diagnostic=diagnostic, metadata=bank['metadata'], device=dev)
    binding = _receipt(exclusive_receipt, diagnostic=diagnostic)
    allowed_mc=[1,5,10,20,50,100,200,500,1000] if mc_sensitivity else [1000]
    if not diagnostic and (warmup != 20 or repeats != 100 or session_repeats != 3 or mc_samples not in allowed_mc):
        raise ValueError('Changed controlled budgets require a new protocol')
    target = Path(output).resolve()
    if target.exists():
        raise FileExistsError(target)
    if isinstance(batch_size, bool) or batch_size not in (1,2,4,8,16,32,64,128,256):
        raise ValueError('Use the prespecified resource-grid batch')
    if batch_size != 1 and adapter.method_id == 'BA' and not diagnostic:
        # No physical microbatch implementation yet: changing BA's logical draw
        # batch cannot stand in for a resource-matched throughput comparison.
        if batch_size != 256:
            raise ValueError('BA throughput requires logical batch256; smaller physical batching is not implemented')
    recorder = PhaseRecorder(dev)
    if adapter.method_id == 'LA' and not center_control:
        if not (out/'posterior_full.pt').exists():
            require_execution('posterior', diagnostic=diagnostic, metadata=bank['metadata'], device=dev)
        _posterior(out, cfg, bank, adapter, x, y, recorder, posterior_limit=None, batch_size=8)
    if center_control:
        if cfg['method'] != 'LA':
            raise ValueError('Same-center control requires the LA fitted center')
        adapter = _DeterministicCenter(adapter)
    features = bank['test_features'].to(dev)
    rng, seed = _rng(cfg['MC_seed'], cfg['method'], 'controlled_cost')
    if mode in ('feature_calls','image_tensor_calls'):
        inputs=features
        if mode=='image_tensor_calls':
            if not isinstance(encoder,torch.nn.Module) or image_tensor is None:
                raise ValueError('Image timing requires an explicitly bound frozen encoder and preprocessed tensors')
            identity=encoder_identity or {}
            if not diagnostic:
                fields=[k for k in ('backbone_weights_sha256','backbone_weight_manifest_sha256') if k in bank['metadata']]
                if not fields or any(identity.get(k)!=bank['metadata'][k] for k in fields):
                    raise ValueError('Image encoder weight provenance must match the fitted feature bank')
            inputs=torch.as_tensor(image_tensor,device=dev)
            if inputs.ndim!=4 or inputs.shape[1:]!=(3,224,224) or inputs.dtype!=torch.float32 or not torch.isfinite(inputs).all():
                raise ValueError('Require normalized finite FP32 image tensors [N,3,224,224]')
            encoder=encoder.to(dev).eval()
        elif encoder is not None or image_tensor is not None:
            raise ValueError('An encoder/image tensor cannot silently alter feature timing')
        if len(inputs) < batch_size:
            raise ValueError('Not enough actual rows for the declared batch; do not silently shrink')
        result = benchmark(adapter, inputs[:batch_size], generator=rng, mc_samples=mc_samples,
                           warmup=warmup, repeats=repeats, diagnostic=diagnostic, metadata=bank['metadata'],
                           encoder=encoder if mode=='image_tensor_calls' else None)
        result['encoder_identity']=encoder_identity if mode=='image_tensor_calls' else None
        result['encoder_files_verified_by_this_function']=False
    else:
        rows = []
        if session_repeats < 1:
            raise ValueError('Positive session repeat count required')
        for repeat in range(session_repeats):
            # Identical input/randomness across timing replicates, not new seeds.
            rng, _ = _rng(cfg['MC_seed'], cfg['method'], 'controlled_cost')
            with recorder.phase('full_test_session_%d'%repeat):
                p, cost = test_session(adapter, features, generator=rng, logical_batch=256,
                                       mc_samples=mc_samples)
            if not torch.isfinite(p).all():
                raise RuntimeError('Nonfinite full-session probabilities')
            rows.append(cost)
        times = sorted(r['wall_s'] for r in rows)
        result = dict(schema='LA_V3_CONTROLLED_FULL_SESSION', repeats=rows,
                      median_seconds=times[len(times)//2], min_seconds=min(times), max_seconds=max(times),
                      probabilities_saved=False, all_test_rows=len(features), logical_batch=256,
                      repeats_are_not_statistical_seeds=True, diagnostic_only=diagnostic)
    target.mkdir(parents=True, exist_ok=False)
    result.update(fit_checkpoint_sha256=file_sha256(out/'final_fit.pt'), bank_sha256=cfg['bank_sha256'],
                  exclusive_receipt=binding, hardware=_hardware(dev), same_LA_center_control=center_control,
                  setup_phases=recorder.records, source_run=str(out), MC_seed=seed,
                  single_task_fresh_process_required=True, mode=mode)
    result['independently_executed_MC_cost_condition']=bool(mc_sensitivity)
    result['MC']=mc_samples
    torch.save(result, target/'raw_cost.pt')
    summary = {k:v for k,v in result.items() if not isinstance(v,torch.Tensor)}
    summary['raw_cost_sha256'] = file_sha256(target/'raw_cost.pt')
    (target/'cost_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                    allow_nan=False)+'\n', encoding='utf-8')
    return summary


def run_fit_cost(bank_path, output, method, *, device='cuda', diagnostic=False,
                 exclusive_receipt=None, repeat_id, epochs=None, **fit_options):
    """One of three identical-stream fit replicates, plus LA setup if applicable."""
    from .training import fit
    from .run_formal import construct_posterior
    if repeat_id not in (1,2,3) or method not in ('CLAP','BA','LA'):
        raise ValueError('Prespecified controlled fitting: CLAP/BA/LA, repeats1/2/3')
    binding = _receipt(exclusive_receipt, diagnostic=diagnostic)
    report = fit(bank_path, output, method, device=device, diagnostic=diagnostic, epochs=epochs, **fit_options)
    post = construct_posterior(output, device=device) if method == 'LA' else None
    receipt = dict(schema='LA_V3_CONTROLLED_FIT_COST', repeat_id=repeat_id,
                   repeats_are_not_statistical_seeds=True, exclusive_receipt=binding,
                   fit_report_sha256=file_sha256(Path(output)/'fit_report.json'),
                   posterior_report=post, hardware=_hardware(device), diagnostic_only=diagnostic)
    (Path(output)/'controlled_cost_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,
                                                                      allow_nan=False)+'\n',encoding='utf-8')
    return receipt


def run_posterior_cost(run_dir, output, *, structure, repeat_id, device='cuda', exclusive_receipt=None,
                       factor_dtype='float64'):
    from .run_formal import _restore
    from .curvature import build_curvature, posterior_from_curvature, tensor_sha256
    from .ablation_runner import CONDITIONS
    from .resource_guard import PosteriorResourceGuard, ResourceFailure, full_storage_estimate
    out,cfg,_,bank,adapter,x,y,dev = _restore(run_dir,device,operation='posterior')
    if cfg['method'] != 'LA' or structure not in CONDITIONS or repeat_id not in (1,2,3):
        raise ValueError('Require LA, an explicit W03 condition and repeat1/2/3')
    diagnostic = cfg['diagnostic_only']
    require_execution('OOD',diagnostic=diagnostic,metadata=bank['metadata'],device=dev)
    receipt = _receipt(exclusive_receipt,diagnostic=diagnostic)
    target=Path(output).resolve(); target.mkdir(parents=True,exist_ok=False)
    st,topk,clip,decorrelate = CONDITIONS[structure]
    if factor_dtype not in ('float32','float64'):raise ValueError('Explicit factor_dtype required')
    dtype={'float32':torch.float32,'float64':torch.float64}[factor_dtype]
    guard=PosteriorResourceGuard(dev); recorder=PhaseRecorder(dev)
    report=dict(schema='LA_V3_CONTROLLED_POSTERIOR_COST',status='running',structure=structure,
        repeat_id=repeat_id,repetitions_are_not_training_seeds=True,diagnostic_only=diagnostic,
        exclusive_receipt=receipt,hardware=_hardware(dev),phases=recorder.records,
        center_sha256=tensor_sha256(adapter.prototypes),bank_sha256=cfg['bank_sha256'])
    report.update(factor_dtype=factor_dtype,
                  FP64_top3_cap_bridge_not_frozen_FP32_reference=structure=='legacy_top3_cap' and factor_dtype=='float64')
    try:
        if st=='full':
            guard.preflight(full_storage_estimate(adapter.prototypes.numel(),dtype,decorrelate=decorrelate),allocation_device=dev)
        with recorder.phase('direct_GGN_accumulation'):
            curvature=build_curvature(adapter,x.flatten(0,1),structure=st,topk=topk,
                clip_quantile=clip,accumulation_dtype=dtype,jacobian_dtype=dtype,resource_guard=guard)
        with recorder.phase('precision_factor_and_required_marginals'):
            posterior=posterior_from_curvature(curvature,prior_precision=10000.,jitter=1e-6,
                decorrelate=decorrelate,resource_guard=guard)
        guard.finish()
        report.update(status='cost_complete',curvature_phases=curvature.phases,
                      posterior_metadata=posterior.metadata,
                      setup_storage_diagnostics=curvature.metadata,
                      sampling_ready_factor_bytes=posterior.factor.numel()*posterior.factor.element_size())
    except (ResourceFailure,torch.cuda.OutOfMemoryError,MemoryError) as error:
        report.update(status='resource_failure',result_status='NA',quality_result=None,
                      resource_failure_reason=str(error),resource_failure_details=getattr(error,'details',None),
                      no_numerical_recipe_changed=True)
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error))
        raise
    finally:
        report['resource_guard']=guard.to_dict()
        (target/'cost_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,
                                                        allow_nan=False)+'\n',encoding='utf-8')
    return report


def run_scale_cost(output, *, method, dimensions, device='cuda', diagnostic=False,
                   exclusive_receipt=None, diagnostic_epochs=1, diagnostic_MC=None):
    """Frozen synthetic features for cost only. No ACC/calibration numbers."""
    from .registry import method_profile,make_adapter,initialize_adapter
    from .data import canonical_hash,epoch_plan
    from .curvature import tensor_sha256
    from .evaluation import _DeterministicCenter
    n,c,d,l,a=[int(dimensions[k]) for k in ('N','C','d','L','A')]
    if method not in ('CLAP','BA','LA','deterministic_same_LA_center') or min(n,c,d,l)<1 or a!=20 or n%c:
        raise ValueError('Require prespecified balanced synthetic dimensions and method')
    if not diagnostic:
        grids={'N':[10,20,40,80,160,320],'C':[10,20,50,100,200,500,1000],
               'd':[256,512,1024],'L':[1,5,10,20,50,100,200,500,1000]}
        allowed=[]
        for axis,values in grids.items():
            for value in values:
                row=dict(N=1000 if axis=='C' else 160,C=10,d=512,L=1000,A=20)
                row[axis]=value;allowed.append(row)
        if dimensions not in allowed:
            raise ValueError('Dimensions outside the prespecified one-axis scaling grid')
    require_execution('OOD',diagnostic=diagnostic,metadata={'synthetic_fixture':True},device=device)
    receipt=_receipt(exclusive_receipt,diagnostic=diagnostic)
    target=Path(output).resolve();target.mkdir(parents=True,exist_ok=False)
    dev=torch.device(device);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    g=torch.Generator().manual_seed(20261030)
    bank=dict(support_features=torch.randn(n,a,d,generator=g),support_labels=torch.arange(n)%c,
              text_prototypes=torch.randn(c,d,generator=g),logit_scale=torch.tensor(100.))
    features=torch.randn(256,d,generator=g).to(dev)
    base='LA' if method=='deterministic_same_LA_center' else method
    profile=method_profile(base,'eurosat',initialization_seed=21004,text_seed=21005)
    recorder=PhaseRecorder(dev)
    report=dict(schema='LA_V3_SYNTHETIC_COST_ONLY',status='running',method=method,
        dimensions=dimensions,diagnostic_only=diagnostic,scientific_quality_metrics_emitted=False,
        synthetic_seed=20261030,exclusive_receipt=receipt,hardware=_hardware(dev),phases=recorder.records,
        frozen_features_sha256=tensor_sha256(bank['support_features']),
        frozen_text_sha256=tensor_sha256(bank['text_prototypes']))
    try:
        with recorder.phase('initialization'):
            adapter=make_adapter(profile,bank['text_prototypes'],bank['logit_scale'],dev)
            x,y=initialize_adapter(adapter,bank,dev,profile=profile)
        optimizer=torch.optim.SGD(adapter.parameters(),lr=.1,momentum=.9,weight_decay=0)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=300)
        rng=torch.Generator().manual_seed(21003)
        with recorder.phase('fit'):
            for epoch in range(diagnostic_epochs if diagnostic else 300):
                for batch in epoch_plan(n,a,256,epoch,21001,21002):
                    i=torch.tensor([r[0] for r in batch],device=dev)
                    v=torch.tensor([r[1] for r in batch],device=dev)
                    optimizer.zero_grad(set_to_none=True)
                    loss=adapter.training_loss(x[i,v],y[i],epoch=epoch,total_epochs=300,
                        mc_samples=3 if base=='BA' else None,generator=rng)['loss']
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite synthetic fitting loss')
                    loss.backward();optimizer.step()
                scheduler.step()
        if base=='LA' and method!='deterministic_same_LA_center':
            with recorder.phase('posterior'):
                adapter.build_posterior(x.flatten(0,1),y.repeat_interleave(a),batch_size=8)
        if method=='deterministic_same_LA_center':adapter=_DeterministicCenter(adapter)
        report['controlled_calls']=benchmark(adapter,features,generator=rng,
            mc_samples=diagnostic_MC if diagnostic_MC is not None and diagnostic else l,
            warmup=1 if diagnostic else 20,repeats=2 if diagnostic else 100,
            diagnostic=diagnostic,metadata={'synthetic_fixture':True})
        torch.save(report['controlled_calls'],target/'raw_calls.pt')
        report['controlled_calls']={k:v for k,v in report['controlled_calls'].items() if not isinstance(v,torch.Tensor)}
        report.update(status='cost_complete',raw_calls_sha256=file_sha256(target/'raw_calls.pt'),
                      frozen_feature_reconstruction='seed20261030, torch version and CPU randn shape recorded; not a quality dataset')
    except (torch.cuda.OutOfMemoryError,MemoryError) as error:
        report.update(status='resource_failure',reason=str(error),quality_result=None)
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error))
        raise
    finally:
        (target/'cost_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,
                                                        allow_nan=False)+'\n',encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation', choices=['feature_calls','full_test_session','fit','posterior','scale'], required=True)
    p.add_argument('--output', required=True); p.add_argument('--run'); p.add_argument('--bank')
    p.add_argument('--method', choices=['CLAP','BA','LA','deterministic_same_LA_center']); p.add_argument('--repeat-id',type=int)
    p.add_argument('--device',default='cuda'); p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--exclusive-receipt'); p.add_argument('--center-control',action='store_true')
    p.add_argument('--structure');p.add_argument('--dimensions',help='JSON object with N/C/d/L/A for synthetic cost grid')
    p.add_argument('--mc-samples',type=int,default=1000);p.add_argument('--mc-sensitivity',action='store_true')
    a = p.parse_args()
    if a.operation == 'scale':
        if not a.method or not a.dimensions:p.error('scale needs --method --dimensions')
        r=run_scale_cost(a.output,method=a.method,dimensions=json.loads(a.dimensions),device=a.device,
                         exclusive_receipt=a.exclusive_receipt)
    elif a.operation == 'posterior':
        if not a.run or not a.structure or a.repeat_id is None:p.error('posterior needs --run --structure --repeat-id')
        r=run_posterior_cost(a.run,a.output,structure=a.structure,repeat_id=a.repeat_id,device=a.device,
                             exclusive_receipt=a.exclusive_receipt)
    elif a.operation == 'fit':
        if not a.bank or not a.method or a.repeat_id is None:
            p.error('fit needs --bank --method --repeat-id')
        r = run_fit_cost(a.bank,a.output,a.method,device=a.device,repeat_id=a.repeat_id,
                         exclusive_receipt=a.exclusive_receipt)
    else:
        if not a.run:
            p.error('head timing needs --run')
        r = run_head_cost(a.run,a.output,mode=a.operation,batch_size=a.batch_size,device=a.device,
                         exclusive_receipt=a.exclusive_receipt,center_control=a.center_control,
                         mc_samples=a.mc_samples,mc_sensitivity=a.mc_sensitivity)
    print(json.dumps({'operation':a.operation,'output':a.output,'diagnostic_only':r['diagnostic_only']}))


if __name__ == '__main__':
    main()
