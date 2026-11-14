"""Explicit original-training-support ECE10 temperature selection.

The addon is separate from the immutable twenty-view training bank. Every
original support image has one deterministic test-transform feature and one
objective vote. Selection and final prediction retain native per-draw operators.
No old historical-temperature record or held-out calibration contract is forged.
"""
import argparse
import copy
from decimal import Decimal
import json
import math
from .portable_paths import records_root
from pathlib import Path
import traceback

import torch

from .curvature import tensor_sha256
from .data import canonical_hash,file_sha256,validate_bank
from .metrics import calibration,evaluate
from .permissions import require_execution
from .sessions import predict_session,_state_identity

ADDON_SCHEMA='LA_TRAIN_SUPPORT_DETERMINISTIC_FEATURES_V1'
SELECTION_SCHEMA='LA_TRAIN_SUPPORT_ECE10_TEMPERATURE_SELECTION_V2'
PROTOCOL_SCHEMA='LA_THREE_TEMPERATURE_TRAIN_SUPPORT_ECE_V2'
PROTOCOL_SHA256='abde825788652db10d4eb186534cc32c7bedac45876c5fec6b7f8d35ab7ca116'
T_GRID=tuple(float(Decimal(index)/Decimal(20)) for index in range(1,31))+(2.,3.,5.,10.)
OBJECTIVE='equal_original_weight_ECE10_percent_fixed_width_bins'
TIE_ABSOLUTE=1e-12
ROLE='train_support_selection'


def _write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def _sources():
    package=Path(__file__).parent
    files={p.relative_to(package).as_posix():file_sha256(p) for p in sorted(package.rglob('*.py'))
           if '__pycache__' not in p.parts}
    return {'files':files,'sha256':canonical_hash(files)}


def _protocol():
    path=records_root(Path(__file__).resolve().parent.parent)/'execution_tracking/temperature_search_20261031/three_temperature_protocol_20261031_ECE10_v2.json'
    document=json.loads(path.read_text(encoding='utf-8'))
    selection=document.get('selection',{})
    if (document.get('schema')!=PROTOCOL_SCHEMA or file_sha256(path)!=PROTOCOL_SHA256
            or selection.get('candidate_temperatures')!=list(T_GRID) or selection.get('candidate_count')!=34
            or selection.get('objective')!='minimize_training_support_ECE' or selection.get('ECE_bins')!=10
            or selection.get('tie_absolute_ECE_tolerance')!=TIE_ABSOLUTE):
        raise ValueError('Explicit finalized train-support ECE protocol is required')
    return {'path':str(path),'sha256':file_sha256(path),'schema':PROTOCOL_SCHEMA}


def make_support_addon(bank,features,bank_sha256):
    """Pure constructor; does not encode images or fit/search anything."""
    result={'schema':ADDON_SCHEMA,'role':ROLE,'features':torch.as_tensor(features).detach().cpu().clone(),
            'labels':bank['support_labels'].detach().cpu().clone(),
            'sample_ids':[row['id'] for row in bank['manifest']['support']],
            'support_rows':copy.deepcopy(bank['manifest']['support']),
            'source_bank_sha256':bank_sha256,'manifest_identity_hash':bank['manifest']['identity_hash'],
            'source_weights_sha256':bank['metadata']['backbone_weights_sha256'],
            'test_transform':bank['metadata']['test_transform'],
            'test_transform_source_sha256':file_sha256(Path(__file__).parent/'build_bank.py'),
            'support_feature_kind':'deterministic_test_transform_per_original',
            'samples_are_original_images_not_augmented_rows':True,
            'each_original_objective_weight':1.,'extra_labels_used':0,
            'metadata':{'synthetic_fixture':bank['metadata'].get('synthetic_fixture',False)}}
    result['validation']=validate_support_addon(result,bank,bank_sha256)
    return result


def validate_support_addon(addon,bank,bank_sha256):
    if addon.get('schema')!=ADDON_SCHEMA or addon.get('role')!=ROLE:
        raise ValueError('Explicit original-training-support addon required')
    manifest=bank['manifest'];rows=manifest['support'];ids=[row['id'] for row in rows]
    if (addon.get('source_bank_sha256')!=bank_sha256 or addon.get('manifest_identity_hash')!=manifest['identity_hash']
            or addon.get('sample_ids')!=ids or addon.get('support_rows')!=rows
            or len(ids)!=len(set(ids))):
        raise ValueError('Addon bank/original-support identities or row order differ')
    forbidden={row['id'] for role in ('test','validation','calibration') for row in manifest.get(role,[])}
    if set(ids)&forbidden:raise ValueError('Training-support selection overlaps forbidden test/validation/calibration IDs')
    x,y=addon['features'],addon['labels'];d=bank['text_prototypes'].shape[1]
    if (not isinstance(x,torch.Tensor) or x.dtype!=torch.float32 or x.shape!=(len(ids),d)
            or not torch.isfinite(x).all() or (x.norm(dim=-1)==0).any()
            or not isinstance(y,torch.Tensor) or y.dtype!=torch.int64 or y.shape!=(len(ids),)
            or not torch.equal(y.cpu(),bank['support_labels'].cpu())):
        raise ValueError('Addon must contain one finite raw float32 feature and exact label per original support image')
    if (addon.get('source_weights_sha256')!=bank['metadata']['backbone_weights_sha256']
            or addon.get('test_transform')!=bank['metadata']['test_transform']
            or addon.get('test_transform_source_sha256')!=file_sha256(Path(__file__).parent/'build_bank.py')
            or addon.get('support_feature_kind')!='deterministic_test_transform_per_original'
            or addon.get('samples_are_original_images_not_augmented_rows') is not True
            or addon.get('each_original_objective_weight')!=1. or addon.get('extra_labels_used')!=0):
        raise ValueError('Addon encoder/transform/original-image weighting differs')
    if bank['metadata'].get('synthetic_fixture') is not True:
        if any(not isinstance(row.get('image_sha256'),str) or len(row['image_sha256'])!=64 for row in rows):
            raise ValueError('Real support addon requires original image SHA identities')
    result={'N':len(ids),'d':d,'ids_sha256':canonical_hash(ids),'labels_sha256':tensor_sha256(y),
            'feature_sha256':tensor_sha256(x),'support_rows_sha256':canonical_hash(rows),
            'source_bank_sha256':bank_sha256,'manifest_identity_hash':manifest['identity_hash'],
            'role':ROLE,'extra_labels_used':0,'one_vote_per_original':True}
    if 'validation' in addon and addon['validation']!=result:
        raise ValueError('Saved addon validation differs from actual feature/ID/label bytes')
    return result


def build_support_addon(bank_path,output_dir,*,weights,clip_source,device='cuda',batch_size=128):
    """Explicit real-image encoder entry; never called by imports or inventory."""
    from .build_bank import block_network,make_transforms
    from .backbones import load_backend
    from .ood_data import SourceImageReader
    from .source_identity import hash_rows
    bank_path=Path(bank_path);out=Path(output_dir)
    if out.exists():raise FileExistsError(out)
    bank=torch.load(bank_path,map_location='cpu',weights_only=True);validate_bank(bank)
    require_execution('predict',diagnostic=False,metadata=bank['metadata'],device=device)
    if bank['metadata'].get('synthetic_fixture') is True:raise ValueError('Real addon extraction cannot use fixture bank')
    expected=bank['metadata']['backbone_weights_sha256']
    if file_sha256(weights)!=expected or file_sha256(Path(clip_source)/'trainers/adapters.py')!=bank['metadata']['CLAP_source_sha256']:
        raise ValueError('Addon encoder/CLAP source differs from original bank')
    rows=bank['manifest']['support'];actual=hash_rows(rows,bank['manifest']['image_root'])
    if actual!=rows:raise ValueError('Original support byte identity differs')
    block_network();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    backend=load_backend('clip',weights=weights,device=device,clip_source=clip_source,expected_weights_sha256=expected)
    _,transform=make_transforms(backend,'clip');reader=SourceImageReader(bank['manifest']['image_root'])
    values=[]
    try:
        with torch.no_grad():
            for start in range(0,len(rows),batch_size):
                pixels=torch.stack([transform(reader(row)) for row in rows[start:start+batch_size]]).to(device)
                values.append(backend.encode_image(pixels).float().cpu())
    finally:reader.close()
    addon=make_support_addon(bank,torch.cat(values),file_sha256(bank_path));addon['source_identity']=_sources()
    out.mkdir(parents=True,exist_ok=False);path=out/'support_deterministic_features.pt';torch.save(addon,path)
    report={'schema':ADDON_SCHEMA,'status':'passed','path':str(path),'sha256':file_sha256(path),
            'source_bank_path':str(bank_path),'source_bank_sha256':file_sha256(bank_path),
            'validation':addon['validation'],'source_identity':addon['source_identity'],
            'model_fitting_performed':False,'temperature_search_performed':False}
    _write_new(out/'addon_report.json',report);return report


def choose_temperature(rows):
    if not rows or len({row['temperature'] for row in rows})!=len(rows):
        raise ValueError('Unique finite candidate temperature scores required')
    for row in rows:
        if not math.isfinite(float(row['temperature'])) or row['temperature']<=0 or not math.isfinite(float(row['ece10_percent'])):
            raise ValueError('Nonfinite temperature/ECE stops selection without fallback')
    best=min(float(row['ece10_percent']) for row in rows)
    tied=[row for row in rows if float(row['ece10_percent'])-best<=TIE_ABSOLUTE]
    return min(tied,key=lambda row:(abs(float(row['temperature'])-1.),float(row['temperature'])))


def _draw_signature(session):
    receipt=session['rng_receipt']
    return {'initial_state_sha256':receipt['initial_state_sha256'],
            'final_state_sha256':receipt['final_state_sha256'],
            'actual_delta_sha256':receipt.get('actual_delta_sha256'),
            'global_noise_sha256':receipt.get('global_LA_draw',{}).get('maximum_noise_sha256'),
            'BA_batches':[{key:row.get(key) for key in ('partition','logical_batch_start','logical_batch_count',
                          'sample_ids_sha256','maximum_noise_sha256','MC_initial_state_sha256','MC_final_state_sha256')}
                          for row in receipt.get('batch_draws',[])]}


@torch.no_grad()
def evaluate_grid(adapter,features,labels,ids,*,generator,grid=T_GRID,mc_samples=1000,
                  logical_batch=256,draw_chunk_size=64,diagnostic=False):
    grid=tuple(float(value) for value in grid)
    if (grid!=T_GRID or mc_samples!=1000 or logical_batch!=256 or draw_chunk_size!=64) and not diagnostic:
        raise ValueError('Formal support search requires exactly34 grid candidates/L1000/batch256/chunk64')
    if not grid or len(set(grid))!=len(grid) or 1. not in grid or any(not math.isfinite(t) or t<=0 for t in grid):
        raise ValueError('Unique positive fixed grid including T1 required')
    if not isinstance(diagnostic,bool) or not isinstance(generator,torch.Generator):raise ValueError('Explicit diagnostic/private RNG required')
    x,y=torch.as_tensor(features),torch.as_tensor(labels)
    if x.ndim!=2 or y.dtype!=torch.int64 or y.shape!=(len(x),) or len(ids)!=len(x) or len(set(ids))!=len(ids):
        raise ValueError('One feature/label/ID per original support image required')
    if not torch.isfinite(x).all() or (x.norm(dim=-1)==0).any():raise ValueError('Invalid support selection features')
    state_before=_state_identity(adapter);initial=generator.get_state().clone();reference=None;rows=[];sessions={}
    for temperature in grid:
        generator.set_state(initial)
        session=predict_session(adapter,{'train_support_selection':{'features':x,'labels':y,'ids':list(ids),'role':ROLE}},
                                generator=generator,mc_samples=mc_samples,logical_batch=logical_batch,
                                temperature=temperature,draw_chunk_size=draw_chunk_size)
        signature=_draw_signature(session)
        if reference is None:reference=signature
        elif signature!=reference:raise RuntimeError('Actual MC draws/RNG changed across candidate temperatures')
        item=session['partitions']['train_support_selection'];p=item['probabilities'].double().cpu().numpy()
        target=y.cpu().numpy();scores=evaluate(p,target,sample_ids=list(ids),bins=10,include_curve=False,include_per_class=False)
        row={'temperature':temperature,'ece10_percent':scores['ece_percent'],'nll':scores['nll'],
             'aece10_percent':scores['aece_percent'],'brier_sum_classes':scores['brier_sum_classes'],
             'accuracy_percent':scores['accuracy_percent'],'selection_count':len(ids),
             'selection_role':ROLE,'original_objective_weight':1.,
             'draw_signature_sha256':canonical_hash(signature)}
        if any(not math.isfinite(float(row[key])) for key in ('ece10_percent','nll','aece10_percent','brier_sum_classes','accuracy_percent')):
            raise RuntimeError('Nonfinite support candidate metric stops selection')
        rows.append(row)
        if temperature==1.:sessions['T1']=session
        chosen=choose_temperature(rows)
        if chosen['temperature']==temperature:sessions['selected']=session
        if _state_identity(adapter)!=state_before:raise RuntimeError('Adapter state changed during support search')
    chosen=choose_temperature(rows)
    # A later near-tie can change the preferred candidate back to an earlier T;
    # replay the chosen one with the same exact initial RNG, without reselection.
    if sessions['selected']['metadata']['temperature']!=chosen['temperature']:
        generator.set_state(initial)
        sessions['selected']=predict_session(adapter,{'train_support_selection':{'features':x,'labels':y,'ids':list(ids),'role':ROLE}},
            generator=generator,mc_samples=mc_samples,logical_batch=logical_batch,temperature=chosen['temperature'],draw_chunk_size=draw_chunk_size)
        if _draw_signature(sessions['selected'])!=reference:raise RuntimeError('Chosen-T replay actual draws differ')
    return {'schema':SELECTION_SCHEMA,'status':'selection_complete','objective':OBJECTIVE,
            'selected_temperature':chosen['temperature'],'selected_ece10_percent':chosen['ece10_percent'],
            'selected_nll_diagnostic':chosen['nll'],'grid_metrics':rows,'grid':list(grid),'grid_sha256':canonical_hash(list(grid)),
            'boundary_hit':chosen['temperature'] in (min(grid),max(grid)),'tie_absolute_ece_percent':TIE_ABSOLUTE,
            'tie_rule':'absolute_ECE10_1e-12_then_nearest_T1_then_smaller_T',
            'selection_role':ROLE,'selection_count':len(ids),'extra_labels_used':0,'MC_samples':mc_samples,
            'logical_batch':logical_batch,'draw_chunk_size':draw_chunk_size,'draw_signature':reference,
            'same_actual_draws_across_all_temperatures':True,'adapter_state_before_sha256':state_before,
            'adapter_state_after_sha256':_state_identity(adapter),'adapter_state_unchanged':True,
            'selection_session_at_T1':sessions['T1'],'selected_session':sessions['selected'],
            'test_or_OOD_used_for_selection':False,'output_temperature_scaling':False}


def select_run(run_dir,addon_path,*,device='cuda',output_name='train_support_ece10_v2',mc_samples=1000,predictor='primary',retention_mode='full'):
    from .run_formal import _restore,_posterior,_rng
    from .profiling import PhaseRecorder
    if retention_mode not in ('full','metrics_compact_v1'):raise ValueError('Explicit known output retention mode required')
    out,config,checkpoint,bank,adapter,x,y,dev=_restore(run_dir,device)
    if retention_mode=='metrics_compact_v1' and bank['manifest']['dataset']!='imagenet':raise ValueError('Compact mode requires an explicitly authorized new ImageNet task')
    if predictor not in ('primary','deterministic_same_LA_center') or (predictor!='primary' and config['method']!='LA'):
        raise ValueError('Only LA exposes its separately tuned same-center deterministic control')
    source_before=_sources()
    if not config['diagnostic_only'] and mc_samples!=1000:raise ValueError('Formal support search retains L1000')
    if Path(output_name).name!=output_name:raise ValueError('Selection output must be a fresh run child')
    target=out/output_name;target.mkdir(exist_ok=False)
    report={'schema':SELECTION_SCHEMA,'status':'running','method':config['method']}
    try:
        addon_path=Path(addon_path);addon=torch.load(addon_path,map_location='cpu',weights_only=True)
        addon_info=validate_support_addon(addon,bank,config['bank_sha256'])
        recorder=PhaseRecorder(dev)
        posterior=None
        if config['method']=='LA':posterior=_posterior(out,config,bank,adapter,x,y,recorder,batch_size=8)
        active_adapter=adapter
        if predictor=='deterministic_same_LA_center':
            from .evaluation import _DeterministicCenter
            active_adapter=_DeterministicCenter(adapter)
        checkpoint_sha=file_sha256(out/'final_fit.pt');bank_sha=file_sha256(config['bank_path'])
        rng,derived=_rng(config['MC_seed'],config['method'],'temperature_selection'+('_same_LA_center' if predictor!='primary' else ''))
        with recorder.phase('training_support_temperature_grid'):
            from .temperature_reuse import evaluate_grid as evaluate_reused_grid
            result=evaluate_reused_grid(active_adapter,addon['features'].to(dev),addon['labels'],addon['sample_ids'],
                generator=rng,mc_samples=mc_samples,diagnostic=config['diagnostic_only'])
        sessions={'selection_T1':result.pop('selection_session_at_T1'),'selected':result.pop('selected_session')}
        selection_storage=None
        if retention_mode=='full':torch.save(sessions,target/'selection_sessions.pt')
        else:
            from .compact_retention import save_support
            selection_storage=save_support(target/'compact_selection_state.pt',sessions)
        if _sources()!=source_before:raise RuntimeError('S4 source changed during support selection')
        report=dict(result,method=config['method'],predictor=predictor,config_sha256=canonical_hash(config),
                    checkpoint_sha256=checkpoint_sha,source_bank_sha256=bank_sha,
                    manifest_identity_hash=bank['manifest']['identity_hash'],addon_path=str(addon_path.resolve()),
                    addon_sha256=file_sha256(addon_path),addon_validation=addon_info,
                    fit_source_hashes=config['source_hashes'],selection_source_identity=_sources(),
                    selection_protocol=_protocol(),temperature_condition='train_support_selected',
                    selection_MC_derived_seed=derived,posterior=posterior,phases=recorder.records,
                    diagnostic_only=config['diagnostic_only'],selection_sessions_path=(str(target/'selection_sessions.pt') if retention_mode=='full' else None),
                    selection_sessions_sha256=(file_sha256(target/'selection_sessions.pt') if retention_mode=='full' else None),
                    historical_temperature_record_created=False,heldout_calibration_claimed=False)
        if retention_mode=='metrics_compact_v1':report.update(storage_mode=retention_mode,selection_storage=selection_storage)
        if file_sha256(out/'final_fit.pt')!=checkpoint_sha or file_sha256(config['bank_path'])!=bank_sha:
            raise RuntimeError('Checkpoint or immutable bank changed during support selection')
        _write_new(target/'selection_receipt.json',report);return report
    except BaseException as error:
        failed={'schema':SELECTION_SCHEMA,'status':'failed','method':config['method'],
                'error':type(error).__name__+': '+str(error),'traceback':traceback.format_exc(),
                'automatic_retry':False,'human_decision_required':True}
        _write_new(target/'selection_failed.json',failed);raise


def validate_selection_receipt(receipt,bank,*,method,checkpoint_sha256,bank_sha256,predictor='primary'):
    if (receipt.get('schema')!=SELECTION_SCHEMA or receipt.get('status')!='selection_complete'
            or receipt.get('objective')!=OBJECTIVE or receipt.get('method')!=method
            or receipt.get('predictor','primary')!=predictor
            or receipt.get('checkpoint_sha256')!=checkpoint_sha256
            or receipt.get('source_bank_sha256')!=bank_sha256
            or receipt.get('manifest_identity_hash')!=bank['manifest']['identity_hash']
            or receipt.get('grid')!=list(T_GRID) or receipt.get('grid_sha256')!=canonical_hash(list(T_GRID))
            or receipt.get('selection_role')!=ROLE or receipt.get('extra_labels_used')!=0
            or receipt.get('output_temperature_scaling') is not False
            or receipt.get('test_or_OOD_used_for_selection') is not False
            or receipt.get('adapter_state_unchanged') is not True):
        raise ValueError('Selected-T receipt differs from exact method/checkpoint/bank/support/protocol')
    if receipt.get('selection_count')!=len(bank['manifest']['support']):
        raise ValueError('Selected-T count must equal original support count, not augmented-view count')
    if (not receipt.get('diagnostic_only') and (receipt.get('MC_samples')!=1000
            or receipt.get('logical_batch')!=256 or receipt.get('draw_chunk_size')!=64)):
        raise ValueError('Formal selected-T MC/batch/chunk budget differs')
    addon_path=Path(receipt['addon_path'])
    if file_sha256(addon_path)!=receipt['addon_sha256']:raise ValueError('Selection addon file changed')
    addon=torch.load(addon_path,map_location='cpu',weights_only=True)
    if validate_support_addon(addon,bank,bank_sha256)!=receipt['addon_validation']:
        raise ValueError('Selection addon validation differs')
    if receipt['addon_validation']['N']!=receipt['selection_count']:
        raise ValueError('Selection label budget differs from exact addon originals')
    posterior=receipt.get('posterior')
    if posterior is not None and file_sha256(posterior['path'])!=posterior['sha256']:
        raise ValueError('Posterior cache changed after temperature selection')
    current=_sources()
    if receipt['selection_source_identity']!=current:raise ValueError('Selection source version differs from active S4')
    protocol=_protocol()
    if receipt['selection_protocol']['sha256']!=protocol['sha256']:raise ValueError('Selection protocol document changed')
    if receipt.get('storage_mode')=='metrics_compact_v1':
        from .compact_retention import load_checked,SUPPORT_SCHEMA,MODE
        stored=receipt['selection_storage']
        if stored['mode']!=MODE or stored['schema']!=SUPPORT_SCHEMA or stored['dense_payload_written']is not False:
            raise ValueError('Explicit complete compact selection artifact required')
        packed=load_checked(stored['path'],stored['sha256'],SUPPORT_SCHEMA)
        for name,temperature in [('selection_T1',1.),('selected',receipt['selected_temperature'])]:
            session=packed['sessions'][name];part=session['partitions']['train_support_selection']
            if(part['ids']!=addon['sample_ids']or not torch.equal(part['labels'],addon['labels'])or part['role']!=ROLE
                or session['metadata']['temperature']!=temperature or _draw_signature(session)!=receipt['draw_signature']):
                raise ValueError('Compact support original IDs/temperature/draw receipt changed')
        if receipt.get('selection_sessions_path')is not None or receipt.get('selection_sessions_sha256')is not None:
            raise ValueError('Compact mode must not claim an unwritten dense support artifact')
    else:
        if file_sha256(receipt['selection_sessions_path'])!=receipt['selection_sessions_sha256']:
            raise ValueError('Saved selection sessions changed')
    chosen=choose_temperature(receipt['grid_metrics'])
    if chosen['temperature']!=receipt['selected_temperature'] or chosen['ece10_percent']!=receipt['selected_ece10_percent']:
        raise ValueError('Selected T is not the prespecified ECE10-grid choice')
    if ([row['temperature'] for row in receipt['grid_metrics']]!=list(T_GRID)
            or any(row.get('selection_count')!=receipt['selection_count'] or row.get('selection_role')!=ROLE
                   or row.get('original_objective_weight')!=1. for row in receipt['grid_metrics'])
            or len({row['draw_signature_sha256'] for row in receipt['grid_metrics']})!=1):
        raise ValueError('Grid candidate order/opportunity or paired actual draw hashes differ')
    return {'schema':SELECTION_SCHEMA,'temperature':receipt['selected_temperature'],'objective':OBJECTIVE,
            'selection_role':ROLE,'selection_count':receipt['selection_count'],'extra_labels_used':0,
            'grid_sha256':receipt['grid_sha256'],'checkpoint_sha256':checkpoint_sha256,
            'addon_sha256':receipt['addon_sha256'],'same_actual_draws_across_grid':True,
            'new_train_support_selection':True,'historical_temperature':False,'heldout_calibration':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=['addon','select'],required=True)
    parser.add_argument('--bank');parser.add_argument('--output',required=True);parser.add_argument('--weights')
    parser.add_argument('--clip-source');parser.add_argument('--device',default='cuda');parser.add_argument('--run')
    parser.add_argument('--addon');args=parser.parse_args()
    if args.phase=='addon':
        if not all([args.bank,args.weights,args.clip_source]):parser.error('addon requires bank, weights and clip-source')
        result=build_support_addon(args.bank,args.output,weights=args.weights,clip_source=args.clip_source,device=args.device)
    else:
        if not args.run or not args.addon:parser.error('select requires run and addon')
        result=select_run(args.run,args.addon,device=args.device,output_name=args.output)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
