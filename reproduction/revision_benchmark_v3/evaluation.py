"""Production bridge: restored fitted heads -> saved complete prediction sessions.

Evaluation never refits a head. Output temperature fitting is an explicit,
separate export operation over the saved T1 calibration predictions. Real-data
operations remain subject to the shared execution gate in run_formal/permissions.
"""
import json
import math
from pathlib import Path
import traceback

import torch

from .calibration import build_calibration_contract
from .curvature import tensor_sha256
from .data import canonical_hash, file_sha256
from .metrics import evaluate
from .permissions import require_execution
from .profiling import PhaseRecorder
from .sessions import (predict_session, evaluate_ood_session, fit_session_temperature,
                       apply_session_temperature)
from .state import export_minimal, load_minimal


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(name+' must be a positive integer')
    return value


def _name(value):
    if not isinstance(value, str) or not value or Path(value).name != value or value in ('.', '..'):
        raise ValueError('evaluation_name must be a single directory name')
    return value


def _json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def _metrics(probabilities, labels, ids):
    result = evaluate(probabilities.numpy(), labels.numpy(), sample_ids=ids, bins=10)
    result['bin_sensitivity'] = {}
    for bins in (15,20):
        sensitivity = evaluate(probabilities.numpy(), labels.numpy(), sample_ids=ids,
                               bins=bins, include_curve=False, include_per_class=False)
        result['bin_sensitivity'][str(bins)] = {key:sensitivity[key] for key in ('ece_percent','aece_percent')}
    return result


def _ood_inputs(ood_banks, bank, *, diagnostic):
    """Require claimed hashes and source provenance, then verify actual tensors/IDs."""
    if not isinstance(ood_banks, dict) or not ood_banks:
        raise ValueError('ood_banks must be a nonempty mapping of named feature banks')
    expected = None
    if not diagnostic:
        from .protocol import load_protocol
        expected = {item['name']:item['count'] for item in load_protocol()['panels']['OOD']['OOD_sets']}
        if set(ood_banks) != set(expected):
            raise ValueError('The formal OOD scope requires all six canonical sets; no renamed or available subset')
    partitions, receipts = {}, {}
    for name,item in sorted(ood_banks.items()):
        if not isinstance(name,str) or not name or not isinstance(item,dict):
            raise ValueError('OOD banks require nonempty dataset names')
        if item.get('role','ood') != 'ood':
            raise ValueError('OOD-bank roles must be OOD')
        if not diagnostic:
            source_ids={'TinyImageNet_resize':'TinyImageNet_resize','LSUN_resize':'LSUN_resize',
                'SUN_historical_subset':'SUN_historical_subset','DTD_full':'DTD',
                'Flowers_full':'OxfordFlowers102','iNaturalist_historical_subset':'iNaturalist_historical_subset'}
            if item.get('dataset_id')!=source_ids[name]:
                raise ValueError('OOD display name is not bound to the canonical source dataset identity: '+name)
        features,ids = torch.as_tensor(item['features']),list(item['ids'])
        if (features.ndim != 2 or not len(features) or features.shape[1] != bank['text_prototypes'].shape[1]
                or features.dtype != torch.float32 or not torch.isfinite(features).all()
                or (features.norm(dim=-1) == 0).any()):
            raise ValueError('OOD features must be nonzero finite raw float32 [N,d] in the ID encoder space')
        if len(ids) != len(features) or len(set(ids)) != len(ids) or any(not isinstance(i,str) or not i for i in ids):
            raise ValueError('OOD sample IDs must be actual aligned unique nonempty strings')
        if expected is not None and len(ids) != expected[name]:
            raise ValueError('Formal OOD original count differs from the frozen set: '+name)
        feature_hash,ids_hash = tensor_sha256(features),canonical_hash(ids)
        if item.get('feature_sha256') != feature_hash or item.get('ids_sha256') != ids_hash:
            raise ValueError('OOD tensor/actual-ID hash differs from its declared provenance: '+name)
        provenance = item.get('provenance')
        if not isinstance(provenance,dict) or not any(
                isinstance(provenance.get(key),str) and len(provenance[key]) == 64
                for key in ('source_sha256','manifest_sha256','bank_sha256')):
            raise ValueError('OOD source/manifest/bank SHA256 provenance is required: '+name)
        if not diagnostic:
            originals=provenance.get('original_image_byte_identities',[])
            if ([r.get('id') for r in originals]!=ids or any(len(r.get('image_sha256',''))!=64 for r in originals)
                    or provenance.get('original_image_byte_identities_sha256')!=canonical_hash(originals)):
                raise ValueError('Complete aligned original-image byte identities are required for OOD: '+name)
        if not diagnostic and provenance.get('subset') is True:
            raise ValueError('Subset OOD banks cannot enter the formal six-set scope')
        metadata = item.get('metadata')
        if not isinstance(metadata,dict):
            raise ValueError('OOD encoder/preprocessing metadata is required')
        synthetic = bank['metadata'].get('synthetic_fixture') is True
        if synthetic and metadata.get('synthetic_fixture') is not True:
            raise ValueError('Synthetic CPU acceptance cannot consume real-data OOD features')
        if not synthetic and metadata.get('synthetic_fixture') is True:
            raise ValueError('A real ID task cannot use synthetic OOD fixtures as research data')
        if not synthetic:
            identity_fields = ('backbone_weights_sha256','backbone_weight_manifest_sha256','model_id',
                               'feature_dtype','stored_features','TF32','image_size','interpolation',
                               'test_transform','processor_source')
            # Every field that establishes the primary ID encoder identity must match.
            for field in identity_fields:
                if field in bank['metadata'] and metadata.get(field) != bank['metadata'][field]:
                    raise ValueError('OOD/ID encoder or deterministic test preprocessing mismatch: '+field)
            if not any(key in bank['metadata'] for key in ('backbone_weights_sha256','backbone_weight_manifest_sha256')):
                raise ValueError('An identified encoder weight hash is required for real OOD evaluation')
        key = 'ood::'+name
        partitions[key] = {'features':features,'ids':ids,'labels':item.get('labels'),'role':'ood'}
        receipts[name] = {'partition':key,'sample_count':len(ids),'feature_sha256':feature_hash,
                          'ids_sha256':ids_hash,'metadata':metadata,'provenance':provenance,
                          'source_file_digest_reopened_and_verified_here':False,
                          'actual_tensor_and_ID_digest_verified_here':True,
                          'diagnostic_only':bool(diagnostic)}
    return partitions,receipts


def _calibration_input(bank):
    if 'calibration_features' not in bank or 'calibration_labels' not in bank:
        raise ValueError('include_calibration requires an actual calibration feature/label bank; validation is not inferred')
    rows = bank['manifest'].get('calibration')
    if not rows:
        raise ValueError('No nonempty manifest calibration IDs exist')
    features,labels = bank['calibration_features'],bank['calibration_labels']
    ids = [row['id'] for row in rows]
    if features.ndim != 2 or len(features) != len(rows) or labels.tolist() != [row['label'] for row in rows]:
        raise ValueError('Calibration features/labels do not align with manifest IDs')
    return {'features':features,'ids':ids,'labels':labels,'role':'calibration'}


class _DeterministicCenter(torch.nn.Module):
    method_id = 'deterministic_same_LA_center'
    def __init__(self, fitted_adapter):
        super().__init__()
        self.fitted_adapter = fitted_adapter
        self.eval()

    def forward(self, features):
        return self.fitted_adapter(features)


def _probability_views(session, method, center_session=None):
    item = session['partitions']['test']
    if method == 'BA':
        probabilities = {'BA_logit_mean':item['probabilities'],
                         'BA_probability_mean':item['controls']['probability_mean']['probabilities']}
    else:
        probabilities = {method:item['probabilities']}
    if center_session is not None:
        probabilities['deterministic_same_LA_center'] = center_session['partitions']['test']['probabilities']
    return probabilities


def _legacy_scores(session, method):
    item = session['partitions']['test']
    # These legacy entropy keys historically referred only to BA probability mean.
    if method == 'BA':
        stats = item['controls']['probability_mean']['predictive_statistics']
        return {key:stats[key] for key in ('predictive_entropy','expected_entropy','mutual_information')}
    return {}


def evaluate_run(run_dir, *, device='cuda', mc_samples=1000, prediction_batch_size=8,
                 test_limit=None, posterior_limit=None, posterior_batch_size=8, evaluation_name=None,
                 include_calibration=False, temperature=None, ood_banks=None, logical_batch=256,
                 draw_chunk_size=64,temperature_condition=None,train_support_temperature_receipt=None,
                 center_temperature_selection_receipt=None,retention_mode='full'):
    """Restore a completed fit, collect predictions, save full ID/OOD/cal session.

    The legacy prediction_batch_size remains an unused physical-size hint.
    Physical microbatching is not implemented: actual physical == logical batch.
    Real protocol runs require logical batch 256 and L=1000.
    Calibration predictions are optional and never automatically fit a T.
    """
    from .run_formal import _restore, _posterior, _rng, _sources, SCHEMA
    for value,name in ((mc_samples,'mc_samples'),(prediction_batch_size,'prediction_batch_size'),
                       (posterior_batch_size,'posterior_batch_size'),(draw_chunk_size,'draw_chunk_size')):
        _integer(value,name)
    actual_batch = _integer(logical_batch,'logical_batch')
    if isinstance(include_calibration,bool) is False:
        raise ValueError('include_calibration must be a boolean')
    if temperature_condition=='train_support_selected':
        if temperature is not None:
            raise ValueError('train_support_selected derives T from its receipt; a separate scalar is forbidden')
    else:
        temperature=1. if temperature is None else temperature
        if isinstance(temperature,bool) or not math.isfinite(float(temperature)) or float(temperature) <= 0:
            raise ValueError('temperature must be positive finite')
        temperature = float(temperature)
    for value,name in ((test_limit,'test_limit'),(posterior_limit,'posterior_limit')):
        if value is not None:
            _integer(value,name)
    if retention_mode not in ('full','metrics_compact_v1'):
        raise ValueError('Explicit known output retention mode required')
    if retention_mode=='metrics_compact_v1' and (include_calibration or ood_banks is not None):
        raise ValueError('Compact mode is only future ImageNet ID classification; no calibration/OOD substitution')
    out,config,checkpoint,bank,adapter,x,y,dev = _restore(run_dir,device)
    if retention_mode=='metrics_compact_v1' and bank['manifest']['dataset']!='imagenet':
        raise ValueError('Compact mode requires an explicitly authorized new ImageNet task')
    from .temperature_policy import resolve_fixed_temperature
    center_temperature_policy=None
    if temperature_condition=='train_support_selected':
        from .temperature_policy import resolve_train_support_temperature
        context=dict(method=config['method'],checkpoint_sha256=file_sha256(out/'final_fit.pt'),
            bank_sha256=config['bank_sha256'],diagnostic=config['diagnostic_only'],device=dev,
            config_sha256=canonical_hash(config))
        temperature_policy=resolve_train_support_temperature(bank,train_support_temperature_receipt,
            predictor='primary',**context)
        temperature=temperature_policy['temperature']
        if config['method']=='LA':
            center_temperature_policy=resolve_train_support_temperature(bank,center_temperature_selection_receipt,
                predictor='deterministic_same_LA_center',**context)
        elif center_temperature_selection_receipt is not None:
            raise ValueError('Only LA can supply an independently selected same-LA-center temperature')
    else:
        if train_support_temperature_receipt is not None or center_temperature_selection_receipt is not None:
            raise ValueError('Selection receipts require the explicit train_support_selected condition')
        temperature_policy=resolve_fixed_temperature(bank,temperature,diagnostic=config['diagnostic_only'],
            condition=temperature_condition,device=dev)
    center_temperature=temperature if center_temperature_policy is None else center_temperature_policy['temperature']
    if not config['diagnostic_only']:
        if test_limit is not None or posterior_limit is not None:
            raise ValueError('Subset evaluation requires a diagnostic fitted run')
        if mc_samples != 1000 or actual_batch != 256:
            raise ValueError('The production protocol requires L=1000 and actual logical_batch=256; diagnostic fixtures may be smaller')
    if ood_banks is not None:
        require_execution('OOD',diagnostic=config['diagnostic_only'],metadata=bank['metadata'],device=dev)
    count = len(bank['test_labels']) if test_limit is None else min(test_limit,len(bank['test_labels']))
    partitions = {'test':{'features':bank['test_features'][:count],
        'ids':[row['id'] for row in bank['manifest']['test'][:count]],
        'labels':bank['test_labels'][:count],'role':'id_test'}}
    if include_calibration:
        partitions['calibration'] = _calibration_input(bank)
    ood_provenance = {}
    if ood_banks is not None:
        extra,ood_provenance = _ood_inputs(ood_banks,bank,diagnostic=config['diagnostic_only'])
        partitions.update(extra)
    contract = None
    if include_calibration:
        item = partitions['calibration']
        ood_ids = [i for p in partitions.values() if p['role'] == 'ood' for i in p['ids']]
        manifest = bank['manifest']
        budget = 100 if manifest.get('training_regime') == 'full_ID' else 16
        contract = build_calibration_contract(item['ids'],item['labels'].tolist(),source_split='val',
            train_ids=[r['id'] for r in manifest['support']],test_ids=[r['id'] for r in manifest['test']],
            num_classes=len(manifest['classnames']),namespace=manifest['dataset']+'::'+manifest['split_sha256'],
            ood_ids=ood_ids,max_per_class=budget)
    default_name = 'evaluation_mc%d' % mc_samples
    if temperature_condition=='train_support_selected':
        default_name += '_train_support_selected_ECE10_v2'
    if temperature != 1.:
        default_name += '_T'+str(temperature).replace('.','p')
    name = _name(evaluation_name or default_name)
    evaluation_dir = out/name
    evaluation_dir.mkdir(exist_ok=False)
    recorder = PhaseRecorder(dev)
    report = {'schema':SCHEMA,'status':'running','method':config['method'],
        'config_sha256':canonical_hash(config),'diagnostic_only':config['diagnostic_only'],
        'formal_results':not config['diagnostic_only'],'source_hashes':_sources(),
        'fit_checkpoint_sha256':file_sha256(out/'final_fit.pt'),'bank_sha256':config['bank_sha256'],
        'bank_metadata':bank['metadata'],
        'manifest_identity_hash':bank['manifest']['identity_hash'], 'MC_samples':mc_samples,
        'prediction_batch_size':actual_batch,'legacy_prediction_batch_size_argument':prediction_batch_size,
        'logical_batch':actual_batch,'draw_chunk_size':draw_chunk_size,'temperature':temperature,
        'physical_batch':actual_batch,'physical_microbatching_implemented':False,
        'legacy_prediction_batch_size_is_unused_hint':True,
        'temperature_condition':temperature_policy['condition'],'fixed_temperature_policy':temperature_policy,
        'include_calibration':include_calibration,'temperature_fitted_during_evaluation':False,
        'OOD_feature_provenance':ood_provenance,'phases':recorder.records,'metrics':{}}
    if temperature_condition=='train_support_selected':
        report.update(train_support_temperature_receipt=temperature_policy,
            center_temperature=center_temperature if config['method']=='LA' else None,
            center_temperature_selection_receipt=center_temperature_policy,
            temperature_selection_performed_before_evaluation=True,
            BA_probability_mean_uses_primary_selected_T=config['method']=='BA')
    try:
        if config['method'] == 'LA':
            rows = len(x)*x.shape[1]
            used = rows if posterior_limit is None else min(posterior_limit,rows)
            cache_path = out/('posterior_full.pt' if used == rows else 'posterior_diagnostic_%d.pt' % used)
            if not cache_path.exists():
                require_execution('posterior',diagnostic=config['diagnostic_only'],metadata=bank['metadata'],device=dev)
            report['posterior'] = _posterior(out,config,bank,adapter,x,y,recorder,
                posterior_limit=posterior_limit,batch_size=posterior_batch_size)
        else:
            recorder.status('posterior_construction','not_applicable','No separate posterior construction')
        with recorder.phase('feature_transfer_excluded_from_prediction_session_time'):
            for item in partitions.values():
                item['features'] = item['features'].to(dev)
        rng,seed = _rng(config['MC_seed'],config['method'],'prediction')
        center_session = None
        with recorder.phase('head_prediction') as prediction_phase:
            session = predict_session(adapter,partitions,generator=rng,mc_samples=mc_samples,
                logical_batch=actual_batch,temperature=temperature,draw_chunk_size=draw_chunk_size)
            if config['method'] == 'LA':
                control_rng,_ = _rng(config['MC_seed'],config['method'],'deterministic_center_prediction')
                center_session = predict_session(_DeterministicCenter(adapter),partitions,generator=control_rng,
                    mc_samples=mc_samples,logical_batch=actual_batch,temperature=center_temperature,draw_chunk_size=draw_chunk_size)
                center_session['metadata'].update(same_fitted_center_sha256=tensor_sha256(adapter.prototypes),
                    center_shared_with_LA=True,independent_center_fit_performed=False)
                if center_temperature_policy is not None:
                    center_session['metadata']['temperature_selection_receipt']=center_temperature_policy
            prediction_phase['test_images'] = count
            prediction_phase['all_partition_rows'] = sum(len(item['ids']) for item in partitions.values())
        elapsed = recorder.records[-1]['wall_s']
        report.update(prediction_MC_derived_seed=seed,MC_initial_state=('stored_in_probabilities_pt' if retention_mode=='full' else 'stored_in_compact_prediction_state_pt'),
            head_prediction_images_per_s=count/elapsed,head_prediction_ms_per_image=elapsed/count*1000,
            prediction_time_scope='complete_multioutput_ID_OOD_cal_session_plus_optional_LA_center_including_CPU_output_transfer_hash_receipts',
            standalone_controlled_efficiency_measurement=False,
            cost_warning='BA two aggregations or LA posterior+center and multiple partitions share work; this is collection cost, not a standalone per-output latency benchmark')
        probabilities = _probability_views(session,config['method'],center_session)
        ids,labels = session['partitions']['test']['ids'],session['partitions']['test']['labels']
        with recorder.phase('prediction_save_excluded_from_prediction_session_time' if retention_mode=='full' else 'prediction_payload_prepare_excluded_from_prediction_session_time'):
            payload = {'schema':SCHEMA,'sample_ids':ids,'labels':labels,'probabilities':probabilities,
                'scores':_legacy_scores(session,config['method']),
                'fit_checkpoint_sha256':report['fit_checkpoint_sha256'],'bank_sha256':config['bank_sha256'],
                'MC_samples':mc_samples,'MC_initial_state':session['rng_receipt']['initial_state'],
                'MC_final_state':session['rng_receipt']['final_state'],
                'entropy_score_definition':'BA_probability_mean' if config['method']=='BA' else None,
                'prediction_batch_size':actual_batch,'MC_draw_scope':session['metadata']['draw_scope'],
                'temperature':temperature,'diagnostic_only':config['diagnostic_only'],
                'session':session,'LA_deterministic_same_center_session':center_session,
                'calibration_contract':contract,'OOD_feature_provenance':ood_provenance,
                'test_feature_sha256':tensor_sha256(bank['test_features'][:count]),
                'test_ids_sha256':canonical_hash(ids),'class_names':list(bank['manifest']['classnames']),
                'calibration_feature_sha256':tensor_sha256(bank['calibration_features']) if include_calibration else None}
            if temperature_condition=='train_support_selected':
                payload.update(temperature_condition=temperature_condition,
                    train_support_temperature_receipt=temperature_policy,
                    center_temperature=center_temperature if config['method']=='LA' else None,
                    center_temperature_selection_receipt=center_temperature_policy)
            if retention_mode=='full':torch.save(payload,evaluation_dir/'probabilities.pt')
        with recorder.phase('metrics_on_saved_probabilities_excluded_from_prediction_time'):
            for key,p in probabilities.items():
                report['metrics'][key] = _metrics(p,labels,ids)
            if ood_banks is not None:
                report['OOD_metrics'] = {'primary':evaluate_ood_session(session,id_partition='test')}
                if config['method']=='BA':
                    report['OOD_metrics']['BA_probability_mean'] = evaluate_ood_session(session,id_partition='test',aggregation='probability_mean')
                if center_session is not None:
                    report['OOD_metrics']['deterministic_same_LA_center'] = evaluate_ood_session(center_session,id_partition='test')
        prediction_storage=None
        if retention_mode=='metrics_compact_v1':
            from .compact_retention import save_evaluation
            with recorder.phase('compact_save_after_original_full_metrics_excluded_from_prediction_time'):
                prediction_storage=save_evaluation(evaluation_dir/'compact_prediction_state.pt',payload,report['metrics'])
        with recorder.phase('inference_state_export_and_roundtrip_excluded_from_prediction_time'):
            report['storage'] = export_minimal(adapter,evaluation_dir/'inference_state.pt',provenance={
                'classnames':bank['manifest']['classnames'],'method_profile':config['profile'],
                'manifest_identity_hash':bank['manifest']['identity_hash'],
                'fit_checkpoint_sha256':report['fit_checkpoint_sha256'],'bank_sha256':config['bank_sha256']})
            minimal = load_minimal(evaluation_dir/'inference_state.pt',device=dev)
            probe = {'test':dict(partitions['test'],features=partitions['test']['features'][:min(2,count)],
                                ids=ids[:min(2,count)],labels=labels[:min(2,count)])}
            left_rng,_ = _rng(123,config['method'],'roundtrip')
            right_rng,_ = _rng(123,config['method'],'roundtrip')
            kwargs = dict(mc_samples=min(10,mc_samples),logical_batch=actual_batch,temperature=temperature,
                          draw_chunk_size=draw_chunk_size)
            left = predict_session(adapter,probe,generator=left_rng,**kwargs)
            right = predict_session(minimal,probe,generator=right_rng,**kwargs)
            a,b = left['partitions']['test']['probabilities'],right['partitions']['test']['probabilities']
            error = float((a-b).abs().max())
            control_errors = {}
            if config['method'] == 'BA':
                pa = left['partitions']['test']['controls']['probability_mean']['probabilities']
                pb = right['partitions']['test']['controls']['probability_mean']['probabilities']
                control_errors['BA_probability_mean'] = float((pa-pb).abs().max())
            final_state_equal = bool(torch.equal(left['rng_receipt']['final_state'],right['rng_receipt']['final_state']))
            report['storage'].update(reload_prediction_max_abs=error,reload_prediction_control_max_abs=control_errors,
                reload_prediction_atol=2e-6,reload_prediction_rtol=0.,reload_final_MC_state_equal=final_state_equal,
                reload_left_final_MC_state_sha256=left['rng_receipt']['final_state_sha256'],
                reload_right_final_MC_state_sha256=right['rng_receipt']['final_state_sha256'])
            if error > 2e-6 or any(value > 2e-6 for value in control_errors.values()) or not final_state_equal:
                raise AssertionError('Inference package roundtrip changed session predictions')
        report.update(status='evaluation_complete',test_rows=count,all_test_rows_evaluated=count==len(bank['test_labels']),
            partition_rows={name:len(item['ids']) for name,item in session['partitions'].items()},
            probabilities_sha256=(file_sha256(evaluation_dir/'probabilities.pt') if retention_mode=='full' else None),
            session_rng_initial_sha256=session['rng_receipt']['initial_state_sha256'],
            session_rng_final_sha256=session['rng_receipt']['final_state_sha256'])
        if retention_mode=='metrics_compact_v1':report.update(storage_mode=retention_mode,prediction_storage=prediction_storage)
        _json_write(evaluation_dir/'evaluation_report.json',report)
        return report
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        _json_write(evaluation_dir/'evaluation_report.json',report)
        raise


def export_output_temperature_phase(evaluation_dir, *, output_name='output_TS', aggregations=None):
    """Explicitly fit output TS from a saved unchanged T1 calibration session.

    No head/posterior prediction or training is repeated. Test and OOD scores
    cannot be selected as fitting inputs. Every supplied aggregation gets its
    own calibration fit on the identical contract and IDs.
    """
    source = Path(evaluation_dir).resolve()
    original = json.loads((source/'evaluation_report.json').read_text(encoding='utf-8'))
    if original.get('storage_mode')=='metrics_compact_v1':
        raise ValueError('Compact rows cannot reconstruct new output-temperature probabilities; explicit model replay/full vectors required')
    path = source/'probabilities.pt'
    if original.get('status') != 'evaluation_complete' or original.get('probabilities_sha256') != file_sha256(path):
        raise ValueError('An unchanged successfully completed source evaluation is required')
    payload = torch.load(path,map_location='cpu',weights_only=True)
    session,contract = payload['session'],payload.get('calibration_contract')
    if contract is None or 'calibration' not in session['partitions']:
        raise ValueError('Saved actual calibration predictions and an ID contract are required')
    if session['metadata']['temperature'] != 1.:
        raise ValueError('The output-TS phase must derive from the same saved T1 aggregate')
    require_execution('predict',diagnostic=original['diagnostic_only'],
        metadata=original.get('bank_metadata',{}),device='cpu')
    selected = list(aggregations) if aggregations is not None else ['primary']
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Distinct explicit aggregation names are required')
    target = source/_name(output_name)
    target.mkdir(exist_ok=False)
    report = {'status':'running','phase':'explicit_output_TS_from_saved_T1_session',
        'source_probabilities_sha256':file_sha256(path),'source_evaluation':str(source),
        'diagnostic_only':original['diagnostic_only'],'formal_results':original['formal_results'],
        'test_OOD_used_to_fit_temperature':False,'extra_label_budget':contract['extra_label_budget'],
        'contract_sha256':contract['contract_sha256'],'metrics':{},'temperature_receipts':{}}
    try:
        outputs = {}
        for aggregation in selected:
            fit_source,fit_aggregation = session,aggregation
            if aggregation == 'deterministic_same_LA_center':
                fit_source = payload.get('LA_deterministic_same_center_session')
                if fit_source is None:
                    raise ValueError('The source evaluation has no saved same-LA-center session')
                fit_aggregation = 'primary'
            receipt = fit_session_temperature(fit_source,'calibration',contract,aggregation=fit_aggregation)
            report['temperature_receipts'][aggregation] = receipt
            if receipt['status'] != 'fit_complete':
                raise RuntimeError('Output TS did not converge; no silent T1 fallback: '+aggregation)
            output = apply_session_temperature(fit_source,receipt)
            outputs[aggregation] = output
            test = output['partitions']['test']
            report['metrics'][aggregation] = _metrics(test['probabilities'],test['labels'],test['ids'])
            if any(item['role']=='ood' for item in output['partitions'].values()):
                report.setdefault('OOD_metrics',{})[aggregation] = evaluate_ood_session(output,id_partition='test')
        torch.save({'sessions':outputs,'calibration_contract':contract,
                    'source_probabilities_sha256':file_sha256(path)},target/'probabilities.pt')
        report.update(status='output_TS_complete',probabilities_sha256=file_sha256(target/'probabilities.pt'),
                      draw_EH_MI_variance_energy_not_reconstructed=True)
        _json_write(target/'temperature_report.json',report)
        return report
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        _json_write(target/'temperature_report.json',report)
        raise
