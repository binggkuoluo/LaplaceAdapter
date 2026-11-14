"""Read-only exact fixed-temperature policy, independent of model execution.

T1 is a prespecified condition, not a fallback for unknown historical values.
Only the 72 adopted RN50 registry records supply historical comparison values.
Lookup grants no execution permission and performs no fitting or search.
"""
import copy
import hashlib
import json
import math
import numbers
from .portable_paths import records_root, asset_path
from pathlib import Path


ROOT = records_root(Path(__file__).resolve().parents[1])
REGISTRY = ROOT/'execution_tracking/historical_temperature_registry_20261030.json'
WEIGHTS = {
    'afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762':('RN50',1024),
    '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f':('ViT-B/16',512),
}
ADOPTED = {'working_manifest_verified','user_supplied_notebook_temperature'}
_CACHE = {}


def _positive(value):
    if isinstance(value,bool) or not isinstance(value,numbers.Real) or not math.isfinite(float(value)) or value <= 0:
        raise ValueError('temperature must be a finite positive number')
    return float(value)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _identity(bank):
    meta = bank['metadata']
    digest = meta.get('backbone_weights_sha256')
    digest = digest.lower() if isinstance(digest,str) else None
    family,dimension = WEIGHTS.get(digest,('unrecognized_encoder_SHA',None))
    return {'backbone':family,'identified_by':'verified_weight_SHA256' if dimension else 'not_in_fixed_weight_SHA_registry',
            'weights_sha256':digest,'expected_feature_dimension':dimension,
            'other_weight_manifest_sha256':meta.get('backbone_weight_manifest_sha256'),
            'declared_model_id_not_used_as_weight_identity':meta.get('model_id')}


def _all_cpu(value):
    if isinstance(value,dict):
        return all(_all_cpu(v) for v in value.values())
    if isinstance(value,(list,tuple)):
        return all(_all_cpu(v) for v in value)
    device = getattr(value,'device',None)
    return device is None or str(device)=='cpu'


def _registry():
    raw = Path(REGISTRY).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    key = (str(Path(REGISTRY).resolve()),digest)
    if key not in _CACHE:
        data = json.loads(raw.decode('utf-8'))
        if data.get('schema')!='HISTORICAL_TEMPERATURE_PROVENANCE_REGISTRY_V1':
            raise ValueError('Unsupported historical temperature registry schema')
        rows,all_keys = {},set()
        for row in data['exact_backbone_records']:
            record_key = (row['dataset'],row['shot'],row['seed'],row['backbone'])
            if record_key in all_keys:
                raise ValueError('Ambiguous duplicate historical temperature key')
            all_keys.add(record_key)
            if row.get('temperature') is not None:
                if (row.get('status') not in ADOPTED or row.get('value_verified') is not True
                        or row.get('backbone')!='RN50' or not isinstance(row.get('source'),dict)):
                    raise ValueError('A non-adopted/unverified record cannot supply fixed T')
                _positive(row['temperature'])
                rows[record_key] = row
        if len(rows)!=72 or data['counts'].get('total_adopted_temperature_values_with_sources')!=72:
            raise ValueError('Expected the frozen 72 adopted RN50 reference records')
        if len(_CACHE)>3:
            _CACHE.clear()
        _CACHE[key] = rows
    return _CACHE[key],digest


def _source_verify(row):
    source = row['source']
    relative = Path(source['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Historical source must remain a relative workspace reference')
    path = ROOT/relative
    actual = _sha(path)
    if actual!=source.get('sha256'):
        raise ValueError('Historical source SHA changed; do not silently reuse the registry value')
    pointer = source.get('json_pointer')
    if not isinstance(pointer,str) or not pointer.startswith('/'):
        raise ValueError('An exact adopted-value JSON pointer is required')
    value = json.loads(path.read_text(encoding='utf-8'))
    for token in pointer[1:].split('/'):
        token = token.replace('~1','/').replace('~0','~')
        value = value[int(token)] if isinstance(value,list) else value[token]
    if _positive(value)!=_positive(row['temperature']):
        raise ValueError('Registry T differs from the exact adopted source value')
    return {'path':str(relative).replace('\\','/'),'sha256':actual,'json_pointer':pointer,
            'scalar_value':float(value),'source_file_SHA_and_pointer_reverified':True}


def resolve_fixed_temperature(bank,temperature,*,diagnostic,condition=None,device='cpu'):
    """Return the full condition record; never fill unknowns or choose a T.

    Formal RN50 non-1 defaults to the exact historical_shared reference. ViT
    requires explicit_RN50_transfer. T=1 with historical_shared still performs
    a historical lookup and retains that identity; it is never relabeled main.
    Arbitrary diagnostic values require synthetic_fixture=True + exact CPU.
    """
    temperature = _positive(temperature)
    if not isinstance(diagnostic,bool) or not isinstance(bank.get('metadata'),dict) or not isinstance(bank.get('manifest'),dict):
        raise ValueError('Explicit diagnostic flag, bank metadata and manifest required')
    if condition not in (None,'main_T1','historical_shared','explicit_RN50_transfer','diagnostic_fixed'):
        raise ValueError('Unknown fixed-temperature condition; no aliases or fallback')
    synthetic = bank['metadata'].get('synthetic_fixture') is True
    if diagnostic and synthetic and (str(device)!='cpu' or not _all_cpu(bank)):
        raise ValueError('Synthetic diagnostic fixed temperatures require CPU execution/storage')
    if synthetic and not diagnostic:
        raise ValueError('Synthetic fixtures cannot claim a formal fixed-temperature condition')
    identity = _identity(bank)
    manifest = bank['manifest']
    task = {key:manifest.get(key) for key in ('dataset','shot','support_seed','training_regime','training_seed')}
    requested = condition
    if condition is None:
        condition = 'main_T1' if temperature==1. else ('diagnostic_fixed' if diagnostic else 'historical_shared')
    reference,source,registry_sha = None,None,None
    if condition=='main_T1':
        if temperature!=1.:
            raise ValueError('main_T1 requires exactly temperature=1')
    elif condition=='diagnostic_fixed':
        if not diagnostic or not synthetic or str(device)!='cpu':
            raise ValueError('Artificial T is only an explicitly synthetic CPU diagnostic')
    else:
        required = 'ViT-B/16' if condition=='explicit_RN50_transfer' else 'RN50'
        if identity['backbone']!=required:
            raise ValueError('This condition requires exact '+required+' weights; ViT transfer must be explicit')
        dataset,shot,seed = task['dataset'],task['shot'],task['support_seed']
        if (manifest.get('training_regime')=='full_ID' or isinstance(shot,bool) or not isinstance(shot,int)
                or isinstance(seed,bool) or not isinstance(seed,int)):
            raise ValueError('No exact few-shot historical temperature key for this bank/regime')
        records,registry_sha = _registry()
        key = (dataset,shot,seed,'RN50')
        registry_path=REGISTRY
        if dataset=='oxford_flowers':
            from .flowers_temperature_extension import registry_extension
            extension,extension_sha,extension_path=registry_extension()
            if set(records)&set(extension): raise ValueError('Flowers extension cannot override a frozen adopted key')
            records=dict(records)
            records.update(extension)
            registry_sha,registry_path=extension_sha,extension_path
        if dataset=='imagenet':
            from .imagenet_temperature_extension import registry_extension
            extension,extension_sha,extension_path=registry_extension()
            if set(records)&set(extension): raise ValueError('ImageNet extension cannot override a frozen adopted key')
            records=dict(records)
            records.update(extension)
            registry_sha,registry_path=extension_sha,extension_path
        if key not in records:
            raise ValueError('No adopted historical T for exact dataset/shot/support_seed; candidates cannot fill it')
        reference = copy.deepcopy(records[key])
        if temperature!=float(reference['temperature']):
            raise ValueError('Requested scalar does not match the exact adopted RN50 reference T')
        source = _source_verify(reference)
    return {'schema':'LA_FIXED_TEMPERATURE_DECISION_V3','temperature':temperature,
        'condition':condition,'requested_condition':requested,'task_key':task,
        'backbone':identity['backbone'],'encoder_identity':identity,
        'diagnostic_only':diagnostic,'synthetic_fixture':synthetic,'execution_device':str(device),
        'registry_used':reference is not None,'registry_path':str(registry_path) if reference else None,
        'registry_sha256':registry_sha,'reference_record':reference,'source_verification':source,
        'selection_provenance':({key:reference.get(key) for key in
            ('selection_origin','validation_selected_established','post_hoc_adoption_documented',
             'user_reported_temperature_selection','meaning')} if reference else None),
        'is_RN50_to_ViT_transfer':condition=='explicit_RN50_transfer',
        'is_ViT_historical_temperature':False,'historical_optimality_claimed':False,
        'historical_temperature_bound_to_current_checkpoint':False,
        'shared_scalar_for_all_comparison_methods':condition!='diagnostic_fixed',
        'temperature_is_frozen_CLIP_logit_scale':False,
        'temperature_position':'each_native_draw_logits_before_softmax_or_released_logit_average',
        'application_by_output':{
            'LA':'mean_draw_softmax(linearized_draw_logits/T)',
            'BA_logit_mean':'softmax(mean_draw_raw_logits/T)',
            'BA_probability_mean':'mean_draw_softmax(raw_draw_logits/T)',
            'deterministic_methods_and_ZS':'softmax(raw_logits/T)'},
        'position_limits':{
            'output_temperature_scaling':False,'apply_T_to_saved_mean_probabilities':False,
            'saved_pbar_can_recover_per_draw_temperature':False,
            'reuse_same_actual_MC_draws_across_fixed_T_conditions':True,
            'changes_training_center_or_posterior':False,
            'energy_temperature_is_separate_parameter':True,
            'MI_and_expected_entropy_require_per_draw_probabilities':True},
        'new_temperature_fit_or_search_performed':False,'execution_authorized_by_lookup':False}


def resolve_train_support_temperature(bank,receipt_path,*,method,checkpoint_sha256,
                                      bank_sha256,diagnostic,device='cpu',predictor='primary',
                                      config_sha256=None):
    """Verify an explicit completed support-search receipt and return its T.

    This separate entry never supplies a historical value or modifies the fixed
    T1/historical resolver. No search, output TS, or test-based choice occurs.
    """
    if not isinstance(diagnostic,bool) or not isinstance(bank.get('metadata'),dict):
        raise ValueError('Explicit diagnostic flag and bank metadata required')
    if not receipt_path or not isinstance(method,str) or not method:
        raise ValueError('Selected T requires an explicit receipt and method context')
    if predictor not in ('primary','deterministic_same_LA_center'):
        raise ValueError('Unsupported train-support temperature predictor')
    if predictor=='deterministic_same_LA_center' and method!='LA':
        raise ValueError('The same-LA-center temperature receipt only belongs to LA')
    path=Path(receipt_path).resolve()
    raw=path.read_bytes()
    receipt=json.loads(raw.decode('utf-8'))
    from .support_temperature import validate_selection_receipt
    verified=validate_selection_receipt(receipt,bank,method=method,
        checkpoint_sha256=checkpoint_sha256,bank_sha256=bank_sha256,predictor=predictor)
    if receipt.get('diagnostic_only') is not diagnostic:
        raise ValueError('Selected-T diagnostic identity differs from fitted run')
    if config_sha256 is not None and receipt.get('config_sha256')!=config_sha256:
        raise ValueError('Selected-T receipt belongs to a different fitted configuration')
    temperature=_positive(verified['temperature'])
    return {'schema':'LA_TRAIN_SUPPORT_TEMPERATURE_DECISION_S4',
        'condition':'train_support_selected','temperature':temperature,'method':method,'predictor':predictor,
        'task_key':{key:bank['manifest'].get(key) for key in
                    ('dataset','shot','support_seed','training_regime','training_seed')},
        'encoder_identity':_identity(bank),'diagnostic_only':diagnostic,'execution_device':str(device),
        'selection_receipt_path':str(path),'selection_receipt_sha256':hashlib.sha256(raw).hexdigest(),
        'selection_verification':verified,'registry_used':False,'historical_temperature':False,
        'shared_scalar_for_all_comparison_methods':False,'each_predictor_selects_own_T':True,
        'selection_scope':'original_training_support_one_vote_per_original_zero_extra_labels',
        'selection_objective':verified['objective'],'output_temperature_scaling':False,
        'test_or_OOD_used_for_selection':False,'heldout_calibration_claimed':False,
        'temperature_position':'each_native_draw_logits_before_softmax_or_released_logit_average',
        'application_by_output':{
            'LA':'mean_draw_softmax(linearized_draw_logits/T)',
            'BA_logit_mean':'softmax(mean_draw_raw_logits/T)',
            'BA_probability_mean':'mean_draw_softmax(raw_draw_logits/T); primary_selected_T_control',
            'deterministic_methods_and_ZS':'softmax(raw_logits/T)'},
        'changes_training_center_or_posterior':False,
        'temperature_search_during_resolution':False,'execution_authorized_by_lookup':False}
