"""Feature-level prediction sessions with explicit draw scopes and score identity.

No encoder, fitting, checkpoint selection or file loading lives here. Outputs
contain CPU tensors suitable for torch.save, including private RNG states.
BA's released logit average and its probability-average control stay separate.
"""
import hashlib
import json
import math

import numpy as np
import torch

from . import calibration
from .curvature import tensor_sha256
from .ood_metrics import ood_metrics
from .predictors import (OnlinePredictiveStatistics, make_noise, predict_prefixes,
                         predict_ba_prefixes, _ImmutableDrawIdentity)

SCHEMA = 'LA_V3_PREDICTION_SESSION_V1'
_ROLE = {'test': 'id_test', 'id': 'id_test', 'id_test': 'id_test',
         'ood': 'ood', 'cal': 'calibration', 'calibration': 'calibration',
         'val': 'calibration', 'validation': 'calibration',
         'train_support_selection': 'train_support_selection'}
_ORDER = {'id_test': 0, 'ood': 1, 'calibration': 2, 'train_support_selection': 3}


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(name+' must be a positive integer')
    return value


def _temperature(value):
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError('Temperature must be finite and positive')
    return float(value)


def _hash_ids(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _typed_state(value):
    """Canonical type-preserving state, including nn.Module _extra_state RNGs."""
    if isinstance(value, torch.Tensor):
        return ['torch_tensor', tensor_sha256(value)]
    if isinstance(value, dict):
        pairs = [(_typed_state(key), _typed_state(item)) for key,item in value.items()]
        pairs.sort(key=lambda pair: json.dumps(pair[0],ensure_ascii=False,separators=(',',':')))
        return ['dict', pairs]
    if isinstance(value, list):
        return ['list', [_typed_state(item) for item in value]]
    if isinstance(value, tuple):
        return ['tuple', [_typed_state(item) for item in value]]
    if isinstance(value, np.generic):
        return ['numpy_scalar', str(value.dtype), _typed_state(value.item())]
    if value is None:
        return ['none']
    if isinstance(value, bool):
        return ['bool', value]
    if isinstance(value, str):
        return ['str', value]
    if isinstance(value, int):
        return ['int', str(value)]
    if isinstance(value, float):
        return ['float', value.hex()]
    raise TypeError('Unsupported adapter state type: '+type(value).__name__)


def _state_identity(adapter):
    encoded = _typed_state(adapter.state_dict())
    return hashlib.sha256(json.dumps(encoded, ensure_ascii=False,separators=(',', ':')).encode()).hexdigest()


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cpu(item) for item in value]
    return value


def _reference(adapter):
    for item in tuple(adapter.parameters())+tuple(adapter.buffers()):
        if item.is_floating_point():
            return item
    raise ValueError('Adapter has no floating prediction state')


def _partitions(partitions, reference):
    if not isinstance(partitions, dict) or not partitions:
        raise ValueError('At least one named prediction partition is required')
    result, seen = {}, set()
    for name, item in partitions.items():
        if not isinstance(name, str) or not name or not isinstance(item, dict):
            raise ValueError('Partition names must be nonempty strings')
        role = _ROLE.get(item.get('role'))
        if role is None:
            raise ValueError('Prediction role must be ID test, OOD, held-out calibration or explicit train-support selection')
        x = torch.as_tensor(item['features'])
        ids = list(item['ids'])
        if x.ndim != 2 or not len(x) or not x.is_floating_point():
            raise ValueError('Features must be a nonempty floating [N,d] tensor')
        if not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
            raise ValueError('Features must be finite and nonzero')
        if (len(ids) != len(x) or len(set(ids)) != len(ids) or
                any(not isinstance(i, str) or not i for i in ids)):
            raise ValueError('Partition IDs must be aligned unique nonempty strings')
        if seen & set(ids):
            raise ValueError('Prediction partitions overlap; namespace IDs before evaluation')
        seen.update(ids)
        labels = item.get('labels')
        if labels is not None:
            labels = torch.as_tensor(labels)
            if labels.shape != (len(x),) or labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                raise ValueError('Labels must be aligned integer class IDs')
            labels = labels.detach().cpu().long().clone()
        elif role != 'ood':
            raise ValueError('ID test/calibration partitions require labels')
        result[name] = {'features': x, 'ids': ids, 'labels': labels, 'role': role}
    return dict(sorted(result.items(), key=lambda item: (_ORDER[item[1]['role']], item[0])))


def _join(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if isinstance(values[0], torch.Tensor):
            result[key] = torch.cat(values, dim=0)
        elif key.startswith('negative_') and key.endswith('_roundoff_count'):
            result[key] = sum(values)
        elif any(value != values[0] for value in values[1:]):
            raise RuntimeError('Inconsistent predictive statistic across logical batches: '+key)
        else:
            result[key] = values[0]
    return result


def _entropy(probabilities):
    p = probabilities.double()
    return -(p*p.clamp_min(torch.finfo(torch.float64).tiny).log()).sum(-1)


def _scores(statistics, *, posterior=False):
    p = statistics['probabilities']
    scores = {'msp': p.max(-1).values, 'negative_predictive_entropy': -_entropy(p)}
    if 'energy_of_mean_logits' in statistics:
        scores['negative_energy_of_mean_logits'] = -statistics['energy_of_mean_logits']
    if posterior:
        scores.update(negative_expected_entropy=-statistics['expected_entropy'],
                      negative_mutual_information=-statistics['mutual_information'],
                      negative_total_probability_variance=-statistics['probability_variance'].sum(-1),
                      negative_mean_sample_energy=-statistics['mean_sample_energy'])
    return scores


SCORE_DEFINITIONS = {
    'direction': 'every_score_increases_toward_ID',
    'msp': 'max_class_predictive_probability',
    'negative_predictive_entropy': '-H(declared_aggregation_probability)',
    'negative_expected_entropy': '-mean_draw_H(softmax(raw_logits/temperature)); probability_mean_only',
    'negative_mutual_information': '-max(0,H(mean_draw_p)-mean_draw_H(p)); probability_mean_only',
    'negative_total_probability_variance': '-sum_class_max(0,E[p^2]-E[p]^2); probability_mean_only',
    'negative_mean_sample_energy': 'mean_draw[energy_temperature*logsumexp(raw_logits/(temperature*energy_temperature))]',
    'negative_energy_of_mean_logits': 'energy_temperature*logsumexp(mean_draw_raw_logits/(temperature*energy_temperature))',
    'energies_use_native_raw_logits': True,
    'energy_not_identifiable_from_log_normalized_probability': True}


@torch.no_grad()
def deterministic_logits(adapter, features):
    """Require an actual raw-logit forward; log(probability) is not an energy."""
    reference = _reference(adapter)
    x = torch.as_tensor(features, device=reference.device, dtype=reference.dtype)
    try:
        logits = adapter(x)
    except NotImplementedError as error:
        raise ValueError('This deterministic state must expose a raw-logit forward') from error
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or len(logits) != len(x) or not torch.isfinite(logits).all():
        raise ValueError('Deterministic forward must return finite raw logits[B,C]')
    return logits


@torch.no_grad()
def zero_shot_logits(features, text_prototypes, logit_scale):
    """Native normalized image/text cosine logits for an explicit ZS reference."""
    w = torch.as_tensor(text_prototypes)
    x = torch.as_tensor(features, device=w.device, dtype=w.dtype)
    scale = torch.as_tensor(logit_scale, device=w.device, dtype=w.dtype)
    if (w.ndim != 2 or x.ndim != 2 or x.shape[1] != w.shape[1] or min(w.shape) < 1 or not len(x)
            or not torch.isfinite(w).all() or not torch.isfinite(x).all()
            or (w.norm(dim=-1) == 0).any() or (x.norm(dim=-1) == 0).any()
            or scale.numel() != 1 or not torch.isfinite(scale).all() or scale.item() <= 0):
        raise ValueError('Invalid zero-shot features/text/exponentiated scale')
    return x/x.norm(dim=-1, keepdim=True) @ (w/w.norm(dim=-1, keepdim=True)).t()*scale


@torch.no_grad()
def predict_session(adapter, partitions, *, generator, mc_samples=1000, logical_batch=256,
                    temperature=1., energy_temperature=1., draw_chunk_size=64, la_mode='linearized'):
    """Predict canonical ID-test, OOD-name, calibration order using private RNG.

    LA uses one actual rounded center-plus-noise delta tensor for all partitions.
    BA draws once per partition-local logical batch and uses that same noise for
    its released logit average and probability-average control. Adding a final
    calibration partition cannot change earlier ID/OOD finite-MC predictions.
    """
    mc_samples, logical_batch = (_positive_integer(value, name) for value, name in
                                 ((mc_samples, 'mc_samples'), (logical_batch, 'logical_batch')))
    draw_chunk_size = _positive_integer(draw_chunk_size, 'draw_chunk_size')
    temperature, energy_temperature = map(_temperature, (temperature, energy_temperature))
    if not isinstance(generator, torch.Generator):
        raise ValueError('An explicit private torch.Generator is required')
    if la_mode not in ('linearized', 'nonlinear'):
        raise ValueError('LA mode must be linearized or nonlinear')
    reference = _reference(adapter)
    prepared = _partitions(partitions, reference)
    initial = generator.get_state().clone()
    method = adapter.method_id
    result = {'schema': SCHEMA, 'partitions': {}, 'rng_receipt': {
        'initial_state': initial.cpu(), 'initial_state_sha256': tensor_sha256(initial),
        'generator_device': str(generator.device), 'batch_draws': []}, 'metadata': {
        'method_id': method, 'partition_order': list(prepared), 'logical_batch': logical_batch,
        'requested_MC': mc_samples, 'temperature': temperature, 'energy_temperature': energy_temperature,
        'adapter_state_sha256': _state_identity(adapter),
        'temperature_position': 'each_native_draw_logits_before_softmax_or_released_logit_average',
        'output_temperature_scaling': False, 'score_definitions': dict(SCORE_DEFINITIONS),
        'class_column_semantics': 'caller_binds_identical_class_order_from_shared_bank',
        'encoder_or_fitting_performed': False}}
    delta = None
    delta_identity = None
    if method == 'LA':
        center = adapter.prototypes.detach()
        if adapter.ggn_cov is None or adapter.prototypes_map is None:
            raise RuntimeError('LA posterior must already be built')
        if not torch.equal(center, adapter.prototypes_map):
            raise ValueError('LA fitted center changed after posterior construction')
        covariance = adapter.ggn_cov.to(center)
        if covariance.shape != center.shape or not torch.isfinite(covariance).all() or (covariance < 0).any():
            raise ValueError('LA covariance must be finite nonnegative [C,d]')
        epsilon, receipt = make_noise(adapter, mc_samples, generator=generator)
        # Match the active implementation's actual finite-precision perturbation.
        delta = (center[None] + epsilon.to(center)*covariance.sqrt()[None])-center[None]
        result['rng_receipt']['global_LA_draw'] = receipt
        result['rng_receipt']['actual_delta_sha256'] = tensor_sha256(delta)
        result['rng_receipt']['actual_delta_rule'] = '(center+epsilon*sqrt(ggn_cov))-center_in_native_dtype'
        result['metadata'].update(aggregation='probability_mean', LA_mode=la_mode,
                                  draw_scope='one_actual_delta_shared_across_all_ID_OOD_calibration_batches')
        del epsilon
        delta_identity = _ImmutableDrawIdentity(delta, result['rng_receipt']['actual_delta_sha256'], check_finite=True)
    elif method == 'BA':
        result['metadata'].update(aggregation='official_logit_mean',
                                  draw_scope='released_BA_partition_local_logical_batch',
                                  probability_mean_control_shares_same_actual_draws=True,
                                  MI_EH_variance_belong_to='controls.probability_mean_only')
    else:
        result['metadata'].update(aggregation='deterministic', draw_scope='no_stochastic_draws')
    training = adapter.training
    adapter.eval()
    try:
        for name, partition in prepared.items():
            rows, controls, batch_metadata = [], [], []
            for start in range(0, len(partition['features']), logical_batch):
                features = partition['features'][start:start+logical_batch]
                if method == 'LA':
                    prediction = predict_prefixes(adapter, features, delta, [mc_samples], mode=la_mode,
                        temperature=temperature, energy_temperature=energy_temperature, draw_chunk_size=draw_chunk_size,
                        _draw_identity=delta_identity)
                    rows.append(_cpu(prediction['prefixes'][mc_samples]))
                    batch_metadata.append(prediction['metadata'])
                elif method == 'BA':
                    noise, receipt = make_noise(adapter, mc_samples, generator=generator)
                    noise_identity = _ImmutableDrawIdentity(noise, receipt['maximum_noise_sha256'], check_finite=False)
                    receipt.update(partition=name, logical_batch_start=start,
                                   logical_batch_count=len(features), sample_ids_sha256=_hash_ids(partition['ids'][start:start+logical_batch]),
                                   MC_draw_scope='one_BA_logical_batch_only')
                    result['rng_receipt']['batch_draws'].append(receipt)
                    prediction = predict_ba_prefixes(adapter, features, noise, [mc_samples],
                        temperature=temperature, energy_temperature=energy_temperature, draw_chunk_size=draw_chunk_size,
                        _noise_identity=noise_identity)
                    output = prediction['prefixes'][mc_samples]
                    stats = output['statistics_of_probability_mean']
                    rows.append(_cpu({'probabilities': output['probabilities'],
                        'predictive_entropy': _entropy(output['probabilities']),
                        'mean_raw_logits': stats['mean_raw_logits'],
                        'energy_of_mean_logits': stats['energy_of_mean_logits'],
                        'MC_samples': mc_samples}))
                    controls.append(_cpu(stats))
                    batch_metadata.append(prediction['metadata'])
                    del noise
                else:
                    online = OnlinePredictiveStatistics(temperature=temperature, energy_temperature=energy_temperature)
                    online.update(deterministic_logits(adapter, features)[None])
                    rows.append(_cpu(online.snapshot()))
            joined = _join(rows)
            classes = joined['probabilities'].shape[1]
            if partition['role'] != 'ood' and ((partition['labels'] < 0).any() or (partition['labels'] >= classes).any()):
                raise ValueError('ID labels outside predicted class range')
            item = {'ids': partition['ids'], 'ids_sha256': _hash_ids(partition['ids']),
                    'labels': partition['labels'], 'role': partition['role'],
                    'probabilities': joined['probabilities'], 'predictive_statistics': joined,
                    'scores': _scores(joined, posterior=method == 'LA'), 'controls': {},
                    'predictor_batch_receipts': batch_metadata}
            if controls:
                stats = _join(controls)
                item['controls']['probability_mean'] = {'probabilities': stats['probabilities'],
                    'predictive_statistics': stats, 'scores': _scores(stats, posterior=True),
                    'identity': 'BA_probability_mean_same_draw_aggregation_control_not_released_default'}
            result['partitions'][name] = item
    finally:
        adapter.train(training)
    final = generator.get_state().clone()
    result['rng_receipt'].update(final_state=final.cpu(), final_state_sha256=tensor_sha256(final),
        global_RNG_consumed=False, RNG_unchanged=bool(torch.equal(initial, final)))
    return result


def _aggregation(partition, aggregation):
    if aggregation == 'primary':
        return partition
    if aggregation not in partition['controls']:
        raise ValueError('Unavailable aggregation control: '+aggregation)
    return partition['controls'][aggregation]


def evaluate_ood_session(session, *, id_partition, ood_partitions=None, aggregation='primary', score_names=None):
    inside = session['partitions'][id_partition]
    if inside['role'] != 'id_test':
        raise ValueError('OOD comparison requires the declared final ID-test partition')
    names = sorted(ood_partitions if ood_partitions is not None else
                   [name for name, item in session['partitions'].items() if item['role'] == 'ood'])
    if not names or len(set(names)) != len(names):
        raise ValueError('Distinct OOD partition names are required')
    scores = _aggregation(inside, aggregation)['scores']
    selected = list(score_names) if score_names is not None else list(scores)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Distinct score names are required')
    output = {}
    for name in names:
        outside = session['partitions'][name]
        if outside['role'] != 'ood':
            raise ValueError('Only OOD-role partitions may be negative samples')
        other = _aggregation(outside, aggregation)['scores']
        output[name] = {score: ood_metrics(scores[score].numpy(), other[score].numpy()) for score in selected}
    return {'aggregation': aggregation, 'score_direction': 'larger_means_ID', 'ID_partition': id_partition,
            'per_OOD_set': output, 'OOD_sets_not_pooled': True,
            'calibration_partition_not_evaluated_as_OOD': True}


def fit_session_temperature(session, calibration_partition, contract, *, aggregation='primary', **kwargs):
    if session['metadata']['temperature'] != 1. or session['metadata']['output_temperature_scaling']:
        raise ValueError('The output-TS panel fits the original T1 predictive aggregate only')
    partition = session['partitions'][calibration_partition]
    if partition['role'] != 'calibration':
        raise ValueError('Temperature may only fit the declared held-out calibration partition')
    p = _aggregation(partition, aggregation)['probabilities'].numpy()
    receipt = calibration.fit_output_temperature(p, partition['labels'].numpy(), contract,
        sample_ids=partition['ids'], method_id=session['metadata']['method_id']+'::'+aggregation,
        role='calibration', **kwargs)
    receipt.update(source_session_aggregation=aggregation, source_partition=calibration_partition,
                   source_session_temperature=session['metadata']['temperature'],
                   source_adapter_state_sha256=session['metadata']['adapter_state_sha256'],
                   source_predictive_contract={key:session['metadata'].get(key) for key in
                       ('requested_MC','logical_batch','aggregation','draw_scope','LA_mode')},
                   source_calibration_ids_sha256=_hash_ids(partition['ids']),
                   source_calibration_probabilities_sha256=tensor_sha256(_aggregation(partition,aggregation)['probabilities']),
                   source_MC_state_sha256=session['rng_receipt']['initial_state_sha256'])
    return receipt


def apply_session_temperature(session, receipt):
    """Derive output-TS probabilities; never reconstruct draw-wise EH/MI/energy."""
    if receipt.get('status') != 'fit_complete' or not receipt.get('accepted'):
        raise ValueError('A successful calibration receipt is required')
    aggregation = receipt['source_session_aggregation']
    source_partition = session['partitions'].get(receipt['source_partition'])
    contract = {key:session['metadata'].get(key) for key in
                ('requested_MC','logical_batch','aggregation','draw_scope','LA_mode')}
    if (source_partition is None or source_partition['role'] != 'calibration' or
            receipt['source_predictive_contract'] != contract or
            receipt['source_calibration_ids_sha256'] != _hash_ids(source_partition['ids']) or
            receipt['source_calibration_probabilities_sha256'] != tensor_sha256(_aggregation(source_partition,aggregation)['probabilities'])):
        raise ValueError('Temperature receipt belongs to different predictive draws/aggregation/calibration probabilities or IDs')
    if (receipt['method_id'] != session['metadata']['method_id']+'::'+aggregation or
            receipt['source_session_temperature'] != session['metadata']['temperature'] or
            receipt['source_adapter_state_sha256'] != session['metadata']['adapter_state_sha256'] or
            receipt['source_MC_state_sha256'] != session['rng_receipt']['initial_state_sha256']):
        raise ValueError('Temperature receipt belongs to another method/temperature/MC session')
    result = {'schema': SCHEMA, 'partitions': {}, 'rng_receipt': _cpu(session['rng_receipt']),
              'metadata': dict(session['metadata'], aggregation=aggregation+'_output_TS',
                               output_temperature_scaling=True, calibration_receipt=_cpu(receipt),
                               transformed_EH_MI_variance_energy_available=False,
                               temperature_position='after_predictive_aggregation_softmax(log_pbar/T)')}
    for name, partition in session['partitions'].items():
        before = _aggregation(partition, aggregation)
        p = torch.from_numpy(calibration.apply_output_temperature(before['probabilities'].numpy(), receipt['temperature']))
        stats = {'probabilities': p, 'predictive_entropy': _entropy(p)}
        result['partitions'][name] = {'ids': list(partition['ids']), 'ids_sha256': partition['ids_sha256'],
            'labels': _cpu(partition['labels']), 'role': partition['role'], 'probabilities': p,
            'predictive_statistics': stats, 'scores': _scores(stats), 'controls': {},
            'pre_output_TS_statistics': _cpu(before['predictive_statistics'])}
    return result


def ensemble_sessions(members, *, member_ids, outer_repeat_id=None, member_costs=None, expected_members=3):
    """Align actual IDs, then arithmetic-mean probabilities of three members.

    Members are one ensemble's cost, never three independent outer repetitions.
    Energy is unavailable for an arithmetic probability ensemble. No logits are
    fabricated from log p; within-member MC statistics are not repurposed as MI.
    """
    members, member_ids = list(members), list(member_ids)
    expected_members = _positive_integer(expected_members, 'expected_members')
    if len(members) != expected_members or len(member_ids) != len(members) or len(set(member_ids)) != len(members):
        raise ValueError('Ensemble requires distinct declared member IDs and the full member count')
    first = members[0]
    identity = [(item['metadata']['method_id'], item['metadata']['aggregation'], item['metadata']['temperature'],
                 item['metadata']['output_temperature_scaling']) for item in members]
    if any(item != identity[0] for item in identity[1:]):
        raise ValueError('Ensemble members have inconsistent method/aggregation/temperature conditions')
    if any(set(item['partitions']) != set(first['partitions']) for item in members):
        raise ValueError('Ensemble partition names differ')
    if member_costs is not None and len(member_costs) != len(members):
        raise ValueError('Cost metadata must account for every ensemble member')
    member_initial = [item['rng_receipt']['initial_state_sha256'] for item in members]
    member_final = [item['rng_receipt']['final_state_sha256'] for item in members]
    result = {'schema': SCHEMA, 'partitions': {}, 'rng_receipt': {'member_receipts': [
        _cpu(item['rng_receipt']) for item in members], 'initial_state_sha256': _hash_ids(member_initial),
        'final_state_sha256': _hash_ids(member_final), 'single_generator_state_available': False,
        'global_RNG_consumed': False}, 'metadata': dict(first['metadata'],
        method_id=first['metadata']['method_id']+'_ensemble'+str(len(members)),
        base_member_method_id=first['metadata']['method_id'],
        adapter_state_sha256=_hash_ids([item['metadata']['adapter_state_sha256'] for item in members]),
        aggregation='ID_aligned_arithmetic_member_probability_mean', member_ids=member_ids,
        member_count=len(members), outer_repeat_id=outer_repeat_id,
        members_are_not_outer_repetitions=True, independent_outer_repetitions_in_this_object=1,
        costs_require_all_members=True, member_costs=_cpu(member_costs),
        energy_EH_MI_not_inferred_from_member_averaged_probabilities=True)}
    if 'calibration_receipt' in result['metadata']:
        del result['metadata']['calibration_receipt']
        result['metadata']['member_calibration_receipts'] = [_cpu(item['metadata']['calibration_receipt']) for item in members]
    for name, partition in first['partitions'].items():
        rows = []
        for member in members:
            other = member['partitions'][name]
            if other['role'] != partition['role'] or set(other['ids']) != set(partition['ids']):
                raise ValueError('Ensemble ID sets or roles differ')
            position = {sample: index for index, sample in enumerate(other['ids'])}
            index = torch.tensor([position[sample] for sample in partition['ids']])
            if ((partition['labels'] is None) != (other['labels'] is None) or
                    partition['labels'] is not None and not torch.equal(other['labels'][index], partition['labels'])):
                raise ValueError('Ensemble labels disagree after actual-ID alignment')
            if other['probabilities'].shape[1] != partition['probabilities'].shape[1]:
                raise ValueError('Ensemble class-column counts differ')
            rows.append(other['probabilities'][index])
        p = torch.stack(rows).mean(0)
        stats = {'probabilities': p, 'predictive_entropy': _entropy(p)}
        result['partitions'][name] = {'ids': list(partition['ids']), 'ids_sha256': partition['ids_sha256'],
            'labels': _cpu(partition['labels']), 'role': partition['role'], 'probabilities': p,
            'predictive_statistics': stats, 'scores': _scores(stats), 'controls': {}}
    return result
