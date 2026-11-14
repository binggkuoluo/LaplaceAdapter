"""Future ImageNet compact storage: same in-memory metrics, no dense class-axis archive.

This is an explicit new storage contract. It never reconstructs omitted class
vectors, fits a model, changes a prediction, or edits an existing artifact.
"""
from pathlib import Path
import copy
import hashlib
import json
import numpy as np
import torch
from . import metrics

MODE = 'metrics_compact_v1'
EVALUATION_SCHEMA = 'IMAGENET_COMPACT_PREDICTION_STATE_V1'
SUPPORT_SCHEMA = 'IMAGENET_COMPACT_SELECTION_STATE_V1'
VIEW_SCHEMA = 'IMAGENET_COMPACT_ROW_STATISTICS_V1'
DENSE_KEYS = frozenset(('probabilities', 'probability_second_moment',
    'probability_variance', 'probability_variance_raw', 'mean_raw_logits',
    'logit_mean_probabilities'))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_cpu(v) for v in value]
    return copy.deepcopy(value)


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _tensor(array):
    return torch.from_numpy(np.asarray(array).copy())


def compact_view(probabilities, labels, ids, *, statistics=None, scores=None):
    """Derive per-row values with the exact original evaluator's float64 ops."""
    p, y = metrics._arrays(_numpy(probabilities), _numpy(labels))
    ids = list(ids)
    need(len(ids) == len(y) and len(set(ids)) == len(ids), 'Exact unique ordered IDs required')
    pred = p.argmax(1)
    target = np.zeros_like(p)
    target[np.arange(len(y)), y] = 1
    arrays = dict(labels=_tensor(y), predicted_class=_tensor(pred),
        confidence=_tensor(p.max(1)), correct=_tensor(pred == y),
        true_class_probability=_tensor(p[np.arange(len(y)), y]),
        nll_contribution=_tensor(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300))),
        brier_sum_classes_contribution=_tensor(np.square(p - target).sum(1)),
        probability_row_sum=_tensor(p.sum(1)))
    kept, omitted = {}, {}
    for name, value in (statistics or {}).items():
        if torch.is_tensor(value):
            if value.ndim == 1 and len(value) == len(y):
                kept[name] = _cpu(value)
            elif value.ndim == 2 and tuple(value.shape) == tuple(p.shape) and name in DENSE_KEYS:
                omitted[name] = dict(shape=list(value.shape), dtype=str(value.dtype), written=False)
                if name in ('probability_second_moment', 'probability_variance', 'probability_variance_raw'):
                    kept[name + '_sum_classes'] = value.sum(-1).detach().cpu().clone()
            else:
                raise ValueError('Unknown prediction statistic shape; do not silently discard: ' + name)
        else:
            kept[name] = _cpu(value)
    scalar_scores = {}
    for name, value in (scores or {}).items():
        need(torch.is_tensor(value) and value.ndim == 1 and len(value) == len(y),
             'Every original score must remain an aligned full row vector: ' + name)
        scalar_scores[name] = _cpu(value)
    result = dict(schema=VIEW_SCHEMA, count=len(y), classes=p.shape[1], ids=ids,
        arrays=arrays, predictive_scalar_statistics=kept, original_scores=scalar_scores,
        omitted_class_axis_statistics=omitted, dense_probability_written=False,
        scalar_metric_dtype='numpy.float64_original_metrics_arrays',
        original_probability_dtype=str(probabilities.dtype), nll_probability_floor=1e-300)
    validate_view(result)
    return result


def validate_view(view):
    need(view['schema'] == VIEW_SCHEMA and view['dense_probability_written'] is False,
         'Explicit compact-row schema required')
    n, c = view['count'], view['classes']
    need(isinstance(n, int) and n > 0 and isinstance(c, int) and c > 0,
         'Positive original row/class count required')
    need(len(view['ids']) == len(set(view['ids'])) == n, 'Compact original IDs differ')
    for name, a in view['arrays'].items():
        need(torch.is_tensor(a) and a.ndim == 1 and len(a) == n, 'Compact row shape: ' + name)
        need(bool(torch.isfinite(a).all()), 'Nonfinite compact row: ' + name)
    a = view['arrays']
    need(a['labels'].dtype == a['predicted_class'].dtype == torch.int64 and
         a['correct'].dtype == torch.bool, 'Original integral label/prediction semantics')
    need(bool(((a['labels'] >= 0) & (a['labels'] < c)).all()) and
         bool(((a['predicted_class'] >= 0) & (a['predicted_class'] < c)).all()), 'Original class index range')
    need(torch.equal(a['correct'], a['labels'] == a['predicted_class']), 'Compact correctness differs')
    for name in ('confidence', 'true_class_probability', 'nll_contribution',
                 'brier_sum_classes_contribution', 'probability_row_sum'):
        need(a[name].dtype == torch.float64, 'Metric row float64 precision changed: ' + name)
    need(bool(((a['confidence'] >= 0) & (a['confidence'] <= 1 + 1e-6)).all()), 'Compact confidence range')
    need(bool(((a['true_class_probability'] >= 0) & (a['true_class_probability'] <= 1 + 1e-6)).all()), 'Compact true-class probability range')
    need(bool(torch.allclose(a['probability_row_sum'], torch.ones_like(a['probability_row_sum']), rtol=0, atol=2e-5)), 'Original normalization check lost')
    for name, a in view['original_scores'].items():
        need(torch.is_tensor(a) and a.ndim == 1 and len(a) == n and bool(torch.isfinite(a).all()),
             'Every original scalar score retained: ' + name)
    return view


def _compact_arrays(view):
    validate_view(view)
    a = view['arrays']
    return (_numpy(a['confidence']), _numpy(a['predicted_class']), _numpy(a['labels']),
        _numpy(a['correct']), _numpy(a['nll_contribution']),
        _numpy(a['brier_sum_classes_contribution']), view['classes'])


def compact_session(session):
    if session is None:
        return None
    out = dict(schema='IMAGENET_COMPACT_NATIVE_SESSION_V1', native_schema=session['schema'],
        metadata=_cpu(session['metadata']), rng_receipt=_cpu(session['rng_receipt']), partitions={})
    for name, p in session['partitions'].items():
        need(p['labels'] is not None, 'This ImageNet storage mode is labelled ID/support only')
        views = {'primary': compact_view(p['probabilities'], p['labels'], p['ids'],
            statistics=p.get('predictive_statistics'), scores=p.get('scores'))}
        for key, control in p.get('controls', {}).items():
            views[key] = compact_view(control['probabilities'], p['labels'], p['ids'],
                statistics=control.get('predictive_statistics'), scores=control.get('scores'))
        out['partitions'][name] = dict(ids=list(p['ids']), ids_sha256=p['ids_sha256'],
            labels=_cpu(p['labels']), role=p['role'], views=views,
            predictor_batch_receipts=_cpu(p.get('predictor_batch_receipts', [])),
            control_metadata={k: {x: _cpu(y) for x, y in v.items() if x not in
                ('probabilities', 'predictive_statistics', 'scores')} for k, v in p.get('controls', {}).items()})
    return out


def _save_new(path, value):
    path = Path(path)
    need(not path.exists(), 'New compact artifact must never overwrite an existing file')
    with path.open('xb') as f:
        torch.save(value, f)
    return dict(mode=MODE, schema=value['schema'], path=str(path), sha256=file_sha256(path),
        dense_payload_written=False, full_original_metrics_retained=True,
        full_native_rng_and_metadata_retained=True)


def save_evaluation(path, payload, reported_metrics):
    primary = compact_session(payload['session'])
    center = compact_session(payload.get('LA_deterministic_same_center_session'))
    views = {}
    method = primary['metadata']['method_id']
    for key in payload['probabilities']:
        if key == 'BA_probability_mean':
            view = primary['partitions']['test']['views']['probability_mean']
        elif key == 'deterministic_same_LA_center':
            need(center is not None, 'Actual retained LA-center session required')
            view = center['partitions']['test']['views']['primary']
        else:
            need(key == method or key == 'BA_logit_mean' and method == 'BA', 'Original declared primary aggregation')
            view = primary['partitions']['test']['views']['primary']
        views[key] = view
    need(set(views) == set(reported_metrics), 'Every original reported primary/control view required')
    excluded = {'probabilities', 'session', 'LA_deterministic_same_center_session', 'scores', 'sample_ids', 'labels'}
    value = dict(schema=EVALUATION_SCHEMA, storage_mode=MODE, dense_payload_written=False,
        test_metric_views=views, primary_session=primary, same_LA_center_session=center,
        metadata={k: _cpu(v) for k, v in payload.items() if k not in excluded},
        original_reported_metrics=_cpu(reported_metrics),
        full_class_probabilities_recoverable_without_prediction_replay=False)
    return _save_new(path, value)


def save_support(path, sessions):
    need(set(sessions) == {'selection_T1', 'selected'}, 'Original T1 and selected support states required')
    value = dict(schema=SUPPORT_SCHEMA, storage_mode=MODE, dense_payload_written=False,
        sessions={k: compact_session(v) for k, v in sessions.items()})
    return _save_new(path, value)


def load_checked(path, sha256, schema):
    need(file_sha256(path) == sha256, 'Compact artifact raw SHA changed')
    value = torch.load(path, map_location='cpu', weights_only=True)
    need(value['schema'] == schema and value['storage_mode'] == MODE and value['dense_payload_written'] is False,
         'Explicit actual compact storage schema required')
    sessions = value['sessions'].values() if schema == SUPPORT_SCHEMA else [value['primary_session'], value['same_LA_center_session']]
    for session in sessions:
        if session is not None:
            for p in session['partitions'].values():
                for view in p['views'].values(): validate_view(view)
    return value


def recompute_metrics(value):
    need(value['schema'] == EVALUATION_SCHEMA, 'Compact evaluation required')
    out = {}
    for key, view in value['test_metric_views'].items():
        result = evaluate_compact(view, sample_ids=view['ids'], bins=10)
        result['bin_sensitivity'] = {}
        for bins in (15, 20):
            sensitivity = evaluate_compact(view, sample_ids=view['ids'], bins=bins,
                include_curve=False, include_per_class=False)
            result['bin_sensitivity'][str(bins)] = {k: sensitivity[k] for k in ('ece_percent', 'aece_percent')}
        out[key] = result
    return out


# evaluate_compact below is mechanically derived from the frozen metrics.evaluate
# with only input acquisition/NLL/Brier rows replaced. All threshold, calibration,
# MMCE, per-class, full-curve and tie-handling code is retained unchanged.

calibration = metrics.calibration
risk_coverage = metrics.risk_coverage
mmce = metrics.mmce
fixed_coverage_risk = metrics.fixed_coverage_risk
per_class_diagnostics = metrics.per_class_diagnostics

def evaluate_compact(view, *, sample_ids=None, bins=10, thresholds=(.8,.85,.9,.95,.99),
             include_curve=True, include_per_class=True, fixed_coverages=(.2,.5,.8)):
    confidence, pred, y, correct, nll_rows, brier_rows, classes = _compact_arrays(view)
    thresholds = tuple(float(value) for value in thresholds)
    if any(not np.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
        raise ValueError('Thresholds must lie in [0,1]')
    if len(set(thresholds)) != len(thresholds):
        raise ValueError('Coverage thresholds must be distinct')
    if sample_ids is not None and (len(sample_ids) != len(y) or len(set(sample_ids)) != len(y)):
        raise ValueError('Sample IDs must be unique and aligned')
    ece, ece_bins = calibration(confidence, correct, bins)
    aece, aece_bins = calibration(confidence, correct, bins, adaptive=True)
    aurc, curve = risk_coverage(confidence, correct)
    result = {'count': len(y), 'classes': classes, 'accuracy_percent': float(correct.mean()*100),
              'ece_percent': ece*100, 'aece_percent': aece*100, 'bins': bins,
              'nll': float(nll_rows.mean()),
              'nll_probability_floor': 1e-300, 'brier_sum_classes': float(brier_rows.mean()),
              'aurc': aurc, 'ece_bins': ece_bins, 'aece_bins': aece_bins, 'coverage': {}}
    result['mmce'] = mmce(confidence, correct, bandwidth=0.4)
    result['mmce_definition'] = {'estimator': 'unweighted_sqrt_V_statistic_including_diagonal',
                                 'kernel': 'exp(-abs(confidence_i-confidence_j)/0.4)',
                                 'bandwidth': 0.4, 'unit': 'fraction_not_percent',
                                 'source': 'https://proceedings.mlr.press/v80/kumar18a/kumar18a.pdf'}
    for threshold in thresholds:
        if not 0 <= threshold <= 1:
            raise ValueError('Thresholds must lie in [0,1]')
        selected = confidence > threshold
        count = int(selected.sum())
        accuracy = float(correct[selected].mean()*100) if count else None
        result['coverage'][str(threshold)] = {
            'selection': 'confidence_strictly_greater_than_threshold', 'selected_count': count,
            'sample_coverage_percent': count/len(y)*100, 'selected_accuracy_percent': accuracy,
            'selected_risk_fraction': 1-accuracy/100 if count else None,
            'selected_true_class_coverage_percent': len(np.unique(y[selected]))/classes*100,
            'predicted_class_diversity_percent': len(np.unique(pred[selected]))/classes*100,
            'meets_target_accuracy': bool(accuracy >= threshold*100) if count else None}
    if include_curve:
        result['risk_coverage'] = curve
    result['risk_at_fixed_coverage'] = fixed_coverage_risk(curve, fixed_coverages)
    if include_per_class:
        result['per_class'] = per_class_diagnostics(confidence, pred, y, classes, thresholds)
    return result
