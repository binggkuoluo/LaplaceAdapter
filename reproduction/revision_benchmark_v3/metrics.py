"""One ID-aligned evaluator; percent calibration and class-summed Brier."""
import numpy as np
from revision_benchmark_v3.binfree import mmce


def _arrays(probabilities, labels):
    p, y = np.asarray(probabilities, dtype=np.float64), np.asarray(labels)
    if p.ndim != 2 or len(p) == 0 or p.shape[1] < 1 or y.shape != (len(p),):
        raise ValueError('Expected nonempty probabilities[N,C] and labels[N]')
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError('Labels must be integers')
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1+1e-6).any():
        raise ValueError('Invalid probabilities')
    if not np.allclose(p.sum(1), 1, rtol=0, atol=2e-5):
        raise ValueError('Probability rows must sum to one')
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError('Invalid labels')
    return p, y.astype(np.int64, copy=False)


def calibration(confidence, correct, bins, adaptive=False):
    if isinstance(bins, bool) or int(bins) != bins or bins < 1:
        raise ValueError('bins must be a positive integer')
    confidence, correct = np.asarray(confidence), np.asarray(correct)
    edges = np.quantile(confidence, np.linspace(0, 1, bins+1)) if adaptive else np.linspace(0, 1, bins+1)
    # First-bin inclusion retains the global minimum; equal-confidence ties stay together.
    assignment = np.searchsorted(edges[1:], confidence, side='left')
    assignment = np.clip(assignment, 0, bins-1)
    total, detail = 0.0, []
    for index in range(bins):
        selected = assignment == index
        count = int(selected.sum())
        accuracy = float(correct[selected].mean()) if count else None
        mean_conf = float(confidence[selected].mean()) if count else None
        if count:
            total += count/len(confidence)*abs(accuracy-mean_conf)
        detail.append({'bin': index, 'lower': float(edges[index]), 'upper': float(edges[index+1]),
                       'count': count, 'accuracy': accuracy, 'mean_confidence': mean_conf})
    return total, detail


def risk_coverage(confidence, correct):
    """Mean prefix risk, averaging over random orders within confidence ties."""
    order = np.argsort(-confidence, kind='stable')
    conf, errors = confidence[order], 1-correct[order].astype(np.float64)
    risk, preceding_n, preceding_e = [], 0, 0.0
    starts = np.r_[0, np.flatnonzero(conf[1:] != conf[:-1])+1]
    ends = np.r_[starts[1:], len(conf)]
    for start, end in zip(starts, ends):
        count = end-start
        error_count = float(errors[start:end].sum())
        k = np.arange(1, count+1, dtype=np.float64)
        risk.extend(((preceding_e + k*error_count/count)/(preceding_n+k)).tolist())
        preceding_n += count
        preceding_e += error_count
    risk = np.asarray(risk)
    return float(risk.mean()), {'coverage': (np.arange(1, len(conf)+1)/len(conf)).tolist(), 'risk': risk.tolist(),
                               'tie_rule': 'expected_uniform_permutation_within_equal_confidence'}


def _group_confidence(confidence, groups, classes):
    result = []
    for label in range(classes):
        values = confidence[groups == label]
        result.append({'count': int(len(values)),
                       'mean': float(values.mean()) if len(values) else None,
                       'p10': float(np.quantile(values, .1)) if len(values) else None,
                       'p50': float(np.quantile(values, .5)) if len(values) else None,
                       'p90': float(np.quantile(values, .9)) if len(values) else None})
    return result


def _rates(numerator, denominator):
    return [float(a/b) if b else None for a, b in zip(numerator, denominator)]


def per_class_diagnostics(confidence, pred, labels, classes, thresholds):
    """Class counts/rates use fractions; empty conditional quantities are null."""
    confidence, pred, labels = map(np.asarray, (confidence, pred, labels))
    truth_count = np.bincount(labels, minlength=classes)
    prediction_count = np.bincount(pred, minlength=classes)
    correct = pred == labels
    result = {'class_ids': list(range(classes)), 'rate_unit': 'fraction_0_to_1',
              'true_class_test_count': truth_count.tolist(),
              'predicted_class_count': prediction_count.tolist(),
              'confidence_by_true_class': _group_confidence(confidence, labels, classes),
              'confidence_by_predicted_class': _group_confidence(confidence, pred, classes),
              'thresholds': {}}
    for threshold in thresholds:
        selected = confidence > threshold
        count = int(selected.sum())
        true_selected = np.bincount(labels[selected], minlength=classes)
        predicted_selected = np.bincount(pred[selected], minlength=classes)
        true_correct = np.bincount(labels[selected & correct], minlength=classes)
        predicted_correct = np.bincount(pred[selected & correct], minlength=classes)
        true_rates = _rates(true_selected, truth_count)
        prediction_rates = _rates(predicted_selected, prediction_count)
        mass = predicted_selected.astype(np.float64)/count if count else None
        nonzero_mass = mass[mass > 0] if mass is not None else None
        normalized_entropy = (float(-(nonzero_mass*np.log(nonzero_mass)).sum()/np.log(classes))
                              if count and classes > 1 else 0.0 if count else None)
        valid_rates = [value for value in true_rates if value is not None]
        result['thresholds'][str(threshold)] = {
            'true_class_selected_count': true_selected.tolist(),
            'predicted_class_selected_count': predicted_selected.tolist(),
            'true_class_selected_correct_count': true_correct.tolist(),
            'predicted_class_selected_correct_count': predicted_correct.tolist(),
            'true_class_selection_rate': true_rates,
            'predicted_class_selection_rate': prediction_rates,
            'selected_accuracy_by_true_class': _rates(true_correct, true_selected),
            'selected_accuracy_by_predicted_class': _rates(predicted_correct, predicted_selected),
            'high_confidence_prediction_mass': mass.tolist() if mass is not None else [None]*classes,
            'normalized_prediction_mass_entropy': normalized_entropy,
            'zero_selected_true_class_count': int((true_selected == 0).sum()),
            'zero_selected_predicted_class_count': int((predicted_selected == 0).sum()),
            'zero_selected_true_class_fraction': float((true_selected == 0).mean()),
            'zero_selected_predicted_class_fraction': float((predicted_selected == 0).mean()),
            'true_class_selection_rate_macro': float(np.mean(valid_rates)) if valid_rates else None,
            'true_class_selection_rate_micro': count/len(labels),
            'macro_excludes_classes_without_test_samples': True,
            'class_selection_rate_min_median_max':
                [float(np.min(valid_rates)), float(np.median(valid_rates)), float(np.max(valid_rates))]
                if valid_rates else [None]*3,
        }
    return result


def fixed_coverage_risk(curve, requested=(.2, .5, .8)):
    """Ceil(q*N) prefix; ties use the same expected ordering as AURC."""
    count = len(curve['risk'])
    result = {}
    for coverage in requested:
        coverage = float(coverage)
        if not np.isfinite(coverage) or not 0 < coverage <= 1:
            raise ValueError('Fixed coverage must lie in (0,1]')
        rank = min(count, max(1, int(np.ceil(coverage*count))))
        result[str(coverage)] = {'requested_coverage': coverage, 'selected_count': rank,
                                'achieved_coverage': rank/count, 'risk': curve['risk'][rank-1],
                                'rounding': 'ceil_requested_coverage_times_N',
                                'tie_rule': curve['tie_rule'],
                                'deployment_threshold_guarantee': False}
    return result


def evaluate(probabilities, labels, *, sample_ids=None, bins=10, thresholds=(.8,.85,.9,.95,.99),
             include_curve=True, include_per_class=True, fixed_coverages=(.2,.5,.8)):
    p, y = _arrays(probabilities, labels)
    thresholds = tuple(float(value) for value in thresholds)
    if any(not np.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
        raise ValueError('Thresholds must lie in [0,1]')
    if len(set(thresholds)) != len(thresholds):
        raise ValueError('Coverage thresholds must be distinct')
    if sample_ids is not None and (len(sample_ids) != len(y) or len(set(sample_ids)) != len(y)):
        raise ValueError('Sample IDs must be unique and aligned')
    pred = p.argmax(1)
    confidence, correct = p.max(1), pred == y
    ece, ece_bins = calibration(confidence, correct, bins)
    aece, aece_bins = calibration(confidence, correct, bins, adaptive=True)
    target = np.zeros_like(p)
    target[np.arange(len(y)), y] = 1
    aurc, curve = risk_coverage(confidence, correct)
    result = {'count': len(y), 'classes': p.shape[1], 'accuracy_percent': float(correct.mean()*100),
              'ece_percent': ece*100, 'aece_percent': aece*100, 'bins': bins,
              'nll': float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()),
              'nll_probability_floor': 1e-300, 'brier_sum_classes': float(np.square(p-target).sum(1).mean()),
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
            'selected_true_class_coverage_percent': len(np.unique(y[selected]))/p.shape[1]*100,
            'predicted_class_diversity_percent': len(np.unique(pred[selected]))/p.shape[1]*100,
            'meets_target_accuracy': bool(accuracy >= threshold*100) if count else None}
    if include_curve:
        result['risk_coverage'] = curve
    result['risk_at_fixed_coverage'] = fixed_coverage_risk(curve, fixed_coverages)
    if include_per_class:
        result['per_class'] = per_class_diagnostics(confidence, pred, y, p.shape[1], thresholds)
    return result
