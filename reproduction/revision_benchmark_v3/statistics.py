"""Paired analysis primitives; outputs describe uncertainty levels explicitly.

No model/torch import. A bootstrap over test images never increases the number
of trained models. All methods in a contrast must arrive already ID-aligned.
"""
import hashlib
import itertools

import numpy as np

DEFAULT_BOOTSTRAP = 10000
DEFAULT_SEED = 20261030


def _finite(values, name, ndim=None):
    result = np.asarray(values, dtype=np.float64)
    if not result.size or not np.isfinite(result).all() or (ndim is not None and result.ndim != ndim):
        raise ValueError(name + ' must be a nonempty finite array with the declared shape')
    return result


def _count(value, name):
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return int(value)


def _json_number(value):
    value = np.asarray(value)
    return float(value) if value.ndim == 0 else value.tolist()


def _interval(values):
    return [float(value) for value in np.quantile(values, [.025, .975])]


def summarize_runs(values, *, seed_axis=-1, expected_seeds=3, allow_incomplete=False):
    values = _finite(values, 'run values')
    if values.ndim == 0:
        raise ValueError('An explicit training/support-seed axis is required')
    axis = int(seed_axis)
    count = values.shape[axis]
    expected_seeds = _count(expected_seeds, 'expected_seeds')
    if count != expected_seeds and not allow_incomplete:
        raise ValueError('Incomplete seed set; do not silently report it as the full protocol')
    return {'seed_count': count, 'expected_seed_count': expected_seeds,
            'complete': count == expected_seeds, 'mean': _json_number(values.mean(axis=axis)),
            'sample_SD': _json_number(values.std(axis=axis, ddof=1)) if count > 1 else None,
            'SD_ddof': 1, 'individual_values': values.tolist(),
            'warning': 'Three seed values do not establish Gaussian approximation validity or high-power inference.'}


def paired_dataset_bootstrap(left, right, *, n_bootstrap=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED,
                             return_replicates=False, return_indices=False):
    """Arrays[D_dataset,S_shot,K_seed]; resample D and whole cross-shot K vectors."""
    left, right = _finite(left, 'left', 3), _finite(right, 'right', 3)
    if left.shape != right.shape:
        raise ValueError('Paired metric arrays must have identical dataset/shot/seed axes')
    repetitions = _count(n_bootstrap, 'n_bootstrap')
    difference = left-right
    datasets, shots, seeds = difference.shape
    rng = np.random.default_rng(seed)
    values = np.empty(repetitions)
    digest = hashlib.sha256()
    saved = []
    for index in range(repetitions):
        d = rng.integers(datasets, size=datasets)
        k = rng.integers(seeds, size=(datasets, seeds))
        rows = difference[d]
        picked = np.take_along_axis(rows, np.broadcast_to(k[:, None, :], rows.shape), axis=2)
        values[index] = picked.mean()
        digest.update(d.astype('<i8').tobytes())
        digest.update(k.astype('<i8').tobytes())
        if return_indices:
            saved.append({'dataset_indices': d.tolist(), 'whole_shot_seed_indices': k.tolist()})
    result = {'point_difference_left_minus_right': float(difference.mean()),
              'CI95_percentile': _interval(values), 'n_bootstrap': repetitions, 'seed': int(seed),
              'axes': ['dataset', 'shot', 'training_or_support_seed'],
              'shape': list(left.shape), 'shots_resampled_independently': False,
              'unit': 'dataset_blocks_then_whole_cross_shot_seed_vectors',
              'resample_indices_sha256': digest.hexdigest(),
              'uncertainty_level': 'finite_task_suite_and_observed_training_seed_hierarchical_bootstrap',
              'methods_share_all_resampling_indices': True}
    if return_replicates:
        result['replicate_differences'] = values.tolist()
    if return_indices:
        result['resampling_indices'] = saved
    return result


def exact_signflip(block_differences, *, max_blocks=20):
    difference = _finite(block_differences, 'paired block differences', 1)
    count = len(difference)
    if count > max_blocks:
        raise ValueError('Exact enumeration exceeds the predeclared block cap')
    signs = 2*((np.arange(1 << count, dtype=np.uint64)[:, None] >>
                np.arange(count, dtype=np.uint64)) & 1).astype(np.float64)-1
    statistics = (signs @ difference)/count
    observed = float(difference.mean())
    tolerance = 1e-14*max(1., abs(observed))
    p = float((np.abs(statistics) >= abs(observed)-tolerance).mean())
    return {'point_difference': observed, 'two_sided_exact_p': p, 'blocks': count,
            'enumerated_sign_patterns': 1 << count, 'all_block_differences': difference.tolist(),
            'null_assumption': 'exchangeability_of_whole_paired_block_signs',
            'three_block_minimum_possible_two_sided_p': .25 if count == 3 else None}


def holm_adjust(p_values):
    mapping = isinstance(p_values, dict)
    keys = list(p_values) if mapping else None
    p = np.asarray(list(p_values.values()) if mapping else p_values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('p-values must be a one-dimensional finite array in [0,1]')
    order = np.argsort(p, kind='stable')
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return dict(zip(keys, adjusted.tolist())) if mapping else adjusted.tolist()


def family_metadata(backbones=('RN50', 'ViT-B/16'), ood_backbones=('RN50',)):
    """Predeclared candidates; membership is metadata, never inferred from p-values."""
    backbones, ood_backbones = tuple(backbones), tuple(ood_backbones)
    if not backbones or len(set(backbones)) != len(backbones) or len(set(ood_backbones)) != len(ood_backbones):
        raise ValueError('Backbone names must be nonempty/distinct')
    comparisons = ('BA_logit_mean', 'CLAP')
    families = {}

    def add(family, names, bones):
        tests = []
        for bone, reference, (metric, threshold) in itertools.product(bones, comparisons, names):
            tests.append({'test_id': '%s|%s|LA-vs-%s|%s|%s' % (family, bone, reference, metric, threshold),
                          'backbone': bone, 'left': 'LA', 'right': reference,
                          'metric': metric, 'threshold': threshold})
        families[family] = {'family_size': len(tests), 'multiplicity': 'Holm_within_family',
                            'alpha': .05, 'tests': tests, 'status': 'predeclared_metadata_not_computed'}

    add('classification_ACC_ECE', [('accuracy_percent', None), ('ece_percent', None)], backbones)
    add('NLL', [('nll', None)], backbones)
    coverage = [(metric, threshold) for threshold in (.8, .9, .99)
                for metric in ('sample_coverage_percent', 'selected_true_class_coverage_percent',
                               'predicted_class_diversity_percent')]
    coverage.append(('aurc', None))
    add('coverage40', coverage, backbones)
    add('OOD_MSP', [('auroc', None), ('fpr95', None)], ood_backbones)
    return {'families': families, 'BA_primary_identity': 'softmax_mean_logits_official',
            'BA_probability_mean': 'same_actual_draws_separate_aggregation_control_paired_CI',
            'supportive_CI_only': ['aece_percent', 'brier_sum_classes', 'mmce',
                                  'coverage_at_0.85_and_0.95', 'component_and_TS_contrasts'],
            'global_across_family_FWER_claim': False,
            'three_OOD_training_seeds_are_not_eighteen_independent_runs': True}


def coverage_family_metadata():
    return family_metadata()['families']['coverage40']


def ood_seed_bundle_summary(values):
    """values[K_training_seed,O_OOD_set]; six sets stay together per trained model."""
    values = _finite(values, 'OOD seed/set values', 2)
    within_seed = values.mean(axis=1)
    return {'point_macro': float(within_seed.mean()),
            'per_training_seed_six_set_macro': within_seed.tolist(),
            'sample_SD_across_training_seeds': float(within_seed.std(ddof=1)) if len(values) > 1 else None,
            'SD_ddof': 1, 'training_seed_count': values.shape[0], 'OOD_set_count': values.shape[1],
            'independent_training_replicates': values.shape[0],
            'OOD_sets_do_not_multiply_training_replicates': True}


def paired_ood_bundle_bootstrap(left, right, *, n_bootstrap=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED,
                                return_replicates=False, return_indices=False):
    left, right = _finite(left, 'left OOD values', 2), _finite(right, 'right OOD values', 2)
    if left.shape != right.shape:
        raise ValueError('OOD seed/set paired axes differ')
    difference = left-right
    seeds, sets = difference.shape
    repetitions = _count(n_bootstrap, 'n_bootstrap')
    rng = np.random.default_rng(seed)
    draws, saved = np.empty(repetitions), []
    digest = hashlib.sha256()
    for index in range(repetitions):
        k = rng.integers(seeds, size=seeds)  # One global model draw for all OOD sets.
        o = rng.integers(sets, size=sets)
        draws[index] = difference[np.ix_(k, o)].mean()
        digest.update(k.astype('<i8').tobytes())
        digest.update(o.astype('<i8').tobytes())
        if return_indices:
            saved.append({'whole_OOD_bundle_training_seed_indices': k.tolist(), 'OOD_set_indices': o.tolist()})
    result = {'point_difference_left_minus_right': float(difference.mean()),
              'CI95_percentile': _interval(draws), 'n_bootstrap': repetitions, 'seed': int(seed),
              'resampling': 'crossed_global_training_seed_bundles_and_OOD_dataset_blocks',
              'independent_training_replicates': seeds, 'OOD_set_count': sets,
              'resample_indices_sha256': digest.hexdigest(),
              'seed_level_signflip': exact_signflip(difference.mean(axis=1)),
              'conditional_test_sampling_CI_is_separate': True}
    if return_replicates:
        result['replicate_differences'] = draws.tolist()
    if return_indices:
        result['resampling_indices'] = saved
    return result


def _score_run(run):
    def pair(ids, scores):
        ids = list(ids)
        scores = _finite(scores, 'OOD score vector', 1)
        if len(ids) != len(scores) or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError('Scores require aligned unique nonempty string IDs')
        return ids, scores
    inside = pair(run['id_ids'], run['id_scores'])
    if not isinstance(run['ood'], dict) or not run['ood']:
        raise ValueError('At least one named OOD set is required')
    outside = {name: pair(item['ids'], item['scores']) for name, item in sorted(run['ood'].items())}
    return inside, outside


def conditional_ood_bootstrap(left, right, *, metric_fn=None, metrics=('auroc', 'fpr95'),
                              n_bootstrap=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED,
                              return_replicates=False, return_indices=False):
    """Paired stratified test bootstrap, conditional on ONE fixed trained-model pair.

    run = {id_ids:[str], id_scores:[float],
           ood:{name:{ids:[str],scores:[float]}}}. Shared ID indices are drawn
    once per repetition and used in every OOD set; actual prevalences stay fixed.
    """
    if metric_fn is None:
        from revision_benchmark_v3.ood_metrics import ood_metrics
        metric_fn = ood_metrics
    (id_left, score_left), ood_left = _score_run(left)
    (id_right, score_right), ood_right = _score_run(right)
    if id_left != id_right or set(ood_left) != set(ood_right):
        raise ValueError('Paired ID order/OOD set names differ')
    for name in ood_left:
        if ood_left[name][0] != ood_right[name][0]:
            raise ValueError('Paired OOD sample IDs/order differ: ' + name)
    names, metrics = list(ood_left), tuple(metrics)
    if not metrics or len(set(metrics)) != len(metrics):
        raise ValueError('Distinct metric names are required')
    point = {}
    for name in names:
        a, b = metric_fn(score_left, ood_left[name][1]), metric_fn(score_right, ood_right[name][1])
        point[name] = {metric: float(a[metric]-b[metric]) for metric in metrics}
    repetitions = _count(n_bootstrap, 'n_bootstrap')
    rng, digest = np.random.default_rng(seed), hashlib.sha256()
    draws = {name: {metric: np.empty(repetitions) for metric in metrics} for name in names}
    saved = []
    for index in range(repetitions):
        id_indices = rng.integers(len(score_left), size=len(score_left))
        digest.update(id_indices.astype('<i8').tobytes())
        outside_indices = {}
        for name in names:
            a, b = ood_left[name][1], ood_right[name][1]
            o = rng.integers(len(a), size=len(a))
            outside_indices[name] = o.tolist() if return_indices else None
            digest.update(o.astype('<i8').tobytes())
            ma = metric_fn(score_left[id_indices], a[o])
            mb = metric_fn(score_right[id_indices], b[o])
            for metric in metrics:
                draws[name][metric][index] = ma[metric]-mb[metric]
        if return_indices:
            saved.append({'shared_ID_indices_all_OOD_sets': id_indices.tolist(), 'OOD_indices': outside_indices})

    def summarise(observed, values):
        p = (1+int((np.abs(values-observed) >= abs(observed)).sum()))/(repetitions+1)
        result = {'point_difference_left_minus_right': float(observed), 'CI95_percentile': _interval(values),
                  'conditional_centered_bootstrap_two_sided_p': float(p)}
        if return_replicates:
            result['replicate_differences'] = values.tolist()
        return result

    per_set = {name: {metric: summarise(point[name][metric], draws[name][metric]) for metric in metrics}
               for name in names}
    macro = {metric: summarise(np.mean([point[name][metric] for name in names]),
                               np.mean([draws[name][metric] for name in names], axis=0)) for metric in metrics}
    result = {'per_OOD_set': per_set, 'equal_set_macro': macro,
              'n_bootstrap': repetitions, 'seed': int(seed), 'shared_ID_resampling_across_all_OOD_sets': True,
              'uncertainty_level': 'test_sampling_conditional_on_one_fixed_trained_model_pair',
              'independent_training_replicates_created': 0,
              'conditional_p_not_a_training_seed_significance_test': True,
              'actual_sample_counts': {'ID': len(score_left),
                                       'OOD': {name: len(ood_left[name][1]) for name in names}},
              'resample_indices_sha256': digest.hexdigest()}
    if return_indices:
        result['resampling_indices'] = saved
    return result
