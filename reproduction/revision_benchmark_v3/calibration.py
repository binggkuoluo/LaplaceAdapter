"""Held-out ID output temperature scaling. No model, dataset or test fitting."""
import hashlib
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

SCHEMA = 'V3_OUTPUT_TS_V1'
BETA_BOUNDS = (.1, 20.)
PROBABILITY_FLOOR = 1e-300
ALLOWED_SPLITS = ('val', 'validation', 'heldout_id_calibration')


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _ids(values, name):
    values = list(values)
    if any(not isinstance(item, str) or not item for item in values) or len(set(values)) != len(values):
        raise ValueError(name + ' IDs must be unique nonempty strings')
    return values


def build_calibration_contract(calibration_ids, labels, *, source_split, train_ids, test_ids,
                               num_classes, namespace, ood_ids=(), max_per_class=16):
    """Validate actual IDs, balanced class budget and exclusion from fit/test/OOD."""
    if source_split not in ALLOWED_SPLITS:
        raise ValueError('Calibration must originate from an explicit held-out ID validation split')
    if isinstance(num_classes, bool) or int(num_classes) != num_classes or num_classes < 1:
        raise ValueError('num_classes must be a positive integer')
    if isinstance(max_per_class, bool) or int(max_per_class) != max_per_class or max_per_class < 1:
        raise ValueError('max_per_class must be a positive integer')
    if not isinstance(namespace, str) or not namespace:
        raise ValueError('A dataset/split namespace is required')
    cal = _ids(calibration_ids, 'calibration')
    train, test, ood = (_ids(values, name) for values, name in
                        ((train_ids, 'train'), (test_ids, 'test'), (ood_ids, 'OOD')))
    if set(cal) & (set(train) | set(test) | set(ood)):
        raise ValueError('Calibration IDs overlap training, final test or OOD IDs')
    y = np.asarray(labels)
    if y.shape != (len(cal),):
        raise ValueError('Calibration labels are not aligned with IDs')
    base = {'schema': SCHEMA, 'source_split': source_split, 'namespace': namespace,
            'num_classes': int(num_classes), 'calibration_ids': cal,
            'excluded_ID_counts': {'train': len(train), 'test': len(test), 'OOD': len(ood)},
            'excluded_ID_hashes': {'train': _hash(train), 'test': _hash(test), 'OOD': _hash(ood)},
            'extra_label_budget': len(cal), 'max_per_class': int(max_per_class)}
    if not len(cal):
        base.update(status='unavailable', reason='zero_shared_per_class_calibration_budget',
                    labels=[], per_class_count=[0]*int(num_classes), per_class_budget=0)
    else:
        if not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= num_classes:
            raise ValueError('Calibration labels must be integer class IDs in range')
        counts = np.bincount(y, minlength=int(num_classes))
        if counts.min() == 0 or counts.min() != counts.max() or counts.max() > max_per_class:
            raise ValueError('Calibration must contain the same positive budget for every class')
        base.update(status='valid', labels=y.astype(np.int64).tolist(),
                    per_class_count=counts.tolist(), per_class_budget=int(counts[0]))
    base['information_budget_sha256'] = _hash({key: base[key] for key in
        ('namespace', 'source_split', 'num_classes', 'calibration_ids', 'labels', 'per_class_budget')})
    base['contract_sha256'] = _hash(base)
    return base


def _contract(contract):
    if not isinstance(contract, dict) or contract.get('schema') != SCHEMA:
        raise ValueError('Unknown calibration contract')
    original = dict(contract)
    recorded = original.pop('contract_sha256', None)
    if recorded != _hash(original) or original.get('status') != 'valid':
        raise ValueError('Invalid, altered or unavailable calibration contract')
    if original['source_split'] not in ALLOWED_SPLITS:
        raise ValueError('Test/OOD/train fitting is forbidden')


def _probabilities(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or min(p.shape) < 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected finite probabilities[N,C] in [0,1]')
    if not np.allclose(p.sum(1), 1, atol=2e-5, rtol=0):
        raise ValueError('Input probabilities are not normalized')
    return p


def apply_output_temperature(probabilities, temperature):
    p = _probabilities(probabilities)
    if isinstance(temperature, (bool, np.bool_)):
        raise ValueError('Temperature must be finite and positive')
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    z = np.log(np.maximum(p, PROBABILITY_FLOOR))/temperature
    return np.exp(z-logsumexp(z, axis=1, keepdims=True))


def fit_output_temperature(probabilities, labels, contract, *, sample_ids, method_id,
                           role='calibration', xatol=1e-8, maxiter=500):
    """Fit one method on exactly its declared common calibration IDs, never test."""
    _contract(contract)
    if role != 'calibration':
        raise ValueError('Only calibration-role probabilities may fit temperature')
    if _ids(sample_ids, 'prediction') != contract['calibration_ids']:
        raise ValueError('Prediction IDs/order do not match the calibration contract')
    y = np.asarray(labels)
    if not np.issubdtype(y.dtype, np.integer) or y.tolist() != contract['labels']:
        raise ValueError('Calibration labels/order differ from the contract')
    p = _probabilities(probabilities)
    if p.shape != (len(y), contract['num_classes']):
        raise ValueError('Probability rows/classes differ from the calibration contract')
    if not isinstance(method_id, str) or not method_id:
        raise ValueError('method_id is required')
    if not np.isfinite(xatol) or xatol <= 0 or isinstance(maxiter, bool) or int(maxiter) != maxiter or maxiter < 1:
        raise ValueError('Invalid optimization stopping rule')
    logp = np.log(np.maximum(p, PROBABILITY_FLOOR))
    rows = np.arange(len(y))

    def objective(beta):
        z = float(beta)*logp
        return float(np.mean(logsumexp(z, axis=1)-z[rows, y]))

    receipt = {'schema': SCHEMA, 'method_id': method_id, 'status': 'fit_failed',
               'contract_sha256': contract['contract_sha256'],
               'information_budget_sha256': contract['information_budget_sha256'],
               'source_split': contract['source_split'], 'fit_role': role,
               'calibration_count': len(y), 'per_class_budget': contract['per_class_budget'],
               'fitting_protocol': {'operator': 'softmax(beta*log(max(pbar,1e-300)))',
                                    'beta_bounds': list(BETA_BOUNDS), 'temperature_bounds': [.05, 10.],
                                    'objective': 'mean_natural_log_NLL_float64',
                                    'solver': 'scipy_minimize_scalar_bounded', 'xatol': float(xatol),
                                    'maxiter': int(maxiter), 'probability_floor': PROBABILITY_FLOOR},
               'nll_input_probabilities': float(-logp[rows, y].mean()),
               'nll_output_TS_at_T1': objective(1.), 'beta': None, 'temperature': None,
               'boundary_hit': None, 'accepted': False,
               'test_or_OOD_used_for_fit': False}
    try:
        optimized = minimize_scalar(objective, bounds=BETA_BOUNDS, method='bounded',
                                    options={'xatol': float(xatol), 'maxiter': int(maxiter)})
        receipt['optimizer'] = {'success': bool(optimized.success), 'message': str(optimized.message),
                                'nfev': int(optimized.nfev), 'nit': int(getattr(optimized, 'nit', 0)),
                                'beta': float(optimized.x), 'nll': float(optimized.fun)}
        candidates = [(1., 'T1'), (BETA_BOUNDS[0], 'lower_beta_bound'),
                      (BETA_BOUNDS[1], 'upper_beta_bound'), (float(optimized.x), 'optimizer')]
        scored = [(objective(beta), beta, origin) for beta, origin in candidates]
        receipt['candidate_checks'] = [{'beta': beta, 'nll': loss, 'source': origin}
                                        for loss, beta, origin in scored]
        if not optimized.success or not np.isfinite(optimized.fun):
            receipt['failure_reason'] = 'optimizer_did_not_converge'
            return receipt
        best = min(value[0] for value in scored)
        tied = [value for value in scored if value[0]-best <= 1e-12*max(1., abs(best))]
        loss, beta, origin = min(tied, key=lambda value: (abs(value[1]-1.), value[1]))
        receipt.update(status='fit_complete', beta=float(beta), temperature=float(1/beta),
                       nll_after=float(loss), selected_from=origin,
                       boundary_hit=bool(abs(beta-BETA_BOUNDS[0]) <= 1e-7 or abs(beta-BETA_BOUNDS[1]) <= 1e-7),
                       accepted=True, objective_tie_rule='prefer_beta_nearest_one_within_relative_1e-12')
        return receipt
    except (ValueError, ArithmeticError, RuntimeError) as error:
        receipt['failure_reason'] = type(error).__name__ + ': ' + str(error)
        return receipt


def assert_common_information_budget(receipts):
    receipts = list(receipts)
    if not receipts or any(item.get('status') != 'fit_complete' for item in receipts):
        raise ValueError('All methods must have a completed calibration receipt')
    signatures = {(item['information_budget_sha256'], _hash(item['fitting_protocol'])) for item in receipts}
    if len(signatures) != 1:
        raise ValueError('Methods use different calibration IDs/budgets or fitting protocols')
    return {'status': 'same_information_budget_and_fitting_rule', 'methods': [item['method_id'] for item in receipts],
            'information_budget_sha256': receipts[0]['information_budget_sha256'],
            'temperatures_need_not_match': True}
