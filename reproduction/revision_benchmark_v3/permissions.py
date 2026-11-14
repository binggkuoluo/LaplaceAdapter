"""Explicit production gate; small CPU synthetic engineering is separate."""
import json
import os
from pathlib import Path

_TRACKING=Path(__file__).resolve().parent.parent/'execution_tracking'
GATE = _TRACKING/'revision_execution_authorization_20261030.json'
if not GATE.is_file():
    GATE = _TRACKING/'revision_review_gate_20261030.json'


def require_execution(operation, *, diagnostic=False, metadata=None, device='cpu'):
    if diagnostic and (metadata or {}).get('synthetic_fixture') is True and str(device) == 'cpu':
        return {'scope': 'synthetic_CPU_engineering_only', 'scientific_results': False}
    external = os.environ.get('LAPLACE_EXECUTION_POLICY')
    if external:
        path = Path(external).expanduser().resolve()
        data = json.loads(path.read_text(encoding='utf-8'))
        known = {'fit', 'predict', 'posterior', 'OOD'}
        allowed = data.get('allowed_operations')
        if (data.get('schema') != 'LAPLACE_LOCAL_EXECUTION_POLICY_V1'
                or not isinstance(data.get('policy_id'), str) or not data['policy_id']
                or not isinstance(allowed, dict) or set(allowed) != known
                or any(not isinstance(v, bool) for v in allowed.values())):
            raise ValueError('Malformed explicit local execution policy')
        if operation not in known or allowed[operation] is not True:
            raise PermissionError('Operation disabled by local execution policy: ' + operation)
        return {'scope': 'explicit_local_execution_policy', 'gate_id': data['policy_id'],
                'policy_path': str(path)}
    data = json.loads(GATE.read_text(encoding='utf-8'))
    field = {'fit': 'new_training_allowed',
             'predict': 'new_model_prediction_or_temperature_reevaluation_allowed',
             'posterior': 'new_posterior_or_curvature_experiments_allowed',
             'OOD': 'new_OOD_ablation_efficiency_robustness_experiments_allowed'}[operation]
    if data.get(field) is not True:
        raise PermissionError('Real-data/model execution remains on HOLD: ' + operation)
    return {'scope': 'explicitly_authorized_execution', 'gate_id': data['gate_id']}
