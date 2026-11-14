"""Synthetic CPU-only pipeline checks; outputs are never scientific results."""
import json
import os
from pathlib import Path


def run(output):
    from revision_benchmark_v3.check_common import run as common
    from revision_benchmark_v3.check_formal import check
    target = Path(output).resolve()
    target.mkdir(parents=True, exist_ok=False)
    common_result = common()
    # The archived test includes a negative non-diagnostic invocation, which
    # must reach the research-bank validator and reject the synthetic fixture.
    # A local temporary policy replaces the old server-specific approval file.
    policy = target / 'synthetic_test_policy.json'
    policy.write_text(json.dumps(dict(schema='LAPLACE_LOCAL_EXECUTION_POLICY_V1',
        policy_id='synthetic_CPU_test_negative_fixture_rejection',
        allowed_operations=dict(fit=True, predict=False, posterior=False, OOD=False))), encoding='utf-8')
    previous = os.environ.get('LAPLACE_EXECUTION_POLICY')
    try:
        os.environ['LAPLACE_EXECUTION_POLICY'] = str(policy)
        report = check(target / 'nine_method_pipeline', device='cpu')
    finally:
        if previous is None:
            os.environ.pop('LAPLACE_EXECUTION_POLICY', None)
        else:
            os.environ['LAPLACE_EXECUTION_POLICY'] = previous
    result = dict(status='passed', synthetic_fixture_only=True, device='cpu',
                  research_results=False, common_checks=common_result,
                  tested_methods=report['tested_methods'],
                  all_nine_methods_fit_export_load_evaluate=report['all_nine_methods_fit_export_load_evaluate'])
    (target / 'portable_smoke.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result
