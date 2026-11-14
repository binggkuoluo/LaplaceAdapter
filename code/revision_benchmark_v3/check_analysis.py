"""Small CPU-only analysis engineering checks; no model, images or old results."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import traceback

import numpy as np
import scipy

from revision_benchmark_v3 import calibration as ts
from revision_benchmark_v3 import metrics
from revision_benchmark_v3 import statistics as stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, function):
        try:
            function()
            checks.append({'name': name, 'passed': True})
        except Exception as error:
            checks.append({'name': name, 'passed': False, 'error': repr(error),
                           'traceback': traceback.format_exc()})

    def rejects(function):
        try:
            function()
        except (ValueError, TypeError):
            return
        raise AssertionError('Expected an input/identity rejection')

    p = np.array([[.96,.02,.02],[.7,.2,.1],[.1,.8,.1],[.01,.01,.98],[.2,.3,.5]])
    y = np.array([0,1,1,2,2])

    def legacy_parity():
        from revision_benchmark.metrics import evaluate as original
        before = original(p, y)
        after = metrics.evaluate(p, y, include_per_class=False)
        for name, value in before.items():
            if name == 'coverage':
                for threshold, row in value.items():
                    for key, expected in row.items():
                        assert after[name][threshold][key] == expected
            else:
                assert after[name] == value, name
    check('existing_metric_bin_AURC_MMCE_definitions_preserved_exactly', legacy_parity)

    def per_class():
        result = metrics.evaluate(p, y)
        row = result['per_class']['thresholds']['0.8']
        assert row['true_class_selected_count'] == [1,0,1]
        assert row['predicted_class_selected_count'] == [1,0,1]
        assert row['true_class_selection_rate'] == [1.,0.,.5]
        assert row['true_class_selection_rate_macro'] == .5
        assert row['true_class_selection_rate_micro'] == .4
        assert row['zero_selected_true_class_count'] == 1
        assert result['per_class']['confidence_by_true_class'][1]['p50'] == .75
        empty = result['per_class']['thresholds']['0.99']
        assert empty['high_confidence_prediction_mass'] == [None]*3
        assert result['coverage']['0.99']['selected_risk_fraction'] is None
        assert result['risk_at_fixed_coverage']['0.5']['selected_count'] == 3
        assert result['risk_at_fixed_coverage']['0.5']['achieved_coverage'] == .6
        assert result['risk_at_fixed_coverage']['0.8']['risk'] == .25
        json.dumps(result, allow_nan=False)
    check('known_per_class_counts_macro_micro_empty_and_fixed_coverage', per_class)

    def ties():
        tied = np.full((6, 2), .5)
        labels = np.array([0,1,0,1,0,1])
        result = metrics.evaluate(tied, labels, thresholds=(.5,))
        assert result['coverage']['0.5']['selected_count'] == 0
        assert result['aurc'] == .5 and result['ece_percent'] == 0
        assert result['aece_percent'] == 0
        assert sum(row['count'] for row in result['aece_bins']) == 6
        assert result['risk_at_fixed_coverage']['0.2']['risk'] == .5
        assert metrics.evaluate(tied[::-1], labels[::-1])['aurc'] == result['aurc']
        absent = metrics.evaluate(p[:2], np.array([0,1]))['per_class']
        assert absent['confidence_by_true_class'][2]['mean'] is None
        assert absent['thresholds']['0.8']['true_class_selection_rate'][2] is None
    check('exact_confidence_ties_minimum_bin_and_absent_classes', ties)
    check('invalid_duplicate_threshold_rejected', lambda: rejects(lambda: metrics.evaluate(p,y,thresholds=(.8,.8))))
    check('invalid_ID_alignment_rejected', lambda: rejects(lambda: metrics.evaluate(p,y,sample_ids=['x']*5)))

    left = np.array([[[0,1,2],[100,101,102]], [[10,11,12],[110,111,112]]], dtype=float)
    right = np.zeros_like(left)

    def hierarchy():
        result = stats.paired_dataset_bootstrap(left, right, n_bootstrap=37, seed=41,
                                               return_indices=True, return_replicates=True)
        for index, draw in enumerate(result['resampling_indices']):
            expected = np.mean([left[d][:, k].mean() for d, k in
                                zip(draw['dataset_indices'], draw['whole_shot_seed_indices'])])
            # The reference averages per dataset first; the implementation
            # averages the concatenated equal-sized blocks (float64 order only).
            np.testing.assert_allclose(result['replicate_differences'][index], expected,
                                       rtol=0, atol=1e-12)
        inverse = stats.paired_dataset_bootstrap(right,left,n_bootstrap=37,seed=41,return_replicates=True)
        assert np.array_equal(np.asarray(inverse['replicate_differences']),
                              -np.asarray(result['replicate_differences']))
        default = stats.paired_dataset_bootstrap(left, right)
        assert default['n_bootstrap'] == 10000
        assert default == stats.paired_dataset_bootstrap(left,right)
    check('paired_dataset_whole_shot_seed_bootstrap_10000_replay_and_sign', hierarchy)

    def inference():
        assert stats.exact_signflip([1,1,1])['two_sided_exact_p'] == .25
        assert stats.exact_signflip([0,0,0])['two_sided_exact_p'] == 1
        assert stats.exact_signflip(np.ones(11))['two_sided_exact_p'] == 2/2048
        assert np.allclose(stats.holm_adjust([.01,.04,.03]), [.03,.06,.06])
        summary = stats.summarize_runs([1,2,3])
        assert summary['mean'] == 2 and summary['sample_SD'] == 1 and summary['SD_ddof'] == 1
        rejects(lambda: stats.summarize_runs([1,2]))
        assert stats.summarize_runs([1,2],allow_incomplete=True)['complete'] is False
        family = stats.family_metadata()['families']
        assert family['classification_ACC_ECE']['family_size'] == 8
        assert family['NLL']['family_size'] == 4
        assert family['coverage40']['family_size'] == 40
        assert len({item['test_id'] for item in family['coverage40']['tests']}) == 40
        assert family['OOD_MSP']['family_size'] == 4
    check('ddof1_exact_signflip_Holm_and_predeclared_coverage40_family', inference)

    def ood_bundle():
        values = np.arange(18).reshape(3,6)/20
        summary = stats.ood_seed_bundle_summary(values)
        assert summary['independent_training_replicates'] == 3
        result = stats.paired_ood_bundle_bootstrap(values, np.zeros_like(values), n_bootstrap=37,
                                                 return_indices=True, return_replicates=True)
        for index, draw in enumerate(result['resampling_indices']):
            expected = values[np.ix_(draw['whole_OOD_bundle_training_seed_indices'],draw['OOD_set_indices'])].mean()
            assert expected == result['replicate_differences'][index]
        assert result['seed_level_signflip']['three_block_minimum_possible_two_sided_p'] == .25
    check('OOD_global_training_seed_bundle_not_18_independent_models', ood_bundle)

    def conditional():
        from revision_preparation_20261030.ood_metrics import ood_metrics
        run = {'id_ids': ['i0','i1','i2','i3'], 'id_scores': [1.,1.,2.,2.],
               'ood': {'a': {'ids': ['a0','a1','a2'], 'scores': [0.,0.,0.]},
                       'b': {'ids': ['b0','b1','b2','b3','b4'], 'scores': [0.]*5}}}
        perfect = ood_metrics(run['id_scores'],run['ood']['a']['scores'])
        assert perfect['auroc'] == 1 and perfect['fpr95'] == 0
        tie = ood_metrics([.5]*4,[.5]*3)
        assert tie['auroc'] == .5 and tie['fpr95'] == 1 and tie['ap_in'] == 4/7
        result = stats.conditional_ood_bootstrap(run,run,metric_fn=ood_metrics,n_bootstrap=37,
                                               return_indices=True,return_replicates=True)
        assert result['equal_set_macro']['auroc']['CI95_percentile'] == [0.,0.]
        assert result['equal_set_macro']['fpr95']['conditional_centered_bootstrap_two_sided_p'] == 1
        assert result['independent_training_replicates_created'] == 0
        assert result['actual_sample_counts']['OOD'] == {'a':3,'b':5}
        assert all(len(item['shared_ID_indices_all_OOD_sets']) == 4 for item in result['resampling_indices'])
        altered = dict(run,id_ids=list(reversed(run['id_ids'])))
        rejects(lambda: stats.conditional_ood_bootstrap(run,altered,metric_fn=ood_metrics,n_bootstrap=2))
        json.dumps(result,allow_nan=False)
    check('conditional_OOD_ties_FPR95_shared_ID_and_actual_prevalence', conditional)

    cal_ids = ['c%d' % index for index in range(6)]
    cal_y = np.array([0,0,0,1,1,1])
    contract = ts.build_calibration_contract(cal_ids,cal_y,source_split='val',train_ids=['tr'],
                                             test_ids=['te'],num_classes=2,namespace='synthetic_only')
    cal_p = np.array([[.99,.01]]*4+[[.01,.99]]*2)

    def fitted():
        initial = cal_p.copy()
        fit = ts.fit_output_temperature(cal_p,cal_y,contract,sample_ids=cal_ids,method_id='synthetic_A')
        assert fit['status'] == 'fit_complete'
        assert abs(fit['beta']-np.log(5)/np.log(99)) < 1e-6
        assert fit['nll_after'] < fit['nll_output_TS_at_T1']
        assert np.array_equal(initial,cal_p)
        output = ts.apply_output_temperature(cal_p,fit['temperature'])
        assert np.array_equal(output.argmax(1),cal_p.argmax(1))
        assert np.allclose(output.sum(1),1,atol=1e-15)
        second_contract = ts.build_calibration_contract(cal_ids,cal_y,source_split='val',train_ids=['tr_other_shot'],
                                                        test_ids=['te'],num_classes=2,namespace='synthetic_only')
        second = ts.fit_output_temperature(cal_p,cal_y,second_contract,sample_ids=cal_ids,method_id='synthetic_B')
        assert ts.assert_common_information_budget([fit,second])['temperatures_need_not_match']
        json.dumps(fit,allow_nan=False)
    check('calibration_NLL_analytic_optimum_ID_budget_input_immutable', fitted)

    def bounds_and_failure():
        uniform = ts.fit_output_temperature(np.full((6,2),.5),cal_y,contract,
                                             sample_ids=cal_ids,method_id='uniform')
        assert uniform['temperature'] == 1
        boundary = ts.fit_output_temperature(np.tile([.99,.01],(6,1)),cal_y,contract,
                                              sample_ids=cal_ids,method_id='boundary')
        assert boundary['boundary_hit'] and boundary['beta'] == .1 and boundary['temperature'] == 10
        failed = ts.fit_output_temperature(cal_p,cal_y,contract,sample_ids=cal_ids,
                                            method_id='nonconverged',maxiter=1)
        assert failed['status'] == 'fit_failed' and failed['temperature'] is None and not failed['accepted']
    check('TS_uniform_T1_tie_boundary_and_nonconvergence_receipts', bounds_and_failure)

    def guards():
        rejects(lambda: ts.build_calibration_contract(cal_ids,cal_y,source_split='test',train_ids=[],test_ids=[],
                                                      num_classes=2,namespace='bad'))
        rejects(lambda: ts.build_calibration_contract(cal_ids,cal_y,source_split='val',train_ids=[],test_ids=['c0'],
                                                      num_classes=2,namespace='bad'))
        rejects(lambda: ts.fit_output_temperature(cal_p,cal_y,contract,sample_ids=cal_ids,
                                                  method_id='bad',role='test'))
        rejects(lambda: ts.fit_output_temperature(cal_p,cal_y,contract,sample_ids=cal_ids[::-1],method_id='bad'))
        tampered = dict(contract,per_class_budget=4)
        rejects(lambda: ts.fit_output_temperature(cal_p,cal_y,tampered,sample_ids=cal_ids,method_id='bad'))
        empty = ts.build_calibration_contract([],[],source_split='val',train_ids=[],test_ids=[],
                                               num_classes=2,namespace='empty')
        assert empty['status'] == 'unavailable'
        rejects(lambda: ts.fit_output_temperature(np.empty((0,2)),[],empty,sample_ids=[],method_id='bad'))
    check('test_OOD_overlap_reordered_ID_tamper_and_zero_budget_guards', guards)

    files = [Path(__file__), Path(metrics.__file__), Path(stats.__file__), Path(ts.__file__)]
    result = {'status': 'passed' if all(item['passed'] for item in checks) else 'failed',
              'scope': 'synthetic_engineering_not_scientific', 'real_images_or_old_results_used': False,
              'models_weights_training_GPU_SSH_used': False,
              'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
              'checks': checks, 'checks_count': len(checks),
              'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
    (out/'analysis_engineering_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,
                                                                 allow_nan=False)+'\n',encoding='utf-8')
    (out/'analysis_engineering_report.txt').write_text(
        'synthetic_engineering_not_scientific\nStatus: '+result['status']+'\n'+
        '\n'.join(('%s: %s' % (item['name'], item['passed'])) for item in checks)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
