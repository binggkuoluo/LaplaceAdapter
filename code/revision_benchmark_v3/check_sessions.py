"""Small synthetic CPU-only checks for prediction-session integration.

No images, encoder/pretrained weights, scientific runs, GPU, network or SSH.
Synthetic state files below are test fixtures, not trained research artifacts.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import traceback

import numpy as np
import torch

from .adapters.ba import BAAdapter
from .adapters.clap import CLAPAdapter
from .adapters.la import LAAdapter
from .adapters.linear_methods import CrossModalAdapter
from .calibration import build_calibration_contract
from .curvature import tensor_sha256
from .predictors import make_noise, predict_prefixes
from .state import export_minimal, load_minimal
from . import sessions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    checks, artifacts = [], []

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
        except (ValueError, RuntimeError, TypeError, KeyError):
            return
        raise AssertionError('Expected rejection')

    def close(left, right):
        torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-12)

    rng = torch.Generator().manual_seed(31091)
    text = torch.randn((3,4), generator=rng, dtype=torch.float64)
    parts = {
        'a_calibration': {'features': torch.randn((6,4), generator=rng, dtype=torch.float64),
                          'ids': ['cal%d' % i for i in range(6)], 'labels': torch.tensor([0,1,2,0,1,2]), 'role': 'calibration'},
        'z_ood': {'features': torch.randn((3,4), generator=rng, dtype=torch.float64),
                  'ids': ['oodB%d' % i for i in range(3)], 'labels': None, 'role': 'ood'},
        'z_ID': {'features': torch.randn((5,4), generator=rng, dtype=torch.float64),
                 'ids': ['test%d' % i for i in range(5)], 'labels': torch.tensor([0,1,2,0,1]), 'role': 'test'},
        'a_ood': {'features': torch.randn((4,4), generator=rng, dtype=torch.float64),
                  'ids': ['oodA%d' % i for i in range(4)], 'labels': None, 'role': 'ood'}}
    la = LAAdapter(text, 2.7)
    # Explicit synthetic posterior fixture, not a curvature estimation run.
    la.ggn_cov = torch.full_like(text, .07)
    la.prototypes_map = la.prototypes.detach().clone()
    ba = BAAdapter(text, 2.7)
    with torch.no_grad():
        ba.text_features_unnorm_logstd.copy_(torch.tensor([-.6,-.8,-1.],dtype=text.dtype))
    clap = CLAPAdapter(text, 2.7, dtype=torch.float64)

    def predict(adapter, partitions=parts, seed=982, temperature=1.):
        return sessions.predict_session(adapter, partitions, generator=torch.Generator().manual_seed(seed),
            mc_samples=7, logical_batch=2, temperature=temperature, draw_chunk_size=3)

    cache = {}
    def flows():
        before = torch.get_rng_state().clone()
        for adapter in (la,ba,clap):
            result = predict(adapter)
            cache[adapter.method_id] = result
            assert result['metadata']['partition_order'] == ['z_ID','a_ood','z_ood','a_calibration']
            assert adapter.training
            for name, item in result['partitions'].items():
                assert item['ids'] == parts[name]['ids']
                assert item['probabilities'].shape == (len(item['ids']),3)
                assert item['probabilities'].device.type == 'cpu'
                close(item['probabilities'].sum(1), torch.ones(len(item['ids']),dtype=torch.float64))
        assert torch.equal(before,torch.get_rng_state())
        assert cache['CLAP']['rng_receipt']['RNG_unchanged']
        assert not cache['LA']['rng_receipt']['RNG_unchanged']
    check('BA_LA_CLAP_feature_flows_CPU_normalization_private_RNG_and_role_order',flows)

    def order():
        reverse = dict(reversed(list(parts.items())))
        no_cal = {name:item for name,item in parts.items() if item['role'] != 'calibration'}
        for adapter in (la,ba,clap):
            a,b = cache[adapter.method_id],predict(adapter,reverse)
            without = predict(adapter,no_cal)
            assert a['rng_receipt']['final_state_sha256'] == b['rng_receipt']['final_state_sha256']
            for name,item in a['partitions'].items():
                assert torch.equal(item['probabilities'],b['partitions'][name]['probabilities'])
                if name in without['partitions']:
                    assert torch.equal(item['probabilities'],without['partitions'][name]['probabilities'])
    check('partition_insertion_order_and_added_final_calibration_do_not_change_ID_OOD_draws',order)

    def la_shared():
        result = cache['LA']
        replay = torch.Generator()
        replay.set_state(result['rng_receipt']['initial_state'])
        noise,_ = make_noise(la,7,generator=replay)
        center = la.prototypes.detach()
        delta = center[None]+noise*la.ggn_cov.sqrt()[None]-center[None]
        assert tensor_sha256(delta) == result['rng_receipt']['actual_delta_sha256']
        for name,item in result['partitions'].items():
            expected = predict_prefixes(la,parts[name]['features'],delta,[7],draw_chunk_size=3)['prefixes'][7]
            close(item['probabilities'],expected['probabilities'])
            close(item['predictive_statistics']['mutual_information'],expected['mutual_information'])
            assert {row['maximum_actual_delta_sha256'] for row in item['predictor_batch_receipts']} == {tensor_sha256(delta)}
        direct = la.predict_proba(parts['z_ID']['features'],mc_samples=7,noise=noise)
        close(result['partitions']['z_ID']['probabilities'],direct.double())
        bad = copy.deepcopy(la)
        with torch.no_grad():
            bad.prototypes[0,0] += .001
        rejects(lambda: predict(bad))
    check('LA_all_ID_OOD_calibration_share_actual_delta_and_match_native_T1_path',la_shared)

    def ba_controls():
        result = cache['BA']
        assert len(result['rng_receipt']['batch_draws']) == 10
        assert len({row['maximum_noise_sha256'] for row in result['rng_receipt']['batch_draws']}) == 10
        for row in result['rng_receipt']['batch_draws']:
            replay = torch.Generator()
            replay.set_state(row['MC_initial_state'])
            noise,_ = make_noise(ba,7,generator=replay)
            name,start,count = row['partition'],row['logical_batch_start'],row['logical_batch_count']
            logits = ba._sample_logits(parts[name]['features'][start:start+count],7,noise=noise)
            item = result['partitions'][name]
            close(item['probabilities'][start:start+count],logits.double().mean(0).softmax(-1))
            control = item['controls']['probability_mean']
            close(control['probabilities'][start:start+count],logits.softmax(-1).double().mean(0))
            assert 'negative_mutual_information' not in item['scores']
            assert 'mutual_information' not in item['predictive_statistics']
            stats = control['predictive_statistics']
            close(control['scores']['negative_mutual_information'],
                  -(stats['predictive_entropy']-stats['expected_entropy']).clamp_min(0))
        item = result['partitions']['z_ID']
        assert (item['probabilities']-item['controls']['probability_mean']['probabilities']).abs().max() > 1e-5
    check('BA_released_batch_draws_logitmean_probmean_same_noise_MI_bound_only_to_probmean',ba_controls)

    def temperatures():
        for adapter in (la,ba,clap):
            result = predict(adapter,temperature=.7)
            for item in result['partitions'].values():
                assert item['probabilities'].isfinite().all()
                close(item['probabilities'].sum(1),torch.ones(len(item['ids']),dtype=torch.float64))
        item = cache['CLAP']['partitions']['z_ID']
        raw = sessions.deterministic_logits(clap,parts['z_ID']['features'])
        close(item['probabilities'],raw.softmax(-1))
        close(sessions.zero_shot_logits(parts['z_ID']['features'],text,2.7),raw)
        scaled = predict(clap,temperature=.7)['partitions']['z_ID']
        close(scaled['probabilities'],(raw/.7).softmax(-1))
        close(scaled['scores']['negative_energy_of_mean_logits'],torch.logsumexp(raw/.7,-1))
        assert not torch.allclose(torch.logsumexp(raw/.7,-1),scaled['probabilities'].log().logsumexp(-1))
    check('native_logits_T1_shared_temperature_and_energy_never_fabricated_from_log_probability',temperatures)

    def ood():
        for method,result in cache.items():
            evaluated = sessions.evaluate_ood_session(result,id_partition='z_ID')
            assert set(evaluated['per_OOD_set']) == {'a_ood','z_ood'}
            assert evaluated['per_OOD_set']['a_ood']['msp']['N_ID'] == 5
            assert evaluated['per_OOD_set']['a_ood']['msp']['N_OOD'] == 4
            assert evaluated['per_OOD_set']['z_ood']['msp']['N_OOD'] == 3
        control = sessions.evaluate_ood_session(cache['BA'],id_partition='z_ID',aggregation='probability_mean')
        assert 'negative_mutual_information' in control['per_OOD_set']['a_ood']
        rejects(lambda: sessions.evaluate_ood_session(cache['BA'],id_partition='z_ID',score_names=['negative_mutual_information']))
        rejects(lambda: sessions.evaluate_ood_session(cache['LA'],id_partition='a_calibration'))
        rejects(lambda: sessions.evaluate_ood_session(cache['LA'],id_partition='z_ID',ood_partitions=['a_calibration']))
    check('per_set_OOD_pair_evaluator_actual_prevalence_score_direction_and_role_guards',ood)

    def replay_states():
        for adapter in (la,ba,clap):
            path = out/('synthetic_'+adapter.method_id+'_minimal.pt')
            export_minimal(adapter,path,provenance={'scope':'synthetic_engineering_not_scientific'})
            restored = load_minimal(path)
            # CLAP's minimal constructor is float32 by default; cast synthetic fixture back.
            restored = restored.to(dtype=torch.float64)
            expected = cache[adapter.method_id]
            g = torch.Generator()
            g.set_state(expected['rng_receipt']['initial_state'])
            actual = sessions.predict_session(restored,parts,generator=g,mc_samples=7,logical_batch=2,draw_chunk_size=3)
            for name,item in expected['partitions'].items():
                # Minimal CLAP construction rounds prototypes through float32.
                tolerance = 2e-7 if adapter.method_id == 'CLAP' else 1e-12
                torch.testing.assert_close(actual['partitions'][name]['probabilities'],item['probabilities'],
                                           rtol=tolerance,atol=tolerance)
            assert expected['rng_receipt']['final_state_sha256'] == actual['rng_receipt']['final_state_sha256']
            artifacts.append(path.name)
        path = out/'synthetic_saved_session.pt'
        torch.save(cache['BA'],path)
        restored = torch.load(path,map_location='cpu',weights_only=True)
        assert restored['metadata']['method_id'] == 'BA'
        assert torch.equal(restored['partitions']['z_ID']['probabilities'],cache['BA']['partitions']['z_ID']['probabilities'])
        assert torch.equal(restored['rng_receipt']['initial_state'],cache['BA']['rng_receipt']['initial_state'])
        artifacts.append(path.name)
    check('minimal_adapter_state_and_full_session_saved_CPU_rng_replay',replay_states)

    contract = build_calibration_contract(parts['a_calibration']['ids'],parts['a_calibration']['labels'].numpy(),
        source_split='val',train_ids=['synthetic_train0'],test_ids=parts['z_ID']['ids'],num_classes=3,
        namespace='synthetic_session_only',ood_ids=parts['a_ood']['ids']+parts['z_ood']['ids'])

    def ts():
        for method,result in cache.items():
            receipt = sessions.fit_session_temperature(result,'a_calibration',contract)
            assert receipt['status'] == 'fit_complete'
            output = sessions.apply_session_temperature(result,receipt)
            for name,item in output['partitions'].items():
                assert item['ids'] == result['partitions'][name]['ids']
                assert set(item['scores']) == {'msp','negative_predictive_entropy'}
                assert 'mutual_information' not in item['predictive_statistics']
                assert torch.equal(item['probabilities'].argmax(-1),result['partitions'][name]['probabilities'].argmax(-1))
            evaluated = sessions.evaluate_ood_session(output,id_partition='z_ID')
            assert evaluated['OOD_sets_not_pooled']
        rejects(lambda: sessions.fit_session_temperature(cache['LA'],'z_ID',contract))
        rejects(lambda: sessions.fit_session_temperature(cache['LA'],'a_ood',contract))
        rejects(lambda: sessions.fit_session_temperature(predict(la,temperature=.7),'a_calibration',contract))
        receipt = sessions.fit_session_temperature(cache['BA'],'a_calibration',contract)
        rejects(lambda: sessions.apply_session_temperature(cache['CLAP'],receipt))
        changed = copy.deepcopy(cache['BA'])
        changed['metadata']['adapter_state_sha256'] = 'another_fitted_state'
        rejects(lambda: sessions.apply_session_temperature(changed,receipt))
        different_L = sessions.predict_session(ba,parts,generator=torch.Generator().manual_seed(982),
            mc_samples=8,logical_batch=2,draw_chunk_size=3)
        rejects(lambda: sessions.apply_session_temperature(different_L,receipt))
        control_receipt = sessions.fit_session_temperature(cache['BA'],'a_calibration',contract,aggregation='probability_mean')
        control_output = sessions.apply_session_temperature(cache['BA'],control_receipt)
        assert control_output['metadata']['aggregation'] == 'probability_mean_output_TS'
    check('independent_val_TS_same_T1_aggregate_test_OOD_fit_forbidden_no_transformed_draw_MI',ts)

    def ensemble():
        members = [copy.deepcopy(cache['CLAP']) for _ in range(3)]
        for index,member in enumerate(members):
            for item in member['partitions'].values():
                perm = torch.arange(len(item['ids'])-1,-1,-1) if index else torch.arange(len(item['ids']))
                item['ids'] = [item['ids'][i] for i in perm.tolist()]
                item['probabilities'] = item['probabilities'][perm]
                if item['labels'] is not None:
                    item['labels'] = item['labels'][perm]
        result = sessions.ensemble_sessions(members,member_ids=['m0','m1','m2'],outer_repeat_id='synthetic_outer0',
            member_costs=[{'synthetic_cost_units':1}]*3)
        assert result['metadata']['member_count'] == 3
        assert result['metadata']['independent_outer_repetitions_in_this_object'] == 1
        for name,item in result['partitions'].items():
            close(item['probabilities'],cache['CLAP']['partitions'][name]['probabilities'])
            assert set(item['scores']) == {'msp','negative_predictive_entropy'}
        receipt = sessions.fit_session_temperature(result,'a_calibration',contract)
        assert receipt['status'] == 'fit_complete'
        assert sessions.apply_session_temperature(result,receipt)['metadata']['output_temperature_scaling']
        rejects(lambda: sessions.ensemble_sessions(members[:2],member_ids=['a','b']))
        bad = copy.deepcopy(members)
        bad[1]['partitions']['z_ID']['labels'][0] = (bad[1]['partitions']['z_ID']['labels'][0]+1)%3
        rejects(lambda: sessions.ensemble_sessions(bad,member_ids=['m0','m1','m2']))
    check('three_member_ID_alignment_probability_mean_cost_outer_repeat_and_ensemble_TS',ensemble)

    def validation():
        bad = copy.deepcopy(parts)
        bad['a_ood']['ids'][0] = bad['z_ID']['ids'][0]
        rejects(lambda: predict(la,bad))
        rejects(lambda: sessions.predict_session(clap,parts,generator=None,mc_samples=7))
        bad = copy.deepcopy(parts)
        bad['a_calibration']['role'] = 'train'
        rejects(lambda: predict(la,bad))
        rejects(lambda: predict(la,temperature=0))
    check('overlap_train_partition_implicit_RNG_and_nonpositive_temperature_rejected',validation)

    def crossmodal_extra_state():
        adapter = CrossModalAdapter(text,2.7,dtype=torch.float64,text_pool_mode='individual_templates',text_seed=301)
        offset = torch.full_like(text,.03)
        adapter.configure_text_pool(torch.stack((text+offset,text-offset),dim=1))
        before = sessions._state_identity(adapter)
        first = predict(adapter)
        # Exercise real multi-template selection and the checkpointed private RNG.
        adapter.training_loss(parts['z_ID']['features'][:2],parts['z_ID']['labels'][:2],epoch=0,total_epochs=1)
        after = sessions._state_identity(adapter)
        assert before != after
        assert adapter.last_training_usage['templates_per_class'] == 2
        assert adapter.get_extra_state()['text_presentations'] == 2
        # torch.Generator itself is not deepcopy/pickle-able on this runtime;
        # reconstruction follows the real constructor + state_dict contract.
        restored = CrossModalAdapter(text,2.7,dtype=torch.float64,text_pool_mode='individual_templates',text_seed=999)
        restored.configure_text_pool(torch.stack((text+offset,text-offset),dim=1))
        restored.load_state_dict(adapter.state_dict())
        assert sessions._state_identity(restored) == after
        second = predict(restored)
        close(first['partitions']['z_ID']['probabilities'],second['partitions']['z_ID']['probabilities'])
        state = {'extra': [None,True,1,1.,'1',(torch.tensor([1,2]),)], 'rng':adapter.text_generator.get_state()}
        assert sessions._typed_state(state) == sessions._typed_state(dict(reversed(list(state.items()))))
        assert sessions._typed_state(1) != sessions._typed_state(1.) != sessions._typed_state('1')
        assert sessions._typed_state([1]) != sessions._typed_state((1,))
        saved = out/'synthetic_crossmodal_multitemplate_state.pt'
        torch.save(adapter.state_dict(),saved)
        loaded = torch.load(saved,weights_only=True,map_location='cpu')
        restored.load_state_dict(loaded)
        assert sessions._state_identity(restored) == after
        artifacts.append(saved.name)
    check('CrossModal_multitemplate_extra_state_private_RNG_recursive_typed_hash_and_replay',crossmodal_extra_state)

    source = [Path(__file__),Path(sessions.__file__)]
    result = {'status':'passed' if all(item['passed'] for item in checks) else 'failed',
        'scope':'synthetic_engineering_not_scientific', 'real_images_or_old_results_used':False,
        'encoder_pretrained_weights_training_GPU_SSH_used':False,
        'synthetic_posterior_assigned_not_estimated':True,
        'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'checks_count':len(checks),'checks':checks,'synthetic_fixture_artifacts':artifacts,
        'source_sha256':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in source}}
    (out/'sessions_engineering_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
