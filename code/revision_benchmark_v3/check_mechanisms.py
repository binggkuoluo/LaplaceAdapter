"""Synthetic CPU-only engineering checks; never scientific model results.

Run: python -B -m revision_benchmark_v3.check_mechanisms --output NEW_DIR
No datasets, pretrained weights, historical result files, GPU, SSH or network.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import torch
from torch.autograd.functional import jacobian

from revision_benchmark_v3.adapters.la import LAAdapter
from revision_benchmark_v3.curvature import (build_curvature, posterior_from_curvature,
    normalized_logits_and_jacobian_blocks, CurvatureResult, PrecisionPosterior, tensor_sha256,
    symmetrize_with_audit)
from revision_benchmark_v3.predictors import (four_predictors, predict_prefixes,
    linearization_diagnostics, radius_diagnostics, make_noise, predict_from_posterior, predict_ba_prefixes)
from revision_benchmark_v3.resource_guard import (PosteriorResourceGuard, ResourceFailure,
                                                 full_storage_estimate)


def check_runner(output):
    """Tiny random CPU heads only; includes real restore/gate/artifact wiring."""
    from .ablation_runner import run_operation
    from .check_integration import _fixture
    from .data import canonical_hash
    from .run_formal import fit,construct_posterior
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    bank=_fixture()
    bank['manifest']['dataset']='caltech101'
    bank['manifest']['identity_hash']=canonical_hash({k:v for k,v in bank['manifest'].items() if k!='identity_hash'})
    bank_path=output/'synthetic_random_bank_no_encoder.pt'
    torch.save(bank,bank_path)
    provenance=output/'T1_provenance.json'
    provenance.write_text(json.dumps({'temperature':1.,'dataset':'caltech101','condition':'T1',
        'source':'prespecified_synthetic_engineering_control','test_optimized':False}),encoding='utf-8')
    la_dir,ba_dir=output/'LA_initialized_tiny_fit',output/'BA_tiny_fit'
    # 6 random images x100 tiny linear-head updates = 600 presentations, no encoder.
    lafit=fit(bank_path,la_dir,'LA',device='cpu',epochs=100,diagnostic=True)
    bafit=fit(bank_path,ba_dir,'BA',device='cpu',epochs=2,diagnostic=True)
    base=dict(run_dir=la_dir,bank_path=bank_path,provenance_file=provenance,mc_seed=181,
              temperature=1.,device='cpu',mc_samples=7,prediction_batch_size=2,draw_chunk_size=3,
              diagnostic_limit=4,radius_probe=True)
    results={}
    def case(name,operation,**kwargs):
        options=dict(base);options.update(kwargs)
        r=run_operation(output_dir=output/name,operation=operation,**options)
        assert r['status']=='complete' and r['diagnostic_only'] and not r['scientific_results']
        assert r['full_test'] and r['test_rows']==len(bank['test_labels'])
        payload=torch.load(output/name/'probabilities.pt',weights_only=True)
        assert payload['sample_ids']==[r['id'] for r in bank['manifest']['test']]
        assert torch.equal(payload['labels'],bank['test_labels'])
        assert all('mmce' in m and 'risk_at_fixed_coverage' in m for m in r['metrics'].values())
        assert not r['training_executed'] and not r['temperature_search_executed']
        results[name]=dict(operation=operation,status='passed',outputs=list(payload['probabilities']))
        return r,payload
    first,pfirst=case('four','four_predictors')
    assert first['W02']['rows']==4
    construct_posterior(la_dir,device='cpu',posterior_batch_size=2)
    reused,_=case('W02_existing_legacy','W02')
    assert 'posterior_reused_from' in reused
    case('GGN_diag','curvature',curvature_condition='diag')
    case('GGN_classblock','curvature',curvature_condition='classblock',factor_dtype='float64')
    case('GGN_full','curvature',curvature_condition='full',factor_dtype='float64')
    full64,_=case('GGN_full_float64','curvature',curvature_condition='full',factor_dtype='float64')
    assert full64['curvature']['metadata']['jacobian_and_base_probability_compute_dtype']=='torch.float64'
    assert full64['resource_guard']['finished'] and full64['resource_guard']['deadline_is_cooperative_not_hard_process_timeout']
    preserved_hash=hashlib.sha256((output/'GGN_full_float64/probabilities.pt').read_bytes()).hexdigest()
    for name,override,reason in (
            ('full_host_budget_NA',{'diagnostic_host_available_bytes':1},'full_estimated_additional_host_storage_exceeds_available'),
            ('full_cooperative_deadline_NA',{'posterior_timeout_s':1e-12},'cooperative_posterior_deadline_exceeded')):
        options=dict(base);options.update(override)
        r=run_operation(output_dir=output/name,operation='curvature',curvature_condition='full',factor_dtype='float64',**options)
        assert r['status']=='resource_failure' and r['result_status']=='NA' and not r['scientific_results']
        assert r['resource_failure_details']['reason']==reason and not r['automatic_numerical_or_chunk_retry']
        assert (output/name/'resource_failure.json').is_file() and not (output/name/'probabilities.pt').exists()
        assert hashlib.sha256((output/'GGN_full_float64/probabilities.pt').read_bytes()).hexdigest()==preserved_hash
        results[name]=dict(operation='curvature',status='passed',checked_outcome='resource_failure_NA',reason=reason)
    decor,_=case('matched_marginals','curvature',curvature_condition='classblock_marginal_diag',
                curvature_file=output/'GGN_classblock/curvature.pt',factor_dtype='float64')
    assert decor['posterior']['metadata']['decorrelated_covariance_control']
    assert 'curvature_reused_from' in decor
    w05,_=case('W05_reuse_G','W05',curvature_condition='diag',prior_precision=100.,
               curvature_file=output/'GGN_diag/curvature.pt')
    assert w05['posterior']['metadata']['prior_precision']==100.
    _,prefix=case('MC_prefix_LA','MC_prefix',prefixes=[1,3,7],posterior_file=output/'four/posterior_factor.pt')
    torch.testing.assert_close(prefix['probabilities']['LA_linearized_L7'],pfirst['probabilities']['D_linearized_posterior'],atol=2e-6,rtol=0)
    case('MC_prefix_BA','MC_prefix',run_dir=ba_dir,prefixes=[1,3,7])
    w07,_=case('W07_curvature_A1_mean','curvature_weight',curvature_views=1,weighting='per_original_mean')
    assert w07['curvature']['metadata']['observations']==len(bank['support_labels'])
    duration,_=case('duration_checkpoint100','duration',checkpoint_name='fit_epoch_0100.pt')
    assert duration['checkpoint_epoch']==100 and duration['checkpoint_name']=='fit_epoch_0100.pt'
    try:
        run_operation(output_dir=output/'must_not_exist_duration_final',operation='duration',**base)
    except ValueError:
        assert not (output/'must_not_exist_duration_final').exists()
    else:
        raise AssertionError('Duration silently fell back to final checkpoint')
    real_like=output/'HOLD_gate_config_only';real_like.mkdir()
    cfg=json.loads((la_dir/'config.json').read_text(encoding='utf-8'))
    cfg['diagnostic_only']=False;cfg['bank_metadata']['synthetic_fixture']=False
    (real_like/'config.json').write_text(json.dumps(cfg),encoding='utf-8')
    try:
        held=dict(base,run_dir=real_like)
        run_operation(output_dir=output/'must_not_exist_REAL',operation='four_predictors',**held)
    except PermissionError:
        assert not (output/'must_not_exist_REAL').exists()
    else:
        raise AssertionError('Production gate was not checked before model restore')
    # Verify CIFAR mechanism sessions also request the separate OOD permission,
    # without touching the real gate file or ever restoring this config-only run.
    from . import ablation_runner as module
    cifar=output/'CIFAR_gate_config_only';cifar.mkdir()
    cfg['profile']['dataset']='cifar10'
    (cifar/'config.json').write_text(json.dumps(cfg),encoding='utf-8')
    cifar_prov=output/'CIFAR_T1.json'
    cifar_prov.write_text(json.dumps({'dataset':'cifar10','temperature':1.}),encoding='utf-8')
    original_permission=module.require_execution
    gates=[]
    def permission_spy(operation,**kwargs):
        gates.append(operation)
        if operation=='OOD':
            raise PermissionError('synthetic spy stops before model restore')
        return {'scope':'synthetic_permission_spy_no_model_execution'}
    module.require_execution=permission_spy
    try:
        options=dict(base,run_dir=cifar,provenance_file=cifar_prov)
        try:
            module.run_operation(output_dir=output/'must_not_exist_CIFAR',operation='four_predictors',**options)
        except PermissionError:
            assert gates==['predict','OOD'] and not (output/'must_not_exist_CIFAR').exists()
        else:
            raise AssertionError('CIFAR mechanism did not request its separate OOD gate')
    finally:
        module.require_execution=original_permission
    report=dict(status='passed',scope='synthetic_engineering_not_scientific',device='cpu',
                operations=results,case_count=len(results),LA_synthetic_head_updates=100,
                BA_synthetic_head_updates=2,encoder_or_real_weights_loaded=False,
                new_scientific_model_results=False,production_HOLD_rejected_before_restore=True,
                CIFAR_separate_OOD_permission_checked_before_restore=True,
                resource_failure_NA_and_other_conditions_preserved=True,
                duration_snapshot_hash_binding_checked=True,full_ID_metrics_and_weights_only_artifacts_checked=True)
    (output/'runner_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def run(output,include_runner=True):
    torch.set_num_threads(2)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    generator = torch.Generator(device="cpu").manual_seed(32189)
    checks = []
    def close(name, actual, expected, atol=1e-11, rtol=1e-11):
        error = float((actual-expected).abs().max())
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        checks.append({"name": name, "passed": True, "max_abs_error": error, "atol": atol, "rtol": rtol})
    def passed(name, flag):
        assert flag, name
        checks.append({"name": name, "passed": True})
    def fails(name, function, error=ValueError):
        try:
            function()
        except error:
            passed(name, True)
        else:
            raise AssertionError("Expected error: "+name)
    started = time.perf_counter()
    c, d, n = 3, 4, 6
    text = torch.randn(c, d, generator=generator, dtype=torch.float64)*1.4
    x = torch.randn(n, d, generator=generator, dtype=torch.float64)
    y = torch.arange(n) % c
    adapter = LAAdapter(text, 2.3)
    adapter.initialize_support(x, y)
    logits, blocks = normalized_logits_and_jacobian_blocks(x, text, adapter.logit_scale)
    refs, jrefs = [], []
    for xi in x:
        logit = adapter._logits_with_proto(xi[None], text)[0]
        j = jacobian(lambda w: adapter._logits_with_proto(xi[None], w)[0], text).reshape(c, c*d)
        dense = torch.zeros_like(j)
        for k in range(c):
            dense[k, k*d:(k+1)*d] = blocks[len(refs), k]
        close("analytic_J_vs_autograd_row_%d" % len(refs), dense, j)
        refs.append(logit)
        jrefs.append(j)
    close("analytic_logits_vs_active_forward", logits, torch.stack(refs))
    close("per_class_radial_gradient_null", (blocks*text[None]).sum(-1), torch.zeros(n,c,dtype=text.dtype))
    weights = torch.tensor([1., .5, 0., 2., .8, 1.2], dtype=text.dtype)
    full_base = None
    for topk in (None, 2):
        ref = torch.zeros(c*d, c*d, dtype=text.dtype)
        for i, j in enumerate(jrefs):
            p = refs[i].softmax(-1)
            mask = torch.ones_like(p)
            if topk is not None:
                mask.zero_().scatter_(0, p.topk(topk).indices, 1)
            s = (torch.diag(p)-p[:,None]*p[None,:])*mask[:,None]*mask[None,:]
            ref += weights[i]*(j.t()@s@j)
        by = {structure: build_curvature(adapter, x, structure=structure, topk=topk,
                  row_weights=weights, chunk_size=2) for structure in ("diag","classblock","full")}
        close("GGN_full_autograd_topk_%s" % topk, by["full"].values, ref)
        close("GGN_diag_direct_topk_%s" % topk, by["diag"].values.flatten(), ref.diag())
        for k in range(c):
            close("GGN_classblock_direct_topk_%s_class_%d" % (topk,k), by["classblock"].values[k], ref[k*d:(k+1)*d,k*d:(k+1)*d])
        passed("GGN_full_PSD_topk_%s" % topk, float(torch.linalg.eigvalsh(ref).min()) >= -1e-11)
        radial = torch.zeros(c*d,c,dtype=text.dtype)
        for k in range(c):
            radial[k*d:(k+1)*d,k] = text[k]
        close("GGN_radial_null_topk_%s" % topk, ref@radial, torch.zeros_like(radial))
        passed("diag_builder_did_not_materialize_full_%s" % topk, not by["diag"].metadata["full_G_materialized"])
        if topk is None:
            full_base = by
    # Covariance correctness is checked by exact basis transforms, not a flaky MC test.
    epsilon_basis = torch.eye(c*d,dtype=text.dtype).reshape(c*d,c,d)
    posterior_by = {}
    for structure in ("diag","classblock","full"):
        curv = full_base[structure]
        post = posterior_from_curvature(curv, prior_precision=.4, jitter=1e-5)
        posterior_by[structure] = post
        if structure == "diag":
            g_dense = torch.diag(curv.values.flatten())
        elif structure == "classblock":
            g_dense = torch.block_diag(*list(curv.values))
        else:
            g_dense = curv.values
        # Tiny test-only reference inverse (P=12); implementation uses solves only.
        covariance_ref = torch.linalg.inv(g_dense+(.4+1e-5)*torch.eye(c*d,dtype=text.dtype))
        draw_basis = post.sample_delta(epsilon_basis).reshape(c*d,c*d)
        close("precision_sample_basis_covariance_%s" % structure, draw_basis.t()@draw_basis, covariance_ref)
        close("covariance_action_%s" % structure, post.covariance_action(torch.eye(c*d,dtype=text.dtype)), covariance_ref)
        close("exact_marginals_without_dense_inverse_%s" % structure, post.marginal_variances(column_chunk=2).flatten(), covariance_ref.diag())
        decor = posterior_from_curvature(curv, prior_precision=.4, jitter=1e-5, decorrelate=True, marginal_column_chunk=3)
        close("matched_marginal_decorrelation_%s" % structure, decor.factor.square().flatten(), covariance_ref.diag())
        decor_basis = decor.sample_delta(epsilon_basis).reshape(c*d,c*d)
        close("decorrelation_drops_only_covariance_offdiag_%s" % structure, decor_basis.t()@decor_basis, torch.diag(covariance_ref.diag()))
        payload_path = output/("posterior_%s.pt" % structure)
        torch.save(post.to_payload(),payload_path)
        restored = PrecisionPosterior.from_payload(torch.load(payload_path,weights_only=True))
        close("posterior_weights_only_roundtrip_%s" % structure,restored.sample_delta(epsilon_basis),post.sample_delta(epsilon_basis),atol=0,rtol=0)
    ordinary_diag = posterior_by["diag"].marginal_variances()
    full_marginal = posterior_by["full"].marginal_variances()
    passed("inverse_diag_precision_differs_from_diag_inverse_precision", float((ordinary_diag-full_marginal).abs().max()) > 1e-3)
    full_post = posterior_by["full"]
    covariance = full_post.covariance_action(torch.eye(c*d,dtype=text.dtype))
    covariance_chol = torch.linalg.cholesky(covariance)
    other_draw_basis = epsilon_basis.reshape(c*d,c*d)@covariance_chol.t()
    precision_draw_basis = full_post.sample_delta(epsilon_basis).reshape(c*d,c*d)
    close("different_valid_factors_same_Gaussian",other_draw_basis.t()@other_draw_basis,precision_draw_basis.t()@precision_draw_basis)
    passed("same_epsilon_different_factor_need_not_same_actual_draw",not torch.allclose(other_draw_basis,precision_draw_basis))
    # W05 prior affects posterior only, never center/alpha.
    stronger = posterior_from_curvature(full_base["full"],prior_precision=10000.)
    passed("prior_precision_sensitivity_center_unchanged",torch.equal(stronger.center,adapter.prototypes))
    passed("stronger_prior_reduces_trace_covariance",float(stronger.marginal_variances().sum()) < float(full_marginal.sum()))
    # W04: isolate initialization and explicit training regularizer.
    global_before = torch.get_rng_state().clone()
    random = LAAdapter(text,2.3,initialization="random_normmatched",initialization_seed=77)
    passed("random_initialization_does_not_consume_global_RNG",torch.equal(global_before,torch.get_rng_state()))
    close("random_initialization_matches_each_class_text_norm",random.prototypes.norm(dim=-1),text.norm(dim=-1))
    close("random_initialization_keeps_text_L2_anchor",random.base_text_features,text,atol=0,rtol=0)
    random.initialize_support(x,y)
    close("alpha_still_ZS_same_bank_under_random_init",random.alpha_constraint,adapter.alpha_constraint,atol=0,rtol=0)
    off = LAAdapter(text,2.3,training_l2_weight=0.,initialization="random_normmatched",initialization_seed=77)
    off.initialize_support(x,y)
    loss = off.training_loss(x,y,epoch=0,total_epochs=300)
    close("L2_off_loss_is_CE",loss["loss"],loss["ce"],atol=0,rtol=0)
    close("L2_off_regularizer_zero",loss["regularizer"],text.new_zeros(()),atol=0,rtol=0)
    manual_ce = torch.nn.functional.cross_entropy(off.forward(x),y)
    close("L2_off_gradient_CE_only",torch.autograd.grad(loss["loss"],off.prototypes)[0],torch.autograd.grad(manual_ce,off.prototypes)[0])
    # Actual-delta mechanisms and online moments.
    noise_rng = torch.Generator(device="cpu").manual_seed(931)
    global_before = torch.get_rng_state().clone()
    noise, noise_meta = make_noise(adapter,11,generator=noise_rng)
    passed("make_noise_private_stream_only",torch.equal(global_before,torch.get_rng_state()))
    delta = full_post.sample_delta(noise)*.15
    four = four_predictors(adapter,x,delta,temperature=.9,draw_chunk_size=4)
    close("A_B_center_same_probabilities",four["A_nonlinear_center"]["probabilities"],four["B_linearized_center"]["probabilities"],atol=0,rtol=0)
    nonlinear, linear = [], []
    for draw in delta:
        nonlinear.append(adapter._logits_with_proto(x,adapter.prototypes+draw))
        linear.append(torch.stack([refs[i]+jrefs[i]@draw.flatten() for i in range(n)]))
    nonlinear, linear = torch.stack(nonlinear),torch.stack(linear)
    for name, logits_ref in [("C_nonlinear_posterior",nonlinear),("D_linearized_posterior",linear)]:
        p_ref = (logits_ref/.9).softmax(-1)
        stats = four[name]
        close(name+"_proba_manual_actual_draws",stats["probabilities"],p_ref.mean(0))
        close(name+"_second_moment",stats["probability_second_moment"],p_ref.square().mean(0))
        eh = -(p_ref*p_ref.clamp_min(torch.finfo(p_ref.dtype).tiny).log()).sum(-1).mean(0)
        close(name+"_online_expected_entropy",stats["expected_entropy"],eh)
        close(name+"_online_energy",stats["mean_sample_energy"],-torch.logsumexp(logits_ref/.9,-1).mean(0))
        passed(name+"_MI_numerically_nonnegative",float(stats["mutual_information_raw"].min()) >= -1e-12)
    prefixes = predict_prefixes(adapter,x,delta,[1,3,7,11],temperature=.9,draw_chunk_size=4)
    for k in (1,3,7,11):
        close("true_actual_delta_prefix_%d" % k,prefixes["prefixes"][k]["probabilities"],(linear[:k]/.9).softmax(-1).mean(0))
    independent_small = predict_prefixes(adapter,x,delta[:7],[7],temperature=.9,draw_chunk_size=2)
    close("prefix_matches_separate_same_actual_prefix",prefixes["prefixes"][7]["probabilities"],independent_small["prefixes"][7]["probabilities"])
    convenience = predict_from_posterior(adapter,x,full_post,noise,[3],draw_chunk_size=2)
    passed("identity_checked_prediction_helper",convenience["prefixes"][3]["MC_samples"]==3)
    adapter.prototypes.data[0,0] += .01
    fails("wrong_posterior_center_rejected",lambda:predict_from_posterior(adapter,x,full_post,noise,[3]))
    adapter.prototypes.data.copy_(text)
    diag = linearization_diagnostics(adapter,x,delta,temperature=.9,return_per_observation=True,draw_chunk_size=3)
    expected_rmse = (linear-nonlinear).square().mean(-1).sqrt()
    close("W02_actual_draw_logit_errors",diag["per_draw_per_image"]["raw_logit_rmse"],expected_rmse)
    pn,pl=(nonlinear/.9).softmax(-1),(linear/.9).softmax(-1)
    midpoint=(pn+pl)*.5
    entropy=lambda prob:-(prob*prob.clamp_min(torch.finfo(prob.dtype).tiny).log()).sum(-1)
    expected_js=entropy(midpoint)-.5*(entropy(pn)+entropy(pl))
    close('W02_JS_matches_independent_entropy_identity',diag['per_draw_per_image']['JS_nonlinear_linearized'],expected_js)
    close('W02_L1_is_twice_TV',diag['per_draw_per_image']['probability_L1'],2*diag['per_draw_per_image']['probability_TV'],atol=0,rtol=0)
    passed('W02_JS_finite_symmetric_divergence_range',
        float(diag['per_draw_per_image']['JS_nonlinear_linearized'].min())>=-1e-12 and
        float(diag['per_draw_per_image']['JS_nonlinear_linearized'].max())<=torch.log(torch.tensor(2.)).item()+1e-7)
    radius = radius_diagnostics(adapter,x,delta,radii=(0.,1.,2.),mc_limit=5)
    passed("radius_zero_recovers_center_float64_roundoff",radius["radius_results"]["0.0"]["summary"]["probability_TV"]["quantiles"]["1.0"] < 1e-12)
    # Explicit defaults equivalence: import V2 source, not old artifacts or models.
    from revision_benchmark.adapters.la import LAAdapter as V2
    text32,x32 = text.float(),x.float()
    v2,v3 = V2(text32,2.3),LAAdapter(text32,2.3)
    v2.initialize_support(x32,y);v3.initialize_support(x32,y)
    for key in ("loss","ce","regularizer"):
        close("V3_default_equals_V2_"+key,v3.training_loss(x32,y,epoch=0,total_epochs=300)[key],v2.training_loss(x32,y,epoch=0,total_epochs=300)[key],atol=0,rtol=0)
    v2.build_posterior(x32,y,batch_size=2);v3.build_posterior(x32,y,batch_size=2)
    for key in ("ggn_diag","ggn_diag_clipped","ggn_cov","gradient_diag_sum","prototypes_map"):
        close("V3_default_equals_V2_"+key,getattr(v3,key),getattr(v2,key),atol=0,rtol=0)
    fixed_noise = torch.randn(7,c,d,generator=generator,dtype=torch.float32)
    close("V3_default_equals_V2_prediction",v3.predict_proba(x32,mc_samples=7,noise=fixed_noise),v2.predict_proba(x32,mc_samples=7,noise=fixed_noise),atol=0,rtol=0)
    analytic_old = build_curvature(v3,x32,structure="diag",topk=3,clip_quantile=.95,chunk_size=2)
    close("V3_analytic_diag_cap_vs_V2_autograd",analytic_old.values,v2.ggn_diag_clipped,atol=2e-6,rtol=2e-5)
    actual64=build_curvature(v3,x32,structure='diag',accumulation_dtype=torch.float64,jacobian_dtype=torch.float64)
    reference64=LAAdapter(text32.double(),v3.logit_scale.double())
    expected64=build_curvature(reference64,x32.double(),structure='diag')
    close('explicit_float64_J_and_p_without_center_mutation',actual64.values,expected64.values,atol=0,rtol=0)
    passed('float64_curvature_does_not_change_fitted_center_dtype',actual64.center.dtype==torch.float32)
    text5=torch.randn(5,d,generator=generator)
    x5=torch.randn(10,d,generator=generator)
    y5=torch.arange(10)%5
    legacy5=V2(text5,2.3)
    legacy5.initialize_support(x5,y5)
    legacy5.build_posterior(x5,y5,batch_size=2)
    v35=LAAdapter(text5,2.3)
    v35.initialize_support(x5,y5)
    bridge5=build_curvature(v35,x5,structure="diag",topk=3,clip_quantile=.95,chunk_size=2)
    close("top3_bridge_C_greater_than3_vs_V2",bridge5.values,legacy5.ggn_diag_clipped,atol=2e-6,rtol=2e-5)
    old_delta = fixed_noise*v2.ggn_cov.sqrt()
    analytic_prediction = four_predictors(v3,x32,old_delta,draw_chunk_size=3)["D_linearized_posterior"]["probabilities"].float()
    close("V3_analytic_linear_predict_vs_V2",analytic_prediction,v2.predict_proba(x32,mc_samples=7,noise=fixed_noise),atol=2e-6,rtol=2e-6)
    from revision_benchmark_v3.adapters.ba import BAAdapter
    ba=BAAdapter(text,2.3)
    ba_noise,ba_noise_meta=make_noise(ba,11,generator=torch.Generator().manual_seed(88))
    ba_result=predict_ba_prefixes(ba,x,ba_noise,[1,3,7,11],temperature=.9,draw_chunk_size=4)
    ba_logits=ba._sample_logits(x,11,noise=ba_noise)
    for k in (1,3,7,11):
        close("BA_released_true_noise_prefix_%d"%k,ba_result["prefixes"][k]["probabilities"],(ba_logits[:k].mean(0)/.9).softmax(-1))
        close("BA_probability_mean_true_noise_prefix_%d"%k,ba_result["prefixes"][k]["probability_mean_probabilities"],(ba_logits[:k]/.9).softmax(-1).mean(0))
    passed("BA_MI_is_probability_mean_not_released_entropy",ba_result["metadata"]["EH_MI_p2_interpretation"]=="posterior_probability_mean_not_released_logit_mean_entropy")
    ba32=BAAdapter(text32,2.3)
    no32=ba_noise.float()
    pref32=predict_ba_prefixes(ba32,x32,no32,[11],draw_chunk_size=3)
    close("BA_float32_prefix_released_matches_adapter",pref32['prefixes'][11]['probabilities'],
          ba32.predict_proba(x32,mc_samples=11,noise=no32),atol=2e-6,rtol=2e-6)
    # Real backbone dimensions, synthetic random arrays only.
    for latent in (512,1024):
        t=torch.randn(2,latent,generator=generator);f=torch.randn(2,latent,generator=generator)
        m=LAAdapter(t,3.)
        _,g=normalized_logits_and_jacobian_blocks(f,t,m.logit_scale)
        j=jacobian(lambda w:m._logits_with_proto(f[:1],w)[0],t)
        close("analytic_J_synthetic_d%d"%latent,g[0,0],j[0,0],atol=2e-7,rtol=2e-5)
        curv=build_curvature(m,f,structure="diag")
        passed("synthetic_backbone_dimension_%d"%latent,curv.values.shape==(2,latent))
    fails("block_elementwise_clip_forbidden",lambda:build_curvature(adapter,x,structure="classblock",clip_quantile=.95))
    fails("full_resource_guard",lambda:build_curvature(adapter,x,structure="full",max_full_parameters=2))
    fails("negative_row_weights_rejected",lambda:build_curvature(adapter,x,row_weights=-weights))
    fails("invalid_prefix_rejected",lambda:predict_prefixes(adapter,x,delta,[12]))
    near_symmetric=full_base['full'].values.clone();near_symmetric[0,1]+=1e-12
    sym,audit=symmetrize_with_audit(near_symmetric,'full')
    close('explicit_G_symmetrization_matches_average',sym,(near_symmetric+near_symmetric.t())*.5,atol=0,rtol=0)
    passed('raw_asymmetry_recorded_before_average',audit['raw_symmetry_max_abs_residual']>0 and
           audit['large_raw_asymmetry_rejected_before_averaging'])
    broken=full_base['full'].values.clone();broken[0,1]+=.01
    fails('large_G_asymmetry_rejected_not_repaired',lambda:symmetrize_with_audit(broken,'full'),RuntimeError)
    broken_blocks=full_base['classblock'].values.clone();broken_blocks[0,0,1]+=.01;broken_blocks[-1]*=1e16
    fails('each_classblock_audit_prevents_large_block_masking',lambda:symmetrize_with_audit(broken_blocks,'classblock'),RuntimeError)
    broken_curvature=CurvatureResult('full',broken,full_base['full'].center,full_base['full'].metadata,[])
    fails('loaded_bad_G_rejected_before_precision_factor',lambda:posterior_from_curvature(broken_curvature),RuntimeError)
    passed('direct_GGN_and_precision_audits_persisted',
           full_base['full'].metadata['symmetry_audit']['large_raw_asymmetry_rejected_before_averaging'] and
           full_post.metadata['precision_input_symmetry_audit']['large_raw_asymmetry_rejected_before_averaging'])
    # Resource checks use CPU random arrays and injected counters only: no CUDA
    # availability query, allocation, sleep, process, pretrained weights or I/O.
    estimate=full_storage_estimate(c*d,torch.float64,chunk_rows=2,decorrelate=True)
    passed('full_storage_lower_bound_is_three_live_matrices',
           estimate['three_live_dense_matrices_lower_bound_bytes']==3*(c*d)**2*8 and not estimate['is_upper_bound_or_OOM_guarantee'])
    tiny=PosteriorResourceGuard('cpu',host_available_bytes=1)
    fails('resource_preflight_CPU_small_budget_rejected',lambda:tiny.preflight(estimate),ResourceFailure)
    passed('resource_failure_records_consumed_time_and_no_numerical_change',
           tiny.to_dict()['failure']['elapsed_s']>=0 and not tiny.to_dict()['numeric_or_chunk_configuration_automatically_changed'])
    clock_value=[0.]
    timed=PosteriorResourceGuard('cpu',timeout_s=7200.,clock=lambda:clock_value[0])
    clock_value[0]=7201.
    fails('cooperative_7200s_deadline_injected_clock',lambda:timed.checkpoint('synthetic_boundary'),ResourceFailure)
    fake_gpu={'total_bytes':1000,'free_bytes':900,'allocated_bytes':100,'reserved_bytes':100,
              'peak_allocated_bytes':100,'peak_reserved_bytes':100}
    simulated=PosteriorResourceGuard('cuda:0',gpu_snapshot_provider=lambda:fake_gpu)
    simulated.preflight({'estimated_additional_storage_bytes':100},allocation_device='cuda:0')
    fake_gpu.update(free_bytes=150,allocated_bytes=850,reserved_bytes=850,peak_allocated_bytes=850,peak_reserved_bytes=850)
    fails('GPU_80percent_actual_peak_simulated_without_CUDA',lambda:simulated.checkpoint('synthetic_after_kernel'),ResourceFailure)
    fake_gpu.update(free_bytes=900,allocated_bytes=100,reserved_bytes=100,peak_allocated_bytes=100,peak_reserved_bytes=100)
    simulated=PosteriorResourceGuard('cuda:0',gpu_snapshot_provider=lambda:fake_gpu)
    fails('GPU_80percent_preflight_headroom_simulated_without_CUDA',
          lambda:simulated.preflight({'estimated_additional_storage_bytes':701},allocation_device='cuda:0'),ResourceFailure)
    guarded=PosteriorResourceGuard('cpu',host_available_bytes=10**8)
    guarded.preflight(estimate)
    guarded_G=build_curvature(adapter,x,structure='full',row_weights=weights,chunk_size=2,resource_guard=guarded)
    close('resource_checks_do_not_change_GGN',guarded_G.values,full_base['full'].values,atol=0,rtol=0)
    guarded_Q=posterior_from_curvature(guarded_G,decorrelate=True,marginal_column_chunk=2,resource_guard=guarded)
    guard_receipt=guarded.finish()
    passed('resource_guard_curvature_factor_marginal_boundaries_checked',
           guard_receipt['finished'] and guard_receipt['check_count']>10 and
           all(guard_receipt['checkpoints_by_phase'].get(name,0)>0 for name in ('GGN','precision','marginals')) and
           guard_receipt['deadline_is_cooperative_not_hard_process_timeout'])
    (output/'resource_guard_receipts.json').write_text(json.dumps({'successful':guard_receipt,
        'CPU_preflight_failure':tiny.to_dict(),'injected_deadline':timed.to_dict(),'simulated_GPU_preflight':simulated.to_dict(),
        'no_real_GPU_query_or_execution':True,'hard_process_watchdog_implemented':False},indent=2),encoding='utf-8')
    curv_payload=output/"curvature.pt"
    torch.save(full_base["full"].to_payload(),curv_payload)
    restored=CurvatureResult.from_payload(torch.load(curv_payload,weights_only=True))
    close("curvature_weights_only_roundtrip",restored.values,full_base["full"].values,atol=0,rtol=0)
    torch.save({"four_predictors":four,"prefixes":prefixes,"diagnostics":diag,"noise_metadata":noise_meta,
                "BA_prefixes":ba_result,"BA_noise_metadata":ba_noise_meta},output/"synthetic_prediction_evidence.pt")
    package=Path(__file__).resolve().parent
    runner_report=check_runner(output/'runner') if include_runner else None
    source_files=[package/"adapters/la.py",package/"curvature.py",package/"predictors.py",package/'ablation_runner.py',package/'resource_guard.py',Path(__file__)]
    report={"status":"passed","scope":"synthetic_engineering_not_scientific","device":"cpu",
            "torch":str(torch.__version__),"training_steps":0 if runner_report is None else 102,"real_images_or_pretrained_weights_loaded":False,
            "historical_results_reevaluated":False,"GPU_or_SSH_used":False,
            "checks":checks,"check_count":len(checks),"wall_s":time.perf_counter()-started,
            "source_sha256":{str(p.relative_to(package)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
            "implemented_scope":["W01_four_predictors","W02_same_actual_delta_errors_radius_probe","W03_direct_diag_classblock_full_GGN_and_topk_cap_bridge","matched_marginal_covariance_decorrelation","W04_explicit_training_L2_initialization_options","W05_prior_precision","W06_actual_noise_prefix_and_online_EH_MI_p2_energy"],
            "not_implemented":["automatic_full_task_manifest_executor","lowrank_and_Kronecker_builders","scientific_experiment_results"],
            "ablation_runner_implemented":True,"runner_check":runner_report,
            "synthetic_training_updates":0 if runner_report is None else 102}
    (output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--core-only",action="store_true",help="Skip the tiny CPU fitted-run wiring checks")
    args=p.parse_args()
    try:
        report=run(args.output,include_runner=not args.core_only)
    except BaseException as error:
        directory=Path(args.output)
        if directory.is_dir():
            (directory/"failure.json").write_text(json.dumps({"status":"failed",
                "scope":"synthetic_engineering_not_scientific","error":type(error).__name__+": "+str(error),
                "traceback":traceback.format_exc()},ensure_ascii=False,indent=2),encoding="utf-8")
        raise
    print(json.dumps({"status":report["status"],"scope":report["scope"],"checks":report["check_count"],"wall_s":report["wall_s"]},indent=2))


if __name__=="__main__":
    main()
