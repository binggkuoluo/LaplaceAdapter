"""Gated, append-only mechanism evaluation of an explicitly fitted V3 run.

Production requires the review gate. Tests use CPU synthetic fixtures only.
No training, auto-launch, test-dependent selection or source mutation exists.
The current entry consumes a materialized tensor bank, not sharded streaming.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import traceback

import torch

from .curvature import (CurvatureResult, PrecisionPosterior, build_curvature,
                        posterior_from_curvature, tensor_sha256)
from .predictors import (make_noise, four_predictors, predict_prefixes, predict_ba_prefixes,
                         linearization_diagnostics, radius_diagnostics)
from .permissions import require_execution
from .profiling import PhaseRecorder
from .data import canonical_hash, file_sha256
from .metrics import evaluate
from .resource_guard import PosteriorResourceGuard, ResourceFailure, full_storage_estimate


OPERATIONS = ("four_predictors", "W02", "curvature", "W05", "MC_prefix", "curvature_weight", "duration")
CONDITIONS = {
    "legacy_top3_cap": ("diag", 3, .95, False),
    "top3_diag_no_clip": ("diag", 3, None, False),
    "diag": ("diag", None, None, False),
    "classblock": ("classblock", None, None, False),
    "full": ("full", None, None, False),
    "classblock_marginal_diag": ("classblock", None, None, True),
    "full_marginal_diag": ("full", None, None, True),
}


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_cpu(v) for v in value]
    return value


def _merge(rows):
    first = rows[0]
    if isinstance(first, torch.Tensor):
        return torch.cat([x.detach().cpu() for x in rows], dim=0)
    if isinstance(first, dict):
        return {k: _merge([x[k] for x in rows]) for k in first}
    return first


def _compact_statistics(stats):
    # E[p²] plus pbar reconstructs variance; no duplicated full variance arrays.
    wanted = ("expected_entropy", "predictive_entropy", "mutual_information", "mutual_information_raw",
              "probability_second_moment", "mean_raw_logits", "mean_sample_energy", "energy_of_mean_logits")
    return {k: stats[k] for k in wanted}


def _identity(bank_sha, checkpoint_sha, center, *, view_count, weighting, condition):
    return {"bank_sha256": bank_sha, "fit_checkpoint_sha256": checkpoint_sha,
            "center_sha256": tensor_sha256(center), "view_count": view_count,
            "weighting": weighting, "curvature_condition": condition}


def _validate_identity(payload, identity, *, curvature_only=False):
    source=dict(payload.get("runner_identity",{}))
    target=dict(identity)
    if curvature_only:
        base=lambda name: {"classblock_marginal_diag":"classblock","full_marginal_diag":"full"}.get(name,name)
        for value in (source,target):
            if "curvature_condition" in value:
                value["curvature_condition"]=base(value["curvature_condition"])
    if source != target:
        raise ValueError("Curvature/posterior identity differs from run/bank/center/view/weight condition")


def _diagnostic_indices(ids, labels, limit):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("diagnostic_limit must be positive integer")
    groups = {}
    for i, (sample_id, label) in enumerate(zip(ids, labels.tolist())):
        digest = hashlib.sha256(("W02_FIXED_ID_SELECTION:"+sample_id).encode()).hexdigest()
        groups.setdefault(label, []).append((digest, i))
    order = sorted(groups, key=lambda c: hashlib.sha256(("W02_CLASS_ORDER:"+str(c)).encode()).hexdigest())
    for c in groups:
        groups[c].sort(reverse=True)
    selected = []
    while len(selected) < min(limit, len(ids)):
        for c in order:
            if groups[c] and len(selected) < min(limit, len(ids)):
                selected.append(groups[c].pop()[1])
    return selected


def _legacy_cache(path, identity, adapter, config, complete_rows):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("checkpoint_sha256") != identity["fit_checkpoint_sha256"] or
            saved.get("bank_sha256") != identity["bank_sha256"] or saved.get("rows") != complete_rows):
        raise ValueError("Legacy posterior cache is not the exact complete run posterior")
    model = saved["model"]
    center = adapter.prototypes.detach().cpu()
    if not torch.equal(model["prototypes"], center) or not torch.equal(model["prototypes_map"], center):
        raise ValueError("Legacy posterior cache changed the fitted center")
    values, variance = model["ggn_diag_clipped"], model["ggn_cov"]
    if not torch.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Invalid legacy diagonal covariance")
    metadata = dict(structure="diag", target="legacy_top3_parameter_diag_global95cap",
        center_sha256=identity["center_sha256"], observations=complete_rows,
        source_cache_sha256=file_sha256(path), reused_existing_complete_posterior=True,
        topk=3, clip_quantile=.95)
    curvature = CurvatureResult("diag", values, center, metadata, [])
    options = config["profile"].get("constructor_options", {})
    posterior = PrecisionPosterior("covariance_diagonal", variance.sqrt(), center,
        dict(center_sha256=identity["center_sha256"], prior_precision=options.get("prior_precision",10000.),
             jitter=options.get("jitter",1e-6), factor_convention="existing_diagonal_covariance_std_product",
             source_cache_sha256=file_sha256(path), decorrelated_covariance_control=False,
             explicit_dense_inverse_constructed=False), [])
    return curvature, posterior


def run_operation(run_dir, output_dir, *, operation, bank_path=None, provenance_file,
                  mc_seed, temperature, device="cuda", mc_samples=1000,
                  prediction_batch_size=8, draw_chunk_size=64, prefixes=None,
                  curvature_condition=None, prior_precision=10000., jitter=1e-6,
                  curvature_file=None, posterior_file=None, curvature_views=20,
                  weighting="sum", factor_dtype="float32", curvature_chunk_size=16,
                  checkpoint_name="final_fit.pt", diagnostic_limit=200,
                  radius_probe=True, save_actual_draws=False,
                  thresholds=(.8,.85,.9,.95,.99), max_full_parameters=16384,
                  posterior_timeout_s=7200., gpu_memory_fraction=.8,
                  diagnostic_host_available_bytes=None):
    """One explicitly chosen operation/condition; no grid search or scheduler."""
    from .run_formal import _restore, _sources
    operation = "W05" if operation == "posterior_precision" else operation
    if operation not in OPERATIONS:
        raise ValueError("Unknown mechanism operation")
    if Path(checkpoint_name).name != checkpoint_name or checkpoint_name in (".",".."):
        raise ValueError("checkpoint_name must be a plain fitted checkpoint filename")
    if operation=="duration" and checkpoint_name=="final_fit.pt":
        raise ValueError("duration requires an explicit prespecified intermediate checkpoint; no final fallback")
    run_dir, output_dir = Path(run_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError("Refusing to overwrite an ablation condition")
    cfg = json.loads((run_dir/"config.json").read_text(encoding="utf-8"))
    method = cfg["method"]
    if method != "LA" and not (method == "BA" and operation == "MC_prefix"):
        raise ValueError("LA mechanisms require an LA run; BA is supported for MC_prefix only")
    if any(isinstance(k,bool) or not isinstance(k,int) or k<1 for k in (mc_samples,prediction_batch_size,draw_chunk_size,curvature_chunk_size)):
        raise ValueError("MC and chunk/batch sizes must be positive integers")
    if isinstance(mc_seed,bool) or not isinstance(mc_seed,int) or not 0<=mc_seed<2**63:
        raise ValueError("mc_seed must be an explicit nonnegative 63-bit integer")
    if method=="BA" and save_actual_draws:
        raise NotImplementedError("BA stores replayable per-batch RNG states/hashes; full BA actual-noise archiving is not implemented")
    requested=list(prefixes or [1,5,10,20,50,100,200,500,1000]) if operation=="MC_prefix" else [mc_samples]
    if (not requested or any(isinstance(k,bool) or not isinstance(k,int) or not 1<=k<=mc_samples for k in requested)
            or len(set(requested))!=len(requested)):
        raise ValueError("Requested true prefixes must be distinct integer counts <= maximum MC")
    if isinstance(curvature_views,bool) or curvature_views not in (1,5,10,20) or weighting not in ("sum","per_original_mean"):
        raise ValueError("Choose explicit nested 1/5/10/20 views and sum/per_original_mean")
    if operation != "curvature_weight" and (curvature_views != 20 or weighting != "sum"):
        raise ValueError("Only curvature_weight changes support observation count/weight")
    condition = curvature_condition or ("diag" if operation=="curvature" else "legacy_top3_cap")
    if condition not in CONDITIONS:
        raise ValueError("Unknown explicit curvature condition")
    dtype = {"float32":torch.float32,"float64":torch.float64}.get(factor_dtype)
    if dtype is None:
        raise ValueError("factor_dtype must be float32 or float64")
    temperature, prior_precision, jitter = float(temperature), float(prior_precision), float(jitter)
    if not (0 < temperature < float("inf") and 0 < prior_precision < float("inf") and 0 <= jitter < float("inf")):
        raise ValueError("Invalid temperature/prior/jitter")
    provenance_file = Path(provenance_file).resolve()
    provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    if provenance.get("temperature") != temperature or provenance.get("dataset") != cfg["profile"]["dataset"] or provenance.get("test_optimized",False):
        raise ValueError("Explicit temperature provenance differs from task or is test optimized")
    if temperature != 1 and not any(k in provenance for k in ("historical_source_evidence","selection_provenance","policy_decision")):
        raise ValueError("Non-T1 requires explicit historical/selection provenance")
    diagnostic = bool(cfg["diagnostic_only"])
    if not diagnostic and (posterior_timeout_s!=7200. or gpu_memory_fraction!=.8 or diagnostic_host_available_bytes is not None):
        raise ValueError("Production resource limits are fixed; overrides are CPU fixture diagnostics only")
    permissions = [require_execution("predict", diagnostic=diagnostic, metadata=cfg["bank_metadata"], device=device)]
    if cfg["profile"]["dataset"]=="cifar10":
        permissions.append(require_execution("OOD",diagnostic=diagnostic,metadata=cfg["bank_metadata"],device=device))
    legacy_path = run_dir/"posterior_full.pt"
    options = cfg["profile"].get("constructor_options",{})
    can_reuse_legacy = (method=="LA" and operation in ("four_predictors","W02","MC_prefix")
        and condition=="legacy_top3_cap" and posterior_file is None and curvature_file is None
        and legacy_path.is_file() and checkpoint_name=="final_fit.pt"
        and factor_dtype=="float32"
        and prior_precision==options.get("prior_precision",10000.) and jitter==options.get("jitter",1e-6)
        and options.get("topk",3)==3 and options.get("clip_quantile",.95)==.95)
    needs_posterior = method=="LA" and posterior_file is None and not can_reuse_legacy
    if needs_posterior:
        permissions.append(require_execution("posterior", diagnostic=diagnostic,metadata=cfg["bank_metadata"],device=device))
    signature = inspect.signature(_restore)
    if checkpoint_name!="final_fit.pt" and "checkpoint_name" not in signature.parameters:
        raise NotImplementedError("duration/intermediate restore not implemented; refusing final-checkpoint fallback")
    restore_kwargs = {"checkpoint_name":checkpoint_name} if "checkpoint_name" in signature.parameters else {}
    if "operation" in signature.parameters:
        restore_kwargs["operation"] = "posterior" if needs_posterior else "predict"
    out,config,checkpoint,bank,adapter,x,y,dev = _restore(run_dir,device,**restore_kwargs)
    explicit_bank = Path(bank_path or config["bank_path"]).resolve()
    if file_sha256(explicit_bank)!=config["bank_sha256"]:
        raise ValueError("Explicit bank differs from the fitted run bank")
    if provenance.get("bank_sha256",config["bank_sha256"]) != config["bank_sha256"]:
        raise ValueError("Provenance bank identity mismatch")
    test, labels = bank["test_features"], bank["test_labels"].cpu()
    ids = [r["id"] for r in bank["manifest"]["test"]]
    checkpoint_sha = file_sha256(run_dir/checkpoint_name)
    identity = _identity(config["bank_sha256"],checkpoint_sha,adapter.prototypes if method=="LA" else adapter.text_features_unnorm_mean,
                         view_count=curvature_views,weighting=weighting,condition=condition)
    output_dir.mkdir(parents=True,exist_ok=False)
    recorder = PhaseRecorder(dev)
    report = {"schema":"LA_V3_MECHANISM_RUN_V1","status":"running","operation":operation,"method":method,
        "scope":"synthetic_engineering_not_scientific" if diagnostic else "authorized_mechanism_experiment",
        "diagnostic_only":diagnostic,"scientific_results":not diagnostic,"permissions":permissions,
        "run_dir":str(run_dir),"config_sha256":canonical_hash(config),"checkpoint_name":checkpoint_name,
        "checkpoint_epoch":checkpoint.get("next_epoch"),"identity":identity,"temperature":temperature,
        "temperature_provenance":provenance,"provenance_sha256":file_sha256(provenance_file),
        "bank_sha256":config["bank_sha256"],"manifest_identity_hash":bank["manifest"]["identity_hash"],
        "MC_seed":int(mc_seed),"MC_samples":mc_samples,"prediction_batch_size":prediction_batch_size,
        "full_test":True,"test_rows":len(ids),"source_hashes":_sources(),"phases":recorder.records,
        "training_executed":False,"temperature_search_executed":False,"posterior_center_shifted":False,
        "metrics":{},"tensor_bank_materialized_not_shard_streaming":True}
    _write(output_dir/"condition_manifest.json",report)
    resource_guard=None
    try:
        posterior = curvature = None
        if method=="LA":
            if CONDITIONS[condition][0]=="full" and posterior_file is None:
                resource_guard=PosteriorResourceGuard(dev,timeout_s=posterior_timeout_s,
                    gpu_memory_fraction=gpu_memory_fraction,host_available_bytes=diagnostic_host_available_bytes)
                estimate=full_storage_estimate(adapter.prototypes.numel(),dtype,chunk_rows=curvature_chunk_size,
                    build_curvature=True,decorrelate=CONDITIONS[condition][3])
                estimate["GGN_source"]="cache_to_be_loaded" if curvature_file else "new_direct_accumulation"
                resource_guard.preflight(estimate,allocation_device="cpu" if curvature_file else dev)
            if posterior_file:
                saved=torch.load(posterior_file,map_location="cpu",weights_only=True)
                _validate_identity(saved,identity)
                posterior=PrecisionPosterior.from_payload(saved)
                if posterior.metadata["prior_precision"]!=prior_precision or posterior.metadata["jitter"]!=jitter:
                    raise ValueError("Loaded posterior lambda/jitter differs from requested condition")
                if posterior.factor.dtype!=dtype:
                    raise ValueError("Loaded posterior factor dtype differs from requested condition")
                report["posterior_reused_from"]={"path":str(posterior_file),"sha256":file_sha256(posterior_file)}
            elif can_reuse_legacy:
                curvature,posterior=_legacy_cache(legacy_path,identity,adapter,config,x.shape[0]*x.shape[1])
                report["posterior_reused_from"]={"path":str(legacy_path),"sha256":file_sha256(legacy_path)}
            else:
                if curvature_file:
                    saved=torch.load(curvature_file,map_location="cpu",weights_only=True)
                    _validate_identity(saved,identity,curvature_only=True)
                    curvature=CurvatureResult.from_payload(saved)
                    report["curvature_reused_from"]={"path":str(curvature_file),"sha256":file_sha256(curvature_file)}
                else:
                    structure,topk,cap,decorrelate=CONDITIONS[condition]
                    selected=x[:,:curvature_views].flatten(0,1)
                    # Scale AFTER clipping for exact fixed-G likelihood-weight control.
                    curvature=build_curvature(adapter,selected,structure=structure,topk=topk,clip_quantile=cap,
                        chunk_size=curvature_chunk_size,accumulation_dtype=dtype,jacobian_dtype=dtype,
                        max_full_parameters=max_full_parameters,resource_guard=resource_guard)
                    curvature.metadata.update(view_count=curvature_views,weighting=weighting)
                    if weighting=="per_original_mean":
                        curvature.values=curvature.values/curvature_views
                        curvature.metadata.update(post_cap_weight=1/curvature_views,
                            row_weight_sum=len(selected)/curvature_views,trace=float(curvature.diagonal.sum()))
                posterior=posterior_from_curvature(curvature,prior_precision=prior_precision,jitter=jitter,
                    decorrelate=CONDITIONS[condition][3],factor_dtype=dtype,resource_guard=resource_guard)
            if resource_guard is not None:
                report["resource_guard"]=resource_guard.finish()
            with recorder.phase("curvature_factor_artifact_IO"):
                if curvature is not None:
                    payload=curvature.to_payload();payload["runner_identity"]=identity
                    torch.save(payload,output_dir/"curvature.pt")
                    report["curvature"]={"metadata":curvature.metadata,"phases":curvature.phases,
                        "path":str(output_dir/"curvature.pt"),"sha256":file_sha256(output_dir/"curvature.pt")}
                payload=posterior.to_payload();payload["runner_identity"]=identity
                torch.save(payload,output_dir/"posterior_factor.pt")
                report["posterior"]={"metadata":posterior.metadata,"phases":posterior.phases,
                    "path":str(output_dir/"posterior_factor.pt"),"sha256":file_sha256(output_dir/"posterior_factor.pt")}
        rng=torch.Generator(device="cpu").manual_seed(int(mc_seed))
        rng_records=[];delta=None;global_noise=None
        if method=="LA":
            with recorder.phase("T_sampling_global_actual_delta"):
                global_noise,noise_meta=make_noise(adapter,mc_samples,generator=rng)
                delta=posterior.sample_delta(global_noise).to(adapter.prototypes)
                delta=(adapter.prototypes.detach()[None]+delta)-adapter.prototypes.detach()[None]
                noise_meta.update(actual_delta_sha256=tensor_sha256(delta),factor_convention=posterior.metadata["factor_convention"],
                    actual_delta_convention="center_plus_factor_draw_then_subtract_same_center_in_prediction_dtype")
                rng_records.append(noise_meta)
                if not save_actual_draws:
                    global_noise=None
        probability_rows,statistic_rows={},{}
        def append(name,stats,p=None):
            probability_rows.setdefault(name,[]).append((stats["probabilities"] if p is None else p).detach().cpu())
            statistic_rows.setdefault(name,[]).append(_cpu(_compact_statistics(stats)))
        with recorder.phase("full_test_head_prediction_and_online_statistics"):
            for start in range(0,len(ids),prediction_batch_size):
                features=test[start:start+prediction_batch_size].to(dev)
                if method=="BA":
                    noise,meta=make_noise(adapter,mc_samples,generator=rng)
                    meta.update(test_start=start,test_count=len(features))
                    rng_records.append(meta)
                    prediction=predict_ba_prefixes(adapter,features,noise,requested,temperature=temperature,draw_chunk_size=draw_chunk_size)
                    for k,entry in prediction["prefixes"].items():
                        stats=entry["statistics_of_probability_mean"]
                        append("BA_released_L%d"%k,stats,entry["probabilities"])
                        append("BA_probability_mean_L%d"%k,stats,entry["probability_mean_probabilities"])
                elif operation in ("four_predictors","W02"):
                    prediction=four_predictors(adapter,features,delta,temperature=temperature,draw_chunk_size=draw_chunk_size)
                    for name in ("A_nonlinear_center","B_linearized_center","C_nonlinear_posterior","D_linearized_posterior"):
                        append(name,prediction[name])
                else:
                    prediction=predict_prefixes(adapter,features,delta,requested,temperature=temperature,draw_chunk_size=draw_chunk_size)
                    for k,stats in prediction["prefixes"].items():
                        append("LA_linearized_L%d"%k,stats)
        if method=="LA" and operation in ("four_predictors","W02"):
            selected=_diagnostic_indices(ids,labels,diagnostic_limit)
            with recorder.phase("W02_same_actual_delta_diagnostics"):
                diag=linearization_diagnostics(adapter,test[selected].to(dev),delta,temperature=temperature,
                                               draw_chunk_size=draw_chunk_size)
                diagnostics={"diagnostic_indices":selected,"sample_ids":[ids[i] for i in selected],
                             "selection":"fixed_ID_hash_roundrobin_classes_not_model_outputs","errors":diag}
                if radius_probe:
                    diagnostics["radius_probe"]=radius_diagnostics(adapter,test[selected].to(dev),delta,mc_limit=min(100,mc_samples),
                        temperature=temperature,draw_chunk_size=draw_chunk_size)
            with recorder.phase("W02_diagnostics_IO"):
                torch.save(_cpu(diagnostics),output_dir/"W02_diagnostics.pt")
            report["W02"]={"path":str(output_dir/"W02_diagnostics.pt"),"rows":len(selected),
                "classes_present":int(labels[selected].unique().numel()),"summary":diag["summary"],
                "actual_delta_sha256":diag["actual_delta_sha256"]}
        with recorder.phase("probabilities_RNG_and_statistics_IO"):
            probabilities={k:torch.cat(v) for k,v in probability_rows.items()}
            statistics={k:_merge(v) for k,v in statistic_rows.items()}
            payload={"schema":"LA_V3_MECHANISM_PROBABILITIES_V1","sample_ids":ids,"labels":labels,
                "probabilities":probabilities,"statistics":statistics,"identity":identity,"temperature":temperature,
                "MC_seed":int(mc_seed),"MC_samples":mc_samples,"true_prefixes":requested,
                "MC_draw_scope":"one_global_actual_delta_over_all_test_rows" if method=="LA" else "released_BA_per_test_batch_actual_noise_prefixes",
                "fit_checkpoint_sha256":checkpoint_sha,"bank_sha256":config["bank_sha256"],
                "per_MC_logits_stored":False,"RNG_records":rng_records,"diagnostic_only":diagnostic}
            torch.save(payload,output_dir/"probabilities.pt")
            torch.save({"records":rng_records,"global_noise":_cpu(global_noise) if save_actual_draws else None,
                        "actual_delta":_cpu(delta) if save_actual_draws else None,
                        "actual_draws_saved":bool(save_actual_draws)},output_dir/"rng_and_draws.pt")
        with recorder.phase("metrics_from_full_saved_probabilities"):
            for name,p in probabilities.items():
                main=evaluate(p.numpy(),labels.numpy(),sample_ids=ids,bins=10,thresholds=thresholds)
                main["bin_sensitivity"]={}
                for bins in (15,20):
                    sens=evaluate(p.numpy(),labels.numpy(),sample_ids=ids,bins=bins,thresholds=thresholds,include_curve=False,include_per_class=False)
                    main["bin_sensitivity"][str(bins)]={k:sens[k] for k in ("ece_percent","aece_percent")}
                report["metrics"][name]=main
        if tensor_sha256(adapter.prototypes if method=="LA" else adapter.text_features_unnorm_mean)!=identity["center_sha256"]:
            raise RuntimeError("Mechanism evaluation changed the fitted center")
        report.update(status="complete",probabilities_sha256=file_sha256(output_dir/"probabilities.pt"),
            RNG_artifact_sha256=file_sha256(output_dir/"rng_and_draws.pt"),per_MC_logits_stored=False,
            MC_draws_saved=bool(save_actual_draws),ready_operations=list(OPERATIONS),
            scientific_results_require_real_gate_and_full_identity=True)
        _write(output_dir/"evaluation_report.json",report)
        _write(output_dir/"condition_manifest.json",report)
        return report
    except BaseException as error:
        is_resource_failure=isinstance(error,ResourceFailure) or (resource_guard is not None and
            (isinstance(error,MemoryError) or isinstance(error,torch.cuda.OutOfMemoryError)))
        if is_resource_failure:
            report.update(status="resource_failure",result_status="NA",scientific_results=False,metrics={},
                error=type(error).__name__+": "+str(error),traceback=traceback.format_exc(),
                resource_guard=resource_guard.to_dict() if resource_guard is not None else None,
                resource_failure_details=error.details if isinstance(error,ResourceFailure) else {"reason":"allocation_OOM"},
                condition_not_completed=True,other_condition_directories_untouched=True,
                automatic_numerical_or_chunk_retry=False)
            _write(output_dir/"resource_failure.json",report)
            _write(output_dir/"evaluation_report.json",report)
            _write(output_dir/"condition_manifest.json",report)
            return report
        report.update(status="failed",error=type(error).__name__+": "+str(error),traceback=traceback.format_exc())
        _write(output_dir/"evaluation_report.json",report)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=True);p.add_argument("--output",required=True)
    p.add_argument("--operation",choices=OPERATIONS+("posterior_precision",),required=True)
    p.add_argument("--bank");p.add_argument("--provenance-file",required=True)
    p.add_argument("--mc-seed",type=int,required=True);p.add_argument("--temperature",type=float,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--mc-samples",type=int,default=1000)
    p.add_argument("--prediction-batch-size",type=int,default=8);p.add_argument("--draw-chunk-size",type=int,default=64)
    p.add_argument("--prefixes",type=int,nargs="+");p.add_argument("--curvature-condition",choices=tuple(CONDITIONS))
    p.add_argument("--prior-precision",type=float,default=10000.);p.add_argument("--jitter",type=float,default=1e-6)
    p.add_argument("--curvature-file");p.add_argument("--posterior-file")
    p.add_argument("--curvature-views",type=int,default=20);p.add_argument("--weighting",choices=("sum","per_original_mean"),default="sum")
    p.add_argument("--factor-dtype",choices=("float32","float64"),default="float32")
    p.add_argument("--curvature-chunk-size",type=int,default=16);p.add_argument("--checkpoint-name",default="final_fit.pt")
    p.add_argument("--posterior-timeout-s",type=float,default=7200.)
    p.add_argument("--gpu-memory-fraction",type=float,default=.8)
    p.add_argument("--diagnostic-host-available-bytes",type=int)
    p.add_argument("--diagnostic-limit",type=int,default=200);p.add_argument("--no-radius-probe",action="store_true")
    p.add_argument("--save-actual-draws",action="store_true");p.add_argument("--max-full-parameters",type=int,default=16384)
    a=p.parse_args()
    r=run_operation(a.run_dir,a.output,operation=a.operation,bank_path=a.bank,provenance_file=a.provenance_file,
        mc_seed=a.mc_seed,temperature=a.temperature,device=a.device,mc_samples=a.mc_samples,
        prediction_batch_size=a.prediction_batch_size,draw_chunk_size=a.draw_chunk_size,prefixes=a.prefixes,
        curvature_condition=a.curvature_condition,prior_precision=a.prior_precision,jitter=a.jitter,
        curvature_file=a.curvature_file,posterior_file=a.posterior_file,curvature_views=a.curvature_views,
        weighting=a.weighting,factor_dtype=a.factor_dtype,curvature_chunk_size=a.curvature_chunk_size,
        checkpoint_name=a.checkpoint_name,diagnostic_limit=a.diagnostic_limit,radius_probe=not a.no_radius_probe,
        save_actual_draws=a.save_actual_draws,max_full_parameters=a.max_full_parameters,
        posterior_timeout_s=a.posterior_timeout_s,gpu_memory_fraction=a.gpu_memory_fraction,
        diagnostic_host_available_bytes=a.diagnostic_host_available_bytes)
    print(json.dumps({"status":r["status"],"operation":r["operation"],"scope":r["scope"],"test_rows":r["test_rows"]},ensure_ascii=False))


if __name__=="__main__":
    main()
