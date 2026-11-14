"""Integration-only shared-bank wiring for CLAP, BA and LA.

This command cannot run a research training budget: at most three partial
epochs, one batch per partial epoch, sixteen test rows and thirty-two LA
posterior rows. All exported metrics are engineering diagnostics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import traceback

import torch

from revision_benchmark_v3.adapters.ba import BAAdapter
from revision_benchmark_v3.adapters.clap import CLAPAdapter
from revision_benchmark_v3.adapters.la import LAAdapter
from revision_benchmark_v3.data import canonical_hash, epoch_plan, file_sha256, validate_bank
from revision_benchmark_v3.metrics import evaluate
from revision_benchmark_v3.profiling import PhaseRecorder
from revision_benchmark_v3.state import export_minimal, load_minimal, parameter_inventory
from revision_benchmark_v3.permissions import require_execution


ADAPTERS = {"CLAP": CLAPAdapter, "BA": BAAdapter, "LA": LAAdapter}
SCOPE = "integration_only_partial_epochs_and_subset_predictions_not_research_results"


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cpu(item) for item in value]
    return value


def _tensor_hash(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        return {"tensor_shape": list(value.shape), "dtype": str(value.dtype),
                "sha256": _tensor_hash(value)}
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError("Unsupported bank metadata type: " + type(value).__name__)


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def _source_hashes():
    package = Path(__file__).resolve().parent
    names = ["run_core.py", "data.py", "metrics.py", "binfree.py", "profiling.py", "state.py", "__init__.py",
             "adapters/ba.py", "adapters/clap.py", "adapters/la.py", "adapters/__init__.py"]
    return {name: file_sha256(package / name) for name in names}


def _private_generator(seed, method, role):
    derived = int(canonical_hash(["integration_MC_V1", int(seed), method, role])[:15], 16)
    return torch.Generator(device="cpu").manual_seed(derived), derived


def _center(adapter):
    return (adapter.text_features_unnorm_mean if adapter.method_id == "BA"
            else adapter.prototypes)


def _compare(left, right):
    maximum = float((left - right).abs().max())
    tolerance = {"absolute": 2e-5, "relative": 2e-4}
    return {"max_absolute_error": maximum,
            "within_tolerance": bool(torch.allclose(left, right, atol=2e-5, rtol=2e-4)),
            "tolerance": tolerance}


def _bind_limits(steps, test_limit, posterior_limit, mc_samples, methods):
    for name, value, maximum in [("steps", steps, 3), ("test_limit", test_limit, 16),
                                  ("posterior_limit", posterior_limit, 32),
                                  ("mc_samples", mc_samples, 1000)]:
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError("integration-only %s must be in [1,%d]" % (name, maximum))
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(ADAPTERS):
        raise ValueError("methods must be distinct selections from CLAP, BA and LA")


def run_integration(bank_path, output_dir, *, device="cuda", steps=3, test_limit=8,
                    posterior_limit=8, mc_samples=10, methods=("CLAP", "BA", "LA"),
                    batch_seed=21001, augmentation_seed=21002, mc_seed=21003):
    """Run bounded engineering checks; never a full-epoch/full-posterior result."""
    methods = list(methods)
    _bind_limits(steps, test_limit, posterior_limit, mc_samples, methods)
    bank_path, output_dir = Path(bank_path).resolve(), Path(output_dir).resolve()
    if not bank_path.is_file():
        raise FileNotFoundError(bank_path)
    permission_bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    require_execution('fit', diagnostic=True, metadata=permission_bank.get('metadata'), device=device)
    del permission_bank
    output_dir.mkdir(parents=True, exist_ok=False)
    selected_device = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    recorder = PhaseRecorder(selected_device)
    report = {"status": "running", "scope": SCOPE, "diagnostic_only": True,
              "formal_results": False, "research_training_started": False,
              "integration_updates_only": True, "device": str(selected_device),
              "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
              "TF32": False, "dtype": "float32", "methods": {}, "artifacts": {}}
    trajectories = {}
    try:
        report["source_hashes"] = _source_hashes()
        with recorder.phase("shared_bank_load_and_validate"):
            bank_sha = file_sha256(bank_path)
            bank = torch.load(bank_path, map_location="cpu", weights_only=True)
            info = validate_bank(bank)
            n, augmentations, dimension = bank["support_features"].shape
            if augmentations != 20:
                raise ValueError("This integration profile expects the complete 20-view support bank")
            test_count = min(test_limit, len(bank["test_labels"]))
            posterior_count = min(posterior_limit, n * augmentations)
            if not test_count:
                raise ValueError("At least one test row is required")
            support_rows = bank["manifest"]["support"]
            test_ids = [row["id"] for row in bank["manifest"]["test"][:test_count]]
        config = {"scope": SCOPE, "methods": methods, "steps": steps,
                  "maximum_batches_per_partial_epoch": 1, "batch_size": 256,
                  "nominal_total_epochs_for_KL_and_scheduler": 300,
                  "optimizer": {"name": "SGD", "lr": 0.1, "momentum": 0.9,
                                "weight_decay": 0.0},
                  "scheduler": {"name": "CosineAnnealingLR", "T_max": 300,
                                "warmup": 0, "one_scheduler_step_per_partial_epoch": True},
                  "postprocessing_temperature": 1.0, "BA_training_MC": 3,
                  "prediction_MC": mc_samples, "test_limit": test_limit,
                  "actual_test_rows": test_count, "posterior_limit": posterior_limit,
                  "actual_LA_posterior_rows": posterior_count,
                  "LA_posterior_scope": "explicit_prefix_subset_debug_never_full_posterior",
                  "bank_sha256": bank_sha,
                  "manifest_identity_hash": info["manifest_identity_hash"],
                  "batch_seed": int(batch_seed), "augmentation_seed": int(augmentation_seed),
                  "MC_seed": int(mc_seed), "MC_generator_device": "cpu",
                  "test_order": test_ids, "device": str(selected_device), "TF32": False}
        report["config"] = config
        report["config_sha256"] = canonical_hash(config)
        report["bank"] = {"path": str(bank_path), "sha256": bank_sha, "validation": info,
                          "metadata": _json_safe(bank["metadata"])}
        _write_json(output_dir / "config.json", config)
        _write_json(output_dir / "source_hashes.json", report["source_hashes"])
        _write_json(output_dir / "bank_identity.json", report["bank"])

        shared_stream = []
        for epoch in range(steps):
            plan = epoch_plan(n, augmentations, 256, epoch, batch_seed, augmentation_seed)
            executed = plan[0]
            rows = [{"image_index": i, "image_id": support_rows[i]["id"],
                     "label": int(support_rows[i]["label"]), "augmentation_id": a}
                    for i, a in executed]
            shared_stream.append({"epoch_zero_based": epoch, "partial_epoch": True,
                                  "planned_originals": n, "planned_batches": len(plan),
                                  "full_epoch_plan_hash": canonical_hash(plan),
                                  "executed_batch_index": 0, "executed_rows": rows,
                                  "executed_originals": len(rows)})
        report["shared_executed_batch_stream"] = shared_stream
        report["shared_executed_batch_stream_sha256"] = canonical_hash(shared_stream)
        _write_json(output_dir / "executed_batches.json", shared_stream)

        # The complete bank is used only for support-dependent initialization.
        # The posterior debug prefix is an independently declared subset.
        with recorder.phase("shared_tensor_transfer"):
            full_support = bank["support_features"].reshape(n * augmentations, dimension).to(selected_device)
            full_labels = bank["support_labels"].repeat_interleave(augmentations).to(selected_device)
            x_test = bank["test_features"][:test_count].to(selected_device)
            y_test = bank["test_labels"][:test_count].clone()
            prototypes = bank["text_prototypes"].to(selected_device)
            logit_scale = torch.as_tensor(bank["logit_scale"], dtype=prototypes.dtype,
                                          device=selected_device)

        for method in methods:
            method_dir = output_dir / method
            method_dir.mkdir()
            train_generator, train_seed = _private_generator(mc_seed, method, "training")
            prediction_generator, prediction_seed = _private_generator(mc_seed, method, "prediction")
            with recorder.phase(method + ".initialize_support_full_bank"):
                adapter = ADAPTERS[method](prototypes, logit_scale).to(selected_device)
                adapter.initialize_support(full_support, full_labels)
                trace = {"initial_center": _cpu(_center(adapter)),
                         "initial_alpha": _cpu(getattr(adapter, "alpha_constraint", None)),
                         "steps": []}
            optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1, momentum=0.9, weight_decay=0)
            parameters = parameter_inventory(adapter, optimizer)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300)
            for entry in shared_stream:
                epoch = entry["epoch_zero_based"]
                flat_indices = torch.tensor([row["image_index"] * augmentations + row["augmentation_id"]
                                             for row in entry["executed_rows"]],
                                            dtype=torch.long, device=selected_device)
                with recorder.phase(method + ".partial_epoch_%d_one_batch" % epoch):
                    optimizer.zero_grad(set_to_none=True)
                    losses = adapter.training_loss(full_support[flat_indices], full_labels[flat_indices],
                                                   epoch=epoch, total_epochs=300,
                                                   generator=train_generator)
                    if not isinstance(losses["loss"], torch.Tensor) or losses["loss"].ndim != 0:
                        raise ValueError("Adapter loss must be a scalar tensor")
                    if not torch.isfinite(losses["loss"]):
                        raise RuntimeError("Nonfinite integration loss")
                    losses["loss"].backward()
                    used_lr = float(optimizer.param_groups[0]["lr"])
                    optimizer.step()
                    scheduler.step()
                    with torch.no_grad():
                        center_probability = adapter.deterministic_proba(x_test).detach().cpu()
                    trace["steps"].append({"epoch_zero_based": epoch, "lr": used_lr,
                                           "losses": {key: float(value.detach().cpu())
                                                      for key, value in losses.items()},
                                           "center": _cpu(_center(adapter)),
                                           "center_probability": center_probability})
            center = _cpu(_center(adapter))
            center_hash = _tensor_hash(center)
            torch.save({"diagnostic_only": True, "method": method, "center": center,
                        "center_tensor_sha256": center_hash,
                        "alpha_constraint": _cpu(getattr(adapter, "alpha_constraint", None)),
                        "config_sha256": report["config_sha256"]}, method_dir / "center.pt")
            torch.save(trace, method_dir / "training_trace.pt")
            trajectories[method] = trace
            posterior_evidence = {"status": "not_applicable"}
            if method == "LA":
                posterior_rows = [{"flat_index": row, "image_index": row // augmentations,
                                   "image_id": support_rows[row // augmentations]["id"],
                                   "augmentation_id": row % augmentations,
                                   "label": int(full_labels[row])}
                                  for row in range(posterior_count)]
                with recorder.phase("LA.posterior_explicit_subset_debug"):
                    posterior = adapter.build_posterior(full_support[:posterior_count],
                                                         full_labels[:posterior_count], batch_size=4)
                posterior_evidence = {"status": "subset_debug_only",
                                      "full_augmented_rows": n * augmentations,
                                      "selected_rows": posterior_count,
                                      "selection": "deterministic_flat_N_A_prefix",
                                      "rows": posterior_rows,
                                      "scientific_full_posterior_claim_allowed": False}
                torch.save({"diagnostic_only": True, "posterior_scope": "subset_debug_only",
                            "center_tensor_sha256": center_hash, "evidence": posterior_evidence,
                            "posterior": _cpu(posterior)}, method_dir / "posterior_debug_subset.pt")
            elif method == "BA":
                recorder.status("BA.separate_posterior_construction", "integrated_into_fit",
                                "Variational mean/logstd learned during the three integration updates")
                posterior_evidence = {"status": "variational_parameters_at_diagnostic_checkpoint",
                                      "has_separate_posterior": False}
                torch.save({"diagnostic_only": True, "mean": center,
                            "logstd_per_class": _cpu(adapter.text_features_unnorm_logstd),
                            "center_tensor_sha256": center_hash}, method_dir / "posterior.pt")
            else:
                recorder.status("CLAP.posterior_construction", "not_applicable", "Deterministic method")
            with recorder.phase(method + ".subset_prediction"):
                with torch.no_grad():
                    probabilities = adapter.predict_proba(x_test, mc_samples=mc_samples,
                                                           generator=prediction_generator).detach().cpu()
            with recorder.phase(method + ".shared_diagnostic_metrics"):
                metrics = evaluate(probabilities.numpy(), y_test.numpy(), sample_ids=test_ids)
            with recorder.phase(method + ".inference_state_export_and_roundtrip_check"):
                storage = export_minimal(adapter, method_dir / "minimal_inference_state.pt")
                restored = load_minimal(method_dir / "minimal_inference_state.pt", selected_device)
                check_noise = torch.randn((3, info['C'], dimension),
                                          generator=torch.Generator().manual_seed(81241))
                expected = adapter.predict_proba(x_test[:1], mc_samples=3, noise=check_noise).detach()
                actual = restored.predict_proba(x_test[:1], mc_samples=3, noise=check_noise).detach()
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                storage['restored_prediction_max_abs_error'] = float((actual-expected).abs().max())
                storage['roundtrip_check_passed'] = True
                storage['posterior_is_diagnostic_subset'] = method == 'LA'
                del restored
            _write_json(method_dir / "metrics_diagnostic.json",
                        {"diagnostic_only": True, "scope": SCOPE, "metrics": metrics})
            torch.save({"diagnostic_only": True, "probabilities": probabilities,
                        "labels": y_test, "sample_ids": test_ids,
                        "center_tensor_sha256": center_hash}, method_dir / "probabilities.pt")
            torch.save({"diagnostic_only": True, "method": method,
                        "model_state_dict": _cpu(adapter.state_dict()),
                        "optimizer_state_dict": _cpu(optimizer.state_dict()),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "training_generator_state": train_generator.get_state(),
                        "prediction_generator_state": prediction_generator.get_state(),
                        "config_sha256": report["config_sha256"],
                        "bank_sha256": bank_sha, "center_tensor_sha256": center_hash},
                       method_dir / "checkpoint.pt")
            report["methods"][method] = {
                "diagnostic_only": True, "updates": steps, "partial_epochs": steps,
                "parameter_inventory": parameters, "storage": storage,
                "full_checkpoint_file_bytes": (method_dir / "checkpoint.pt").stat().st_size,
                "initialization_rows": n * augmentations,
                "executed_batch_stream_sha256": report["shared_executed_batch_stream_sha256"],
                "center_tensor_sha256": center_hash, "training_MC_seed": train_seed,
                "prediction_MC_seed": prediction_seed, "posterior": posterior_evidence,
                "metrics": metrics, "training_losses": [row["losses"] for row in trace["steps"]],
                "inference": "softmax_mean_logits" if method == "BA" else
                             "linearized_mean_softmax_subset_posterior" if method == "LA" else "deterministic",
            }
            if method == "LA":
                control_dir = output_dir / "LA_center"
                control_dir.mkdir()
                control_probability = trace["steps"][-1]["center_probability"]
                control_metrics = evaluate(control_probability.numpy(), y_test.numpy(), sample_ids=test_ids)
                torch.save({"diagnostic_only": True, "probabilities": control_probability,
                            "labels": y_test, "sample_ids": test_ids,
                            "center_tensor_sha256": center_hash,
                            "source_checkpoint": "LA/checkpoint.pt"}, control_dir / "probabilities.pt")
                _write_json(control_dir / "metrics_diagnostic.json",
                            {"diagnostic_only": True, "scope": SCOPE, "metrics": control_metrics})
                report["LA_deterministic_center"] = {
                    "source_checkpoint": "LA/checkpoint.pt", "same_center_tensor_sha256": center_hash,
                    "new_training_performed": False, "diagnostic_only": True, "metrics": control_metrics}
            del adapter, optimizer, scheduler

        if "CLAP" in trajectories and "LA" in trajectories:
            left, right = trajectories["CLAP"], trajectories["LA"]
            checks = {"initial_center": _compare(left["initial_center"], right["initial_center"]),
                      "initial_alpha": _compare(left["initial_alpha"], right["initial_alpha"]),
                      "steps": []}
            for a, b in zip(left["steps"], right["steps"]):
                checks["steps"].append({"epoch_zero_based": a["epoch_zero_based"],
                                         "center": _compare(a["center"], b["center"]),
                                         "center_probability": _compare(a["center_probability"],
                                                                         b["center_probability"])})
            acceptable = [checks["initial_center"]["within_tolerance"], checks["initial_alpha"]["within_tolerance"]]
            acceptable.extend(item[key]["within_tolerance"] for item in checks["steps"]
                              for key in ("center", "center_probability"))
            checks["status"] = "passed" if all(acceptable) else "failed"
            checks["bitwise_equality_required"] = False
            report["CLAP_LA_center_coupling"] = checks
            _write_json(output_dir / "CLAP_LA_center_comparison.json", checks)
            if not all(acceptable):
                raise AssertionError("CLAP/LA center coupling exceeded declared numerical tolerance")
        if _source_hashes() != report["source_hashes"]:
            raise RuntimeError("Source files changed during integration check")
        report["status"] = "passed_integration_only"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = type(exc).__name__ + ": " + str(exc)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["phases"] = recorder.records
        report["artifacts"] = {str(path.relative_to(output_dir)): file_sha256(path)
                               for path in output_dir.rglob("*") if path.is_file()
                               and path.name != "summary.json"}
        _write_json(output_dir / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--test-limit", type=int, default=8)
    parser.add_argument("--posterior-limit", type=int, default=8)
    parser.add_argument("--mc-samples", type=int, default=10)
    parser.add_argument("--method", "--methods", dest="methods", nargs="+",
                        choices=tuple(ADAPTERS), default=list(ADAPTERS))
    parser.add_argument("--batch-seed", type=int, default=21001)
    parser.add_argument("--augmentation-seed", type=int, default=21002)
    parser.add_argument("--mc-seed", type=int, default=21003)
    args = parser.parse_args()
    result = run_integration(args.bank, args.output, device=args.device, steps=args.steps,
                             test_limit=args.test_limit, posterior_limit=args.posterior_limit,
                             mc_samples=args.mc_samples, methods=args.methods,
                             batch_seed=args.batch_seed, augmentation_seed=args.augmentation_seed,
                             mc_seed=args.mc_seed)
    print(json.dumps({"status": result["status"], "scope": SCOPE,
                      "output": str(args.output), "research_training_started": False}))


if __name__ == "__main__":
    main()
