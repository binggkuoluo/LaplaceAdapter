"""Small exact-reference checks; no dataset training and no package installation.

Run on an independent staging directory:
python -m revision_benchmark_v3.check_la --reference frozen_reference.py --output result.json
"""
import argparse
import ast
import contextlib
import copy
import gc
import hashlib
import io
import json
import os
import tempfile
import time
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.functional import jacobian

from .adapters.la import LAAdapter


class QuietProgress:
    def __init__(self, iterable, **kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix(self, *args, **kwargs):
        pass

    def close(self):
        pass


def extract_method(tree, cls, name, namespace, strip_backend_toggles=False):
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
    original = next(node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name == name)
    method = copy.deepcopy(original)
    if strip_backend_toggles:
        # Source sets TF32=True and cudnn.benchmark=True. Exclude these two
        # process-wide performance toggles so both algorithms use float32/noTF32.
        method.body = [node for node in method.body if not (
            isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
            and ast.unparse(node.targets[0]) in (
                "torch.backends.cuda.matmul.allow_tf32", "torch.backends.cudnn.benchmark"))]
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(module, "<frozen_reference:%s.%s>" % (cls, name), "exec"), namespace)
    return namespace[name]


def compare(name, actual, expected, results, atol=2e-6, rtol=2e-5):
    actual, expected = actual.detach(), expected.detach()
    difference = float((actual - expected).abs().max().cpu())
    passed = bool(torch.allclose(actual, expected, atol=atol, rtol=rtol))
    results[name] = {"passed": passed, "max_abs_difference": difference,
                     "atol": atol, "rtol": rtol}
    if not passed:
        raise AssertionError("%s differs by %s" % (name, difference))


def build_reference(source, prototypes, scale):
    tree = ast.parse(source)
    namespace = {"torch": torch, "nn": nn, "F": F, "gc": gc, "jacobian": jacobian,
                 "tqdm": QuietProgress, "time": time, "np": np, "os": os,
                 "print_gpu_memory": lambda *a, **k: None,
                 "_compute_adaptive_ece": lambda *a, **k: (0.0, 0.0, None, None),
                 "compute_accuracy": lambda logits, labels: (
                     (logits.argmax(-1) == labels).float().mean() * 100,)}
    adapter = nn.Module()
    adapter.prototypes = nn.Parameter(prototypes.clone())
    adapter.base_text_features = prototypes.clone()
    adapter.device = prototypes.dtype
    adapter.apply_constraint = "l2"
    adapter.alpha_constraint = torch.zeros(len(prototypes), device=prototypes.device)
    adapter.prior_mu = prototypes.flatten().clone()
    adapter.prior_var = torch.full((prototypes.numel(),), .0001, device=prototypes.device)
    adapter.prototypes_map = None
    adapter.ggn_cov = None
    for name in ("zero_shot_constraint", "init_lagrangian_multipliers"):
        setattr(adapter, name, MethodType(extract_method(tree, "AdapterMethod", name, namespace), adapter))
    model = nn.Module()
    model.adapter = adapter
    # Preserve the original stored log scale and its exponentiation in forward.
    model.logit_scale = scale.log()
    for name in ("forward_lp", "forward_lp_with_proto", "forward_features", "compute_ggn_diag_covariance"):
        function = extract_method(tree, "CustomCLIP", name, namespace,
                                  strip_backend_toggles=name == "compute_ggn_diag_covariance")
        setattr(model, name, MethodType(function, model))
    trainer = SimpleNamespace(model=model)
    for name in ("forward_backward", "_sample_from_posterior_diag", "linearized_predict_batchwise_optimized"):
        function = extract_method(tree, "LaplaceBayesADAPTER", name, namespace)
        setattr(trainer, name, MethodType(function, trainer))
    return adapter, model, trainer


def run_dimension(source, dimension, device, real_bank=None):
    results = {}
    generator = torch.Generator(device="cpu").manual_seed(1042 + dimension)
    if real_bank is None:
        classes = 4
        prototypes = torch.randn(classes, dimension, generator=generator).to(device)
        # Preserve realistic raw CLIP text norms without normalizing prototypes.
        prototypes = prototypes * 0.15
        scale_log = torch.tensor(np.log(100.0), dtype=torch.float32, device=device)
        scale = scale_log.exp()
        support_labels = torch.arange(classes).repeat_interleave(20).to(device)
        support = torch.randn(classes * 20, dimension, generator=generator).to(device)
        support = support + prototypes[support_labels] * 0.7
    else:
        prototypes = real_bank["text_prototypes"].to(device=device, dtype=torch.float32)
        classes, dimension = prototypes.shape
        scale = torch.as_tensor(real_bank["logit_scale"], dtype=torch.float32, device=device)
        support = real_bank["support_features"].to(device=device, dtype=torch.float32)
        support_labels = real_bank["support_labels"].to(device=device, dtype=torch.long)
        if support.ndim == 3:
            original_count, augmentation_count, feature_dim = support.shape
            if len(support_labels) != original_count:
                raise ValueError("3D bank labels must identify original support images")
            support = support.reshape(original_count * augmentation_count, feature_dim)
            support_labels = support_labels.repeat_interleave(augmentation_count)
    adapter = LAAdapter(prototypes, scale).to(device)
    ref_adapter, ref_model, ref_trainer = build_reference(source, prototypes, scale)
    adapter.initialize_support(support, support_labels)
    with torch.no_grad():
        ref_adapter.init_lagrangian_multipliers(support_labels, ref_model.forward_lp(support))
    compare("support_alpha", adapter.alpha_constraint, ref_adapter.alpha_constraint, results)
    try:
        adapter.initialize_support(support, support_labels)
    except RuntimeError:
        results["alpha_once_guard"] = {"passed": True}
    else:
        raise AssertionError("support alpha was silently reinitialized")
    # Nonzero displacement exercises the actual L2 term and its gradient.
    displacement = .003 * torch.randn(classes, dimension, generator=generator).to(device)
    with torch.no_grad():
        adapter.prototypes.add_(displacement)
        ref_adapter.prototypes.add_(displacement)
    batch_indices = torch.cat([(support_labels == c).nonzero(as_tuple=True)[0][:2]
                               for c in range(min(4, classes))])
    xb, yb = support[batch_indices], support_labels[batch_indices]
    trainer_cfg = SimpleNamespace(TRAINER=SimpleNamespace(
        LaplaceBayesADAPTER=SimpleNamespace(PREC="fp32")), OUTPUT_DIR="")
    ref_trainer.cfg = trainer_cfg
    ref_trainer.device = device
    ref_trainer.features_test, ref_trainer.labels_test = xb, yb
    ref_trainer.batch_idx, ref_trainer.num_batches = 0, 2
    reference_optimizer = torch.optim.SGD(ref_model.parameters(), lr=.1, momentum=.9, weight_decay=0)
    captured = {}

    def backward_and_update(loss):
        reference_optimizer.zero_grad()
        captured["loss"] = loss.detach().clone()
        loss.backward()
        captured["gradient"] = ref_adapter.prototypes.grad.detach().clone()
        reference_optimizer.step()

    ref_trainer.model_backward_and_update = backward_and_update
    ref_regularizer = ref_adapter.zero_shot_constraint().detach().clone()
    own_optimizer = torch.optim.SGD(adapter.parameters(), lr=.1, momentum=.9, weight_decay=0)
    losses = adapter.training_loss(xb, yb, epoch=0, total_epochs=300)
    compare("regularizer", losses["regularizer"], ref_regularizer, results, atol=1e-8)
    own_optimizer.zero_grad()
    losses["loss"].backward()
    own_gradient = adapter.prototypes.grad.detach().clone()
    own_optimizer.step()
    ref_trainer.forward_backward(xb, yb)
    compare("loss", losses["loss"], captured["loss"], results)
    compare("gradient", own_gradient, captured["gradient"], results)
    compare("one_SGD_update", adapter.prototypes, ref_adapter.prototypes, results)
    compare("center_probability", adapter.deterministic_proba(xb),
            ref_model.forward_lp(xb).softmax(-1), results)
    # Source computes raw GGN as a CPU float32 sum; retain its real save payload.
    with tempfile.TemporaryDirectory(prefix="la_reference_", dir=".") as tmp:
        path = os.path.join(tmp, "ggn_reference.pt")
        ref_model.compute_ggn_diag_covariance(xb, yb, batch_size=3, save_path=path)
        payload = torch.load(path, map_location=device, weights_only=True)
        adapter.build_posterior(xb, yb, batch_size=3)
        compare("GGN_raw_sum_top3", adapter.ggn_diag.flatten(), payload["GGN_diag"], results,
                atol=2e-6, rtol=3e-5)
        compare("GGN_residual_gradient_sum", adapter.gradient_diag_sum.flatten(), payload["G_diag"],
                results, atol=2e-6, rtol=3e-5)
        compare("GGN_clip95", adapter.ggn_diag_clipped.flatten(),
                payload["GGN_diag"].clamp(max=torch.quantile(payload["GGN_diag"], .95)), results,
                atol=2e-6, rtol=3e-5)
        compare("posterior_variance", adapter.ggn_cov, payload["ggn_cov"], results,
                atol=2e-10, rtol=2e-5)
        compare("posterior_mean_unshifted", adapter.prototypes_map, adapter.prototypes,
                results, atol=0, rtol=0)
        before_raw = adapter.ggn_diag.clone()
        adapter.build_posterior(xb.repeat(2, 1), yb.repeat(2), batch_size=3)
        compare("augmentation_rows_are_summed", adapter.ggn_diag, before_raw * 2,
                results, atol=3e-6, rtol=3e-5)
        adapter.build_posterior(xb, yb, batch_size=3)
        if real_bank is None:
            test_features = support[torch.tensor([2, 22, 42], device=device)]
            test_labels = support_labels[torch.tensor([2, 22, 42], device=device)]
        else:
            test_features = real_bank["test_features"][:3].to(device=device, dtype=torch.float32)
            test_labels = real_bank["test_labels"][:3].to(device=device, dtype=torch.long)
        draws = 7
        noise = torch.randn(draws, classes, dimension, generator=generator).to(device)
        own_prediction = adapter.predict_proba(test_features, mc_samples=draws, noise=noise)
        ref_trainer.cfg.OUTPUT_DIR = tmp
        original_randn = torch.randn

        def supplied_randn(*shape, **kwargs):
            if tuple(shape) == (draws, classes * dimension):
                return noise.reshape(draws, classes * dimension).clone()
            return original_randn(*shape, **kwargs)

        with mock.patch("torch.randn", side_effect=supplied_randn):
            ref_trainer.linearized_predict_batchwise_optimized(
                test_features, test_labels, n_samples=draws, batch_size=2, T=1.0)
        saved = torch.load(os.path.join(tmp, "posterior_predictions.pt"),
                           map_location=device, weights_only=True)
        compare("linearized_probability_mean_same_draws", own_prediction,
                saved["probabilities"], results, atol=2e-6, rtol=3e-5)
        zero = torch.zeros_like(noise)
        compare("zero_noise_equals_deterministic_center",
                adapter.predict_proba(test_features, mc_samples=draws, noise=zero),
                adapter.deterministic_proba(test_features), results)
        state_path = os.path.join(tmp, "new_adapter_roundtrip.pt")
        torch.save(adapter.state_dict(), state_path)
        restored = LAAdapter(prototypes, scale).to(device)
        if restored.ggn_cov is not None:
            raise AssertionError("roundtrip fixture must start without posterior buffers")
        restored.load_state_dict(torch.load(state_path, map_location=device, weights_only=True), strict=True)
        compare("state_dict_dynamic_posterior_covariance", restored.ggn_cov, adapter.ggn_cov,
                results, atol=0, rtol=0)
        compare("state_dict_same_noise_prediction",
                restored.predict_proba(test_features, mc_samples=draws, noise=noise),
                own_prediction, results, atol=0, rtol=0)
        try:
            restored.initialize_support(support, support_labels)
        except RuntimeError:
            results["state_dict_support_ready_guard_restored"] = {"passed": True}
        else:
            raise AssertionError("loaded alpha was silently reinitialized")
        results["probability_normalization"] = {
            "passed": bool(torch.isfinite(own_prediction).all() and
                           (own_prediction.sum(-1) - 1).abs().max() < 2e-6),
            "max_abs_error": float((own_prediction.sum(-1) - 1).abs().max())}
    return {"dimension": dimension, "classes": classes, "support_bank_rows": len(support),
            "data_source": "synthetic" if real_bank is None else "shared_real_feature_bank",
            "posterior_check_rows": len(xb), "mc_samples": draws, "checks": results,
            "passed": all(value["passed"] for value in results.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bank", default=None)
    args = parser.parse_args()
    source_bytes = open(args.reference, "rb").read()
    source = source_bytes.decode("utf-8-sig")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA reference check requires an available GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    report = {"method": "LA", "device": str(device), "torch": torch.__version__,
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "dtype": "float32", "TF32": False,
              "reference_sha256": hashlib.sha256(source_bytes).hexdigest(),
              "reference": args.reference,
              "fixture_modifications": [
                  "AST extracts actual source methods without importing training environment",
                  "omits only two source process-wide backend performance toggles for no-TF32 parity",
                  "metric/console helpers stubbed; original metric algorithms are outside this check",
                  "supplied identical standard-normal noise intercepts original torch.randn call"],
              "implementation_overhead_differences": [
                  "new adapter omits original per-image CUDA empty_cache and Python gc.collect calls",
                  "new adapter omits original progress and console output and does not mutate global backend flags",
                  "future timing belongs to this new checked implementation, not historical runtime"],
              "research_experiment": False, "dataset_training": False,
              "frozen_settings": {"prior_precision": 10000, "jitter": 1e-6,
                                  "topk": 3, "GGN_clip_quantile": .95, "posterior_center_shift": False}}
    if args.bank:
        report["real_bank_path"] = args.bank
        bank_hash = hashlib.sha256()
        with open(args.bank, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                bank_hash.update(block)
        report["real_bank_sha256"] = bank_hash.hexdigest()
        report["real_bank_scope"] = "diagnostic_only_one_SGD_update_8_posterior_rows_3_test_images"
    with open(__file__, "rb") as stream:
        report["checker_sha256"] = hashlib.sha256(stream.read()).hexdigest()
    from .adapters import la as adapter_module
    with open(adapter_module.__file__, "rb") as stream:
        report["adapter_sha256"] = hashlib.sha256(stream.read()).hexdigest()
    transcript = io.StringIO()
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(transcript):
            report["dimensions"] = [run_dimension(source, dim, device) for dim in (512, 1024)]
            if args.bank:
                bank = torch.load(args.bank, map_location="cpu", weights_only=True)
                report["dimensions"].append(run_dimension(
                    source, bank["text_prototypes"].shape[1], device, real_bank=bank))
        report["passed"] = all(item["passed"] for item in report["dimensions"])
    except Exception as exc:
        report["passed"] = False
        report["error"] = repr(exc)
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report["reference_console"] = transcript.getvalue()
        with open(args.output, "w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(json.dumps({"passed": report["passed"], "output": args.output,
                          "elapsed_seconds": report["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
