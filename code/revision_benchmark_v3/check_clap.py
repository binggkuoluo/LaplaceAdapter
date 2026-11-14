"""Small CLAP equivalence check against functions loaded from official AST.

No encoder downloads, dataset construction, or research training is performed.
Each case makes one optimizer update only.  The reference objective is executed
by the official ADAPTER.forward_backward function, not a rewritten loss oracle.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


COMMIT = "dbdf4095b3d824546474c725539b9f4efff3ca0e"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_adapter(path):
    spec = importlib.util.spec_from_file_location("step1_clap_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CLAPAdapter


def load_official_reference(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    adapter = copy.deepcopy(classes["AdapterMethod"])
    nodes = [adapter]
    for class_name, method_name, new_name in [
        ("CustomCLIP", "forward_lp", "official_forward_lp"),
        ("ADAPTER", "forward_backward", "official_forward_backward"),
    ]:
        method = next(node for node in classes[class_name].body
                      if isinstance(node, ast.FunctionDef) and node.name == method_name)
        method = copy.deepcopy(method)
        method.name = new_name
        nodes.append(method)
    extracted = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))

    def compute_accuracy(logits, labels):
        # Official function uses this only for its returned diagnostic summary.
        return ((logits.argmax(-1) == labels).float().mean() * 100,)

    env = {"torch": torch, "nn": nn, "F": F, "np": np,
           "compute_accuracy": compute_accuracy}
    exec(compile(extracted, str(path), "exec"), env)
    return env


def compare(name, actual, expected, errors, atol=2e-6, rtol=3e-6):
    actual, expected = actual.detach(), expected.detach()
    difference = (actual - expected).abs()
    errors[name] = float(difference.max().item()) if difference.numel() else 0.0
    if not bool(torch.isfinite(actual).all()):
        raise AssertionError(name + ": nonfinite output")
    if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(name + f": max_abs={errors[name]:.9g}")


def run_case(adapter_cls, reference, d, profile, device, *, real_bank=None, chunk_size=4096):
    torch.manual_seed(20261029 + d)
    torch.cuda.manual_seed_all(20261029 + d)
    c, images_per_class, aug = 7, 2, 20
    if real_bank is None:
        prototypes = torch.randn(c, d, device=device)
        labels = torch.arange(c, device=device).repeat_interleave(images_per_class * aug)
        support = torch.randn(labels.shape[0], d, device=device)
        features = torch.randn(13, d, device=device)
        targets = torch.arange(13, device=device) % c
        log_scale = torch.tensor(4.0, device=device)
    else:
        prototypes = real_bank["text_prototypes"].to(device=device, dtype=torch.float32)
        c, d = prototypes.shape
        support = real_bank["features"].to(device=device, dtype=torch.float32)
        labels = real_bank["labels"].to(device=device, dtype=torch.long)
        features = real_bank.get("test_features", support[:min(13, support.shape[0])]).to(device=device, dtype=torch.float32)
        targets = real_bank.get("test_labels", labels[:features.shape[0]]).to(device=device, dtype=torch.long)
        log_scale = torch.as_tensor(real_bank["logit_scale"], device=device, dtype=torch.float32).log()
    scale = log_scale.exp()
    cfg = SimpleNamespace(TRAINER=SimpleNamespace(ADAPTER=SimpleNamespace(INIT="ZS", CONSTRAINT=profile, PREC="fp32")))
    clip_model = SimpleNamespace(dtype=torch.float32, logit_scale=log_scale.detach().clone())
    official = reference["AdapterMethod"](cfg, clip_model, prototypes.clone()).to(device)
    official.device = device
    ref_model = SimpleNamespace(adapter=official, logit_scale=log_scale)
    ref_model.forward_features = lambda x: reference["official_forward_lp"](ref_model, x)
    ours = adapter_cls(prototypes.clone(), scale, constraint_profile=profile,
                       support_chunk_size=chunk_size).to(device)
    errors = {}
    compare("initial_prototypes", ours.prototypes, official.prototypes, errors, 0, 0)
    compare("initial_base", ours.base_text_features, official.base_text_features, errors, 0, 0)
    initial_logits = ref_model.forward_features(support)
    if profile != "none":
        official.init_lagrangian_multipliers(labels.cpu(), initial_logits.detach().cpu())
    ours.initialize_support(support, labels)
    expected_alpha = official.alpha_constraint if profile != "none" else torch.zeros(c, device=device)
    compare("alpha", ours.alpha_constraint, expected_alpha, errors)
    compare("initial_logits", ours(features), ref_model.forward_features(features), errors)
    compare("initial_probability", ours.deterministic_proba(features), ref_model.forward_features(features).softmax(-1), errors)
    # Make the constraint and its gradient nontrivial; the initialized alpha stays fixed.
    delta = torch.randn_like(prototypes) * 0.02
    with torch.no_grad():
        ours.prototypes.add_(delta)
        official.prototypes.add_(delta)
    compare("perturbed_logits", ours(features), ref_model.forward_features(features), errors)
    reference_ce = F.cross_entropy(ref_model.forward_features(features), targets)
    reference_regularizer = official.zero_shot_constraint() if profile != "none" else reference_ce * 0
    result = ours.training_loss(features, targets, epoch=0, total_epochs=300)
    compare("ce", result["ce"], reference_ce, errors)
    compare("regularizer", result["regularizer"], reference_regularizer, errors)
    compare("loss", result["loss"], reference_ce + reference_regularizer, errors)
    if profile != "none" and not float(result["regularizer"].detach()) > 0:
        raise AssertionError("Constraint did not become nonzero after perturbation")
    alpha_before = ours.alpha_constraint.clone()
    official_optimizer = torch.optim.SGD([official.prototypes], lr=0.1, momentum=0.9, weight_decay=0)
    recorded = {}

    def reference_update(loss):
        recorded["loss"] = loss.detach().clone()
        official_optimizer.zero_grad()
        loss.backward()
        recorded["gradient"] = official.prototypes.grad.detach().clone()
        official_optimizer.step()

    trainer = SimpleNamespace(cfg=cfg, device=device, model=ref_model,
                              model_backward_and_update=reference_update,
                              features_test=features, labels_test=targets,
                              batch_idx=0, num_batches=2)
    reference["official_forward_backward"](trainer, features.detach(), targets)
    compare("official_forward_backward_loss", result["loss"], recorded["loss"], errors)
    optimizer = torch.optim.SGD([ours.prototypes], lr=0.1, momentum=0.9, weight_decay=0)
    optimizer.zero_grad()
    result["loss"].backward()
    compare("gradient", ours.prototypes.grad, recorded["gradient"], errors)
    optimizer.step()
    compare("one_sgd_step", ours.prototypes, official.prototypes, errors)
    compare("fixed_alpha_after_update", ours.alpha_constraint, alpha_before, errors, 0, 0)
    compare("post_step_probability", ours.predict_proba(features), ref_model.forward_features(features).softmax(-1), errors)
    restored = adapter_cls(prototypes.clone(), scale, constraint_profile=profile).to(device)
    restored.load_state_dict(ours.state_dict())
    compare("state_dict_probability", restored.predict_proba(features), ours.predict_proba(features), errors, 0, 0)
    compare("state_dict_regularizer", restored.zero_shot_constraint(), ours.zero_shot_constraint(), errors, 0, 0)
    generator = torch.Generator(device=device).manual_seed(700)
    state = generator.get_state().clone()
    expected = ours.deterministic_proba(features)
    compare("deterministic_mc_argument", ours.predict_proba(features, mc_samples=1000, generator=generator), expected, errors, 0, 0)
    if not torch.equal(state, generator.get_state()):
        raise AssertionError("Deterministic CLAP consumed MC generator state")
    # Check that accidental repeated support initialization is caught.
    try:
        ours.initialize_support(support, labels)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Repeated alpha initialization was silently permitted")
    torch.cuda.synchronize()
    return {"d": d, "classes": c, "support_rows": support.shape[0],
            "batch_rows": features.shape[0], "profile": profile,
            "support_chunk_size": chunk_size,
            "input_kind": "synthetic" if real_bank is None else "provided_real_feature_bank",
            "passed": True, "max_abs_errors": errors,
            "regularizer_nonzero_after_perturbation": float(result["regularizer"].detach()),
            "sgd_steps": 1, "mc_generator_unchanged": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-source", required=True)
    parser.add_argument("--adapter-source", default=str(Path(__file__).parent / "adapters" / "clap.py"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--real-bank", default=None)
    parser.add_argument("--real-only", action="store_true")
    args = parser.parse_args()
    if args.real_only and not args.real_bank:
        parser.error("--real-only requires --real-bank")
    if not torch.cuda.is_available():
        raise RuntimeError("This check requires the authorized CUDA machine")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    adapter_cls = load_adapter(args.adapter_source)
    reference = load_official_reference(args.reference_source)
    report = {"stage": "step1_CLAP_official_AST_equivalence",
              "official_commit": COMMIT,
              "reference_source": args.reference_source,
              "reference_sha256": sha256(args.reference_source),
              "adapter_sha256": sha256(args.adapter_source),
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "dtype": "float32",
              "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
              "cudnn_tf32": torch.backends.cudnn.allow_tf32,
              "reference_loading": "official AST class and functions; no top-level execution or downloads",
              "reference_functions": ["AdapterMethod", "CustomCLIP.forward_lp", "ADAPTER.forward_backward"],
              "auxiliary_accuracy_stub": "Used only for official function diagnostic summary, not the objective/gradient",
              "tolerance": {"atol": 2e-6, "rtol": 3e-6},
              "research_training_started": False, "cases": []}
    jobs = [] if args.real_only else [(d, profile, None, 4096) for d in (512, 1024)
                                     for profile in sorted(adapter_cls.constraint_profiles)]
    if not args.real_only:
        jobs.append((512, "l2", None, 37))
    if args.real_bank:
        bank = torch.load(args.real_bank, map_location="cpu", weights_only=True)
        if bank.get("schema") == "LA_SHARED_BANK_V1":
            x = bank["support_features"]
            if x.ndim != 3:
                raise ValueError("Shared support bank must be [N,A,d]")
            # All support classes/views are used for fixed alpha; only a small
            # predetermined first test batch is used for the one-step check.
            n, a, d = x.shape
            bank = {
                "features": x.reshape(n * a, d),
                "labels": bank["support_labels"].repeat_interleave(a),
                "text_prototypes": bank["text_prototypes"],
                "logit_scale": bank["logit_scale"],
                "test_features": bank["test_features"][:13],
                "test_labels": bank["test_labels"][:13],
            }
        jobs.append((bank["text_prototypes"].shape[1], "l2", bank, 4096))
        report["real_bank_path"] = args.real_bank
        report["real_bank_sha256"] = sha256(args.real_bank)
    else:
        report["real_bank_check"] = "not_requested; synthetic checks do not certify real-data manifests"
    for d, profile, bank, chunk in jobs:
        try:
            report["cases"].append(run_case(adapter_cls, reference, d, profile, "cuda:0", real_bank=bank, chunk_size=chunk))
        except Exception as exc:
            report["cases"].append({"d": d, "profile": profile, "support_chunk_size": chunk,
                                    "passed": False, "error": repr(exc), "traceback": traceback.format_exc()})
    report["all_passed"] = all(case["passed"] for case in report["cases"])
    report["max_cuda_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": report["all_passed"], "cases": len(report["cases"]), "output": str(output)}))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
