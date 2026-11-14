"""Offline LP++ equivalence checks; eleven steps, no research training.

The reference compiles the pinned author's actual helper AST and the actual
initialization/training-loop AST, injecting read-only state snapshots only.
"""
import argparse
import ast
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import platform
import types
import zipfile

import numpy as np
from scipy.linalg import eigh
import torch
from torch import nn
from torch.autograd import Variable
from torch.nn import functional as F

from revision_benchmark_v3.adapters.lpplusplus import LPPlusPlusAdapter


COMMIT = "f81054f995b060f8348d20e7306e15889b70c786"
ZIP_SHA256 = "d50c7242cb37a789e1a8a350c0247152ad89fad2cfad42dc45f4b3a8c8ed208b"
METHOD_SHA256 = "837e2b236b4eb2a47edf1bef28c46eac578f657ec8c9f40d3ed04bcb58ae1509"
UTILS_SHA256 = "e24cf27e07b4c02937d80318512421fd94da7f8451d9835031b7d5a19fc0e839"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clone_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: clone_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_state(item) for item in value]
    return copy.deepcopy(value)


def check_close(a, b, name, errors, *, atol=2e-6, rtol=2e-5):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    a, b = a.detach().cpu(), b.detach().cpu()
    errors[name] = float((a - b).abs().max()) if a.numel() else 0.0
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


def assert_cpu(value):
    if isinstance(value, torch.Tensor):
        assert value.device.type == "cpu"
    elif isinstance(value, dict):
        for item in value.values():
            assert_cpu(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            assert_cpu(item)


def load_official(archive):
    if sha256(archive) != ZIP_SHA256:
        raise ValueError("LP++ ZIP is not the pinned official archive")
    root = "FewShot-CLIP-Strong-Baseline-" + COMMIT + "/methods/"
    with zipfile.ZipFile(archive) as zipped:
        method_bytes = zipped.read(root + "linear_probe_p2.py")
        utils_bytes = zipped.read(root + "utils.py")
    assert hashlib.sha256(method_bytes).hexdigest() == METHOD_SHA256
    assert hashlib.sha256(utils_bytes).hexdigest() == UTILS_SHA256
    method_tree = ast.parse(method_bytes.decode(), root + "linear_probe_p2.py")
    utils_tree = ast.parse(utils_bytes.decode(), root + "utils.py")
    helper_names = {"get_one_hot", "compute_centroids_alpha", "compute_centroids"}
    helper_nodes = [node for node in utils_tree.body
                    if isinstance(node, ast.FunctionDef) and node.name in helper_names]
    formula_names = {"calculate_lr_alpha", "calculate_init_alpha", "calculate_lr_w"}
    formula_nodes = [node for node in method_tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in formula_names]
    klass = next(node for node in method_tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "LinearProbe_P2")
    forward = next(node for node in klass.body
                   if isinstance(node, ast.FunctionDef) and node.name == "forward")
    # Use the actual source from centroid initialization through the full loop,
    # including original optimizer.zero_grad and the alpha update conditional.
    source_nodes = [node for node in forward.body if 94 <= node.lineno <= 123]
    assert source_nodes[-1].lineno == 123 and isinstance(source_nodes[-1], ast.For)
    all_helpers = ast.Module(body=helper_nodes + formula_nodes, type_ignores=[])
    provenance = {
        "commit": COMMIT, "archive_sha256": ZIP_SHA256,
        "method_member": root + "linear_probe_p2.py", "method_sha256": METHOD_SHA256,
        "utils_member": root + "utils.py", "utils_sha256": UTILS_SHA256,
        "helper_source_lines": {node.name: [node.lineno, node.end_lineno]
                                 for node in helper_nodes + formula_nodes},
        "initialization_and_loop_lines": [94, source_nodes[-1].end_lineno],
        "unmodified_loop_ast_sha256": hashlib.sha256(ast.dump(source_nodes[-1]).encode()).hexdigest(),
        "reference_strategy": "Compile actual official helper functions and initialization/full-loop AST; inject read-only snapshots before loop and after each iteration.",
        "compatibility_changes": [
            "Author get_one_hot still executed; return 0/1 mask cast float16->float32 to match the common float32 feature contract.",
            "Features/text are supplied by the explicitly matched full augmented-bank recipe rather than the author's image loaders.",
            "The source loop's val/test computations execute but do not choose the benchmark checkpoint; only numerical states are inspected.",
        ],
    }
    return all_helpers, source_nodes, provenance


def run_reference(all_helpers, source_nodes, raw, labels, text, evaluation, seed):
    n, augmentations, dim = raw.shape
    features = raw.reshape(n * augmentations, dim)
    features = features / features.norm(dim=-1, keepdim=True)
    expanded_labels = labels.repeat_interleave(augmentations)
    normalized_text = text / text.norm(dim=-1, keepdim=True)
    eval_normalized = evaluation / evaluation.norm(dim=-1, keepdim=True)
    effective_shot = int(torch.bincount(labels)[0]) * augmentations
    snapshots = []
    namespace = {"torch": torch, "nn": nn, "F": F, "Variable": Variable,
                 "np": np, "eigh": eigh,
                 "features": features, "labels": expanded_labels,
                 "text_weights": normalized_text.t().contiguous(),
                 "val_features": eval_normalized,
                 "val_labels": labels[:len(evaluation)],
                 "test_features": eval_normalized,
                 "test_labels": labels[:len(evaluation)],
                 "self": types.SimpleNamespace(epoch=11, shot=effective_shot),
                 "model": types.SimpleNamespace(dtype=torch.float32)}
    exec(compile(all_helpers, "official_helpers_AST", "exec"), namespace)
    original_one_hot = namespace["get_one_hot"]

    def float32_mask(y, num_classes):
        return original_one_hot(y, num_classes).to(features.dtype)

    namespace["get_one_hot"] = float32_mask

    def capture():
        classifier, alpha = namespace["classifier"], namespace["alpha_vec"]
        step = len(snapshots)
        snapshot = {
            "step": step,
            "weight": classifier.weight.detach().clone(),
            "bias": classifier.bias.detach().clone(),
            "alpha": alpha.detach().clone(),
            "alpha_grad": None if alpha.grad is None else alpha.grad.detach().clone(),
            "lr_w": namespace["lr_temp"], "lr_alpha": namespace["self"].lr_alpha,
            "optimizer": clone_state(namespace["optimizer"].state_dict()),
        }
        if step:
            snapshot.update(loss=namespace["loss"].detach().clone(),
                            logits_before_update=namespace["logits"].detach().clone(),
                            eval_logits=namespace["logits_val"].detach().clone(),
                            classifier_grad=classifier.weight.grad.detach().clone(),
                            bias_grad=classifier.bias.grad.detach().clone())
        snapshots.append(snapshot)

    namespace["_capture"] = capture
    instrumented = copy.deepcopy(source_nodes)
    callback = ast.Expr(value=ast.Call(func=ast.Name(id="_capture", ctx=ast.Load()),
                                     args=[], keywords=[]))
    instrumented.insert(-1, copy.deepcopy(callback))
    instrumented[-1].body.append(copy.deepcopy(callback))
    module = ast.fix_missing_locations(ast.Module(body=instrumented, type_ignores=[]))
    # Original nn.Linear creates its CPU initializer before moving to CUDA.
    with torch.random.fork_rng(devices=[]), contextlib.redirect_stdout(io.StringIO()):
        torch.manual_seed(seed)
        exec(compile(module, "official_LPplusplus_initialization_and_loop_AST", "exec"), namespace)
    assert len(snapshots) == 12
    return snapshots


def compare_state(adapter, reference, label, errors):
    check_close(adapter.classifier.weight, reference["weight"], label + "_weight", errors)
    check_close(adapter.classifier.bias, reference["bias"], label + "_bias", errors)
    check_close(adapter.alpha_vec, reference["alpha"], label + "_alpha", errors)
    check_close(torch.tensor(adapter.lr_w, dtype=torch.float64),
                torch.tensor(reference["lr_w"], dtype=torch.float64),
                label + "_lr_w", errors, atol=0, rtol=0)
    check_close(adapter.lr_alpha, reference["lr_alpha"], label + "_lr_alpha", errors, atol=0, rtol=0)
    if reference["alpha_grad"] is not None:
        check_close(adapter.alpha_vec.grad, reference["alpha_grad"], label + "_alpha_grad", errors)
    actual_optimizer = adapter.optimizer.state_dict()
    assert actual_optimizer["param_groups"] == reference["optimizer"]["param_groups"]
    assert actual_optimizer["state"].keys() == reference["optimizer"]["state"].keys()
    for index, expected in reference["optimizer"]["state"].items():
        check_close(actual_optimizer["state"][index]["momentum_buffer"], expected["momentum_buffer"],
                    label + "_momentum_" + str(index), errors)


def exercise_case(all_helpers, source_nodes, raw, labels, text, evaluation, name):
    seed = 1037
    references = run_reference(all_helpers, source_nodes, raw, labels, text, evaluation, seed)
    adapter = LPPlusPlusAdapter(text, 100.0, initialization_seed=seed)
    adapter.initialize_bank(raw, labels)
    errors = {}
    compare_state(adapter, references[0], "init", errors)
    checkpoint9 = None
    for epoch in range(11):
        expected = references[epoch + 1]
        with torch.no_grad():
            actual_logits = adapter._logits_normalized(adapter._train_features)
        check_close(actual_logits, expected["logits_before_update"], "step%d_logits" % (epoch + 1), errors)
        result = adapter.native_step(epoch=epoch, total_epochs=300)
        assert result["image_rows"] == raw.shape[0] * raw.shape[1]
        assert result["original_images"] == len(labels)
        assert result["alpha_updated"] == ((epoch + 1) % 10 == 0)
        check_close(result["loss"], expected["loss"], "step%d_loss" % (epoch + 1), errors)
        compare_state(adapter, expected, "step%d" % (epoch + 1), errors)
        check_close(adapter.classifier.weight.grad, expected["classifier_grad"],
                    "step%d_weight_grad" % (epoch + 1), errors)
        check_close(adapter.classifier.bias.grad, expected["bias_grad"],
                    "step%d_bias_grad" % (epoch + 1), errors)
        check_close(adapter.deterministic_proba(evaluation), expected["eval_logits"].softmax(-1),
                    "step%d_proba" % (epoch + 1), errors)
        if epoch == 8:
            solver = adapter.get_solver_state()
            assert_cpu(solver)
            stream = io.BytesIO()
            torch.save({"model": adapter.state_dict(), "solver": solver}, stream)
            stream.seek(0)
            checkpoint9 = torch.load(stream, map_location="cpu", weights_only=True)
    # Recover at epoch9 immediately before the first alpha update; this checks
    # that state serialization includes nine epochs of alpha.grad accumulation.
    resumed = LPPlusPlusAdapter(text, 100.0, initialization_seed=seed)
    resumed.initialize_bank(raw, labels)
    resumed.load_state_dict(checkpoint9["model"])
    resumed.load_solver_state(checkpoint9["solver"])
    for epoch in (9, 10):
        resumed.native_step(epoch=epoch, total_epochs=300)
        compare_state(resumed, references[epoch + 1], "resume_step%d" % (epoch + 1), errors)
    check_close(resumed.deterministic_proba(evaluation), adapter.deterministic_proba(evaluation),
                "resume_final_proba", errors, atol=0, rtol=0)
    # Passing logit_scale is an API compatibility input, not LP++'s temperature.
    with torch.no_grad():
        before = resumed.deterministic_proba(evaluation)
        resumed.clip_logit_scale_metadata_only.fill_(13.0)
        check_close(before, resumed.deterministic_proba(evaluation), "scale_metadata_only", errors,
                    atol=0, rtol=0)
    alpha10_delta = float((references[10]["alpha"] - references[9]["alpha"]).abs().max())
    alpha11_delta = float((references[11]["alpha"] - references[10]["alpha"]).abs().max())
    assert alpha10_delta > 0 and alpha11_delta == 0
    return {"case": name, "passed": True, "input": adapter.input_info,
            "native_epochs_executed": 11, "resumed_epochs_executed": 2,
            "reference_epochs_executed": 11, "errors_max_absolute": errors,
            "largest_absolute_error": max(errors.values()),
            "alpha_update_10_delta": alpha10_delta, "alpha_update_11_delta": alpha11_delta,
            "alpha_grad_cumulative_preserved": True,
            "checkpoint_cpu_solver_export_weights_only_load": True,
            "final_loss_diagnostic": float(result["loss"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--expected-bank-sha256")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite a previous check result")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Official unchanged .cuda() reference needs the assigned CUDA host")
    torch.cuda.set_device(0 if device.index is None else device.index)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    helpers, loop, provenance = load_official(args.official_zip)
    results = []
    for dimension in (512, 1024):
        generator = torch.Generator(device="cpu").manual_seed(9900 + dimension)
        raw = torch.randn(8, 20, dimension, generator=generator).to(device)
        labels = (torch.arange(8, device=device) % 4).long()
        text = torch.randn(4, dimension, generator=generator).to(device)
        evaluation = torch.randn(6, dimension, generator=generator).to(device)
        # Reference val_labels length only needs matching size; it is read-only.
        results.append(exercise_case(helpers, loop, raw, labels, text, evaluation,
                                     "synthetic_d%d" % dimension))
    bank_info = None
    if args.bank:
        bank_hash = sha256(args.bank)
        if args.expected_bank_sha256 and bank_hash != args.expected_bank_sha256:
            raise ValueError("Shared bank hash mismatch")
        bank = torch.load(args.bank, map_location="cpu", weights_only=True)
        if bank.get("schema") != "LA_SHARED_BANK_V1":
            raise ValueError("Unexpected shared bank schema")
        bank_info = {"path": str(args.bank), "sha256": bank_hash,
                     "manifest_identity_hash": bank["manifest"]["identity_hash"]}
        results.append(exercise_case(helpers, loop, bank["support_features"].to(device),
                                     bank["support_labels"].to(device),
                                     bank["text_prototypes"].to(device),
                                     bank["test_features"][:8].to(device), "real_caltech_bank"))
    result = {"schema": "LPPLUSPLUS_PHASE2_EQUIVALENCE_V1", "passed": True,
              "scope": "Small numerical engineering check, not formal training or accuracy evidence",
              "official_reference": provenance,
              "adapter_sha256": sha256(Path(__file__).parent / "adapters" / "lpplusplus.py"),
              "checker_sha256": sha256(Path(__file__)), "shared_bank": bank_info,
              "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                          "cuda": torch.version.cuda, "device": str(device),
                          "gpu": torch.cuda.get_device_name(device), "float32": True,
                          "tf32": False, "threads": torch.get_num_threads()},
              "cases": results,
              "preserved_author_behavior": ["centroid initialization is a sum",
                  "classifier-only SGD momentum .9; native Gram-derived lr_w",
                  "data-derived alpha initialization and lr_alpha",
                  "alpha updates only at epochs10,20,...",
                  "alpha.grad accumulates over all previous steps and is never cleared",
                  "visual biased linear logits + alpha_vec * text logits; no CLIP scale multiplier"],
              "matched_recipe_differences": ["Full shared N*A bank, per-view L2 in float32",
                  "effective_shot=A*original_shot; explicit C; fixed final checkpoint policy"],
              "formal_training_started": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"passed": True, "output": str(args.output),
                      "cases": [{"case": row["case"], "largest_absolute_error": row["largest_absolute_error"]}
                                for row in results]}))


if __name__ == "__main__":
    main()
