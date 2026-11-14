"""TipA/TipA-f fixed-source AST equivalence checks, with no formal training."""
import argparse
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
import tempfile
import time
import zipfile
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .adapters.tip import TipAAdapter, TipAFAdapter, OFFICIAL_ALPHA, OFFICIAL_COMMIT


def extract_function(source, name, namespace):
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(function)],
                                                     type_ignores=[])),
                 "<official_TipAdapter:%s>" % name, "exec"), namespace)
    return namespace[name]


def extract_training_batch(source, namespace):
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "run_tip_adapter_F")
    outer = next(node for node in function.body if isinstance(node, ast.For))
    inner = next(node for node in outer.body if isinstance(node, ast.For))
    selected = []
    recording = False
    for node in inner.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "affinity":
                recording = True
            if recording:
                selected.append(copy.deepcopy(node))
            if name == "loss":
                break
    if len(selected) != 5:
        raise AssertionError("official training-forward/loss AST block changed")
    args = [ast.arg(arg=x) for x in (
        "adapter", "image_features", "cache_values", "clip_weights", "beta", "alpha")]
    result = ast.FunctionDef(name="official_tipaf_batch",
        args=ast.arguments(posonlyargs=[], args=args, kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=selected + [ast.Return(value=ast.Tuple(elts=[ast.Name(id="tip_logits", ctx=ast.Load()),
            ast.Name(id="loss", ctx=ast.Load())], ctx=ast.Load()))], decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[result], type_ignores=[])),
                 "<official_TipAdapter:training_batch_AST>", "exec"), namespace)
    return namespace["official_tipaf_batch"]


def compare(name, actual, expected, checks, atol=3e-6, rtol=3e-5):
    a, b = actual.detach().float(), expected.detach().float()
    difference = float((a - b).abs().max())
    passed = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    checks[name] = {"passed": passed, "max_abs_difference": difference,
                    "atol": atol, "rtol": rtol}
    if not passed:
        raise AssertionError("%s differs by %s" % (name, difference))


class ViewLoader:
    def __init__(self, bank, labels):
        self.bank, self.labels, self.view = bank, labels, 0

    def __iter__(self):
        view = self.view
        self.view += 1
        yield self.bank[:, view].contiguous().clone(), self.labels.clone()


def case(official_cache, official_tip, official_batch, namespace, dim, device, real_bank=None):
    checks = {}
    rng = torch.Generator(device="cpu").manual_seed(2131 + dim)
    if real_bank is None:
        classes, originals, views = 4, 8, 20
        bank = torch.randn(originals, views, dim, generator=rng).to(device)
        # Unequal view norms detect the raw-mean vs unit-view-mean distinction.
        bank = bank * torch.linspace(.2, 2.5, views, device=device).view(1, views, 1)
        labels = torch.arange(classes, device=device).repeat_interleave(2)
        text = torch.randn(classes, dim, generator=rng).to(device)
        features = torch.randn(7, dim, generator=rng).to(device)
        targets = torch.arange(7, device=device) % classes
        scale = torch.tensor(100.0, device=device)
    else:
        bank = real_bank["support_features"].to(device)
        labels = real_bank["support_labels"].to(device)
        text = real_bank["text_prototypes"].to(device)
        features = real_bank["test_features"][:7].to(device)
        targets = real_bank["test_labels"][:7].to(device)
        scale = torch.as_tensor(real_bank["logit_scale"], device=device, dtype=torch.float32)
        originals, views, dim = bank.shape
        classes = text.shape[0]
    cfg = {"load_cache": False, "augment_epoch": views, "shots": 1,
           "init_beta": 1.0, "init_alpha": 3.0}
    original_scale = float(scale)
    # The released script hardcodes 100. The supplied shared RN50 bank uses
    # the same scale. A non-100 shared scale is an explicitly disclosed input
    # adaptation: rescale only the reference's classifier weights by scale/100.
    text_weights = (text / text.norm(dim=-1, keepdim=True)).t()
    reference_text_weights = text_weights * (scale / 100.0)
    normalized = features / features.norm(dim=-1, keepdim=True)
    fake_clip = SimpleNamespace(encode_image=lambda images: images, dtype=torch.float32)
    with tempfile.TemporaryDirectory(prefix="tip_reference_", dir=".") as tmp:
        cfg["cache_dir"] = tmp
        keys, values = official_cache(cfg, fake_clip, ViewLoader(bank, labels))
        values = values.float()  # shared float32 policy, one-hot 0/1 is exact
        tip = TipAAdapter(text, scale, dataset="caltech101").to(device)
        tip.initialize_bank(bank, labels)
        compare("official_raw_mean_normalized_cache_keys", tip.cache_keys, keys, checks,
                atol=0, rtol=0)
        compare("official_onehot_values", tip.cache_values, values, checks, atol=0, rtol=0)
        captured_logits = []
        namespace["cls_acc"] = lambda output, target, **kw: (
            captured_logits.append(output.detach().clone()) or
            float((output.argmax(-1) == target).float().mean() * 100))
        namespace["search_hp"] = lambda cfg, *a, **kw: (cfg["init_beta"], cfg["init_alpha"])
        official_tip(cfg, keys, values, normalized, targets, normalized, targets, reference_text_weights)
        compare("official_TipA_logits_no_search", tip(features), captured_logits[-1], checks,
                atol=1e-5, rtol=3e-5)
        compare("official_TipA_probability", tip.predict_proba(features),
                captured_logits[-1].softmax(-1), checks)
        try:
            tip.training_loss(features, targets, epoch=0, total_epochs=300)
        except RuntimeError:
            checks["TipA_rejects_training"] = {"passed": True}
        else:
            raise AssertionError("training-free TipA accepted training_loss")
        fine = TipAFAdapter(text, scale, dataset="caltech101").to(device)
        fine.initialize_bank(bank, labels)
        original_layer = nn.Linear(dim, originals, bias=False, device=device)
        original_layer.weight = nn.Parameter(keys.t().clone())
        # Nonzero displacement exercises the official unconstrained learned
        # keys. Do not L2-renormalize keys after the optimizer update.
        displacement = .002 * torch.randn(originals, dim, generator=rng).to(device)
        with torch.no_grad():
            fine.cache_weights.add_(displacement)
            original_layer.weight.add_(displacement)
        logits, loss = official_batch(original_layer, normalized, values, reference_text_weights,
                                     cfg["init_beta"], cfg["init_alpha"])
        ours = fine.training_loss(features, targets, epoch=0, total_epochs=300)
        compare("official_TipAF_logits", fine(features), logits, checks, atol=1e-5)
        compare("official_TipAF_loss", ours["loss"], loss, checks)
        own_opt = torch.optim.SGD(fine.parameters(), lr=.1, momentum=.9, weight_decay=0)
        ref_opt = torch.optim.SGD(original_layer.parameters(), lr=.1, momentum=.9, weight_decay=0)
        own_opt.zero_grad(); ref_opt.zero_grad()
        ours["loss"].backward(); loss.backward()
        compare("official_TipAF_gradient", fine.cache_weights.grad, original_layer.weight.grad, checks)
        own_opt.step(); ref_opt.step()
        compare("matched_SGD_one_step", fine.cache_weights, original_layer.weight, checks)
        reference_post, _ = official_batch(original_layer, normalized, values,
                                          reference_text_weights, 1.0, 3.0)
        compare("post_update_prediction", fine.predict_proba(features), reference_post.softmax(-1), checks)
        flat = TipAAdapter(text, scale, dataset="caltech101").to(device)
        flat.initialize_support(bank.reshape(-1, dim), labels.repeat_interleave(views),
                                n_originals=originals, augmentations=views)
        compare("explicit_flat_original_major_conversion", flat.cache_keys, tip.cache_keys,
                checks, atol=0, rtol=0)
        for name, model, cls in (("TipA", tip, TipAAdapter), ("TipA-f", fine, TipAFAdapter)):
            path = os.path.join(tmp, name + "_state.pt")
            torch.save(model.state_dict(), path)
            restored = cls(text, scale, dataset="caltech101").to(device)
            restored.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
            compare(name + "_state_roundtrip", restored.predict_proba(features),
                    model.predict_proba(features), checks, atol=0, rtol=0)
            try:
                restored.initialize_bank(bank, labels)
            except RuntimeError:
                checks[name + "_loaded_cache_ready_guard"] = {"passed": True}
            else:
                raise AssertionError("loaded cache was overwritten")
    return {"dimension": dim, "classes": classes, "originals": originals,
            "augmentations": views, "test_diagnostic_rows": len(features),
            "scale": original_scale, "alpha": 3.0, "beta": 1.0,
            "source": "synthetic" if real_bank is None else "shared_Caltech101_RN50_bank",
            "checks": checks, "passed": all(x["passed"] for x in checks.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-zip", required=True)
    parser.add_argument("--bank", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with zipfile.ZipFile(args.reference_zip) as z:
        if z.comment.decode() != OFFICIAL_COMMIT:
            raise RuntimeError("Tip official ZIP commit mismatch")
        prefix = next(n for n in z.namelist() if n.endswith("/main.py"))[:-len("main.py")]
        main_source = z.read(prefix + "main.py").decode()
        utils_source = z.read(prefix + "utils.py").decode()
    namespace = {"torch": torch, "nn": nn, "F": F, "tqdm": lambda it, **kw: it}
    official_cache = extract_function(utils_source, "build_cache_model", namespace)
    official_tip = extract_function(main_source, "run_tip_adapter", namespace)
    official_batch = extract_training_batch(main_source, namespace)
    # target is the free variable used by the original training batch AST.
    original_batch = official_batch
    def batch_with_target(adapter, features, values, text, beta, alpha):
        namespace["target"] = batch_with_target.targets
        return original_batch(adapter, features, values, text, beta, alpha)
    # Set target directly just before the extracted original F.cross_entropy.
    # Each case always uses arange(7)%C synthetically, real labels when supplied.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    report = {"phase": "phase2_tip_engineering", "commit": OFFICIAL_COMMIT,
              "device": str(device), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
              "dtype": "float32", "TF32": False, "research_experiment": False,
              "native_recipe_was_not_run": True,
              "reference_adaptations": ["AST extracts actual official cache and TipA function plus TipAF forward/CE statements",
                  "identity feature encoder replaces image encoding using already extracted raw common bank",
                  "onehot cache values converted from official half to shared float32, with exact 0/1 values",
                  "hyperparameter search stub returns fixed official init_alpha/init_beta without looking at accuracy",
                  "shared classifier text input replaces native per-template encoder; shared logit scale recorded",
                  "SGD one-step is a matched optimizer diagnostic, not native AdamW training"]}
    logs, started = io.StringIO(), time.perf_counter()
    try:
        with contextlib.redirect_stdout(logs):
            report["cases"] = []
            for dim in (512, 1024):
                batch_with_target.targets = torch.arange(7, device=device) % 4
                report["cases"].append(case(official_cache, official_tip, batch_with_target,
                                            namespace, dim, device))
            if args.bank:
                bank = torch.load(args.bank, map_location="cpu", weights_only=True)
                batch_with_target.targets = bank["test_labels"][:7].to(device)
                report["cases"].append(case(official_cache, official_tip, batch_with_target,
                    namespace, bank["text_prototypes"].shape[-1], device, real_bank=bank))
                with open(args.bank, "rb") as f:
                    report["bank_sha256"] = hashlib.sha256(f.read()).hexdigest()
        report["passed"] = all(c["passed"] for c in report["cases"])
    except Exception as exc:
        report["passed"] = False
        report["error"] = repr(exc)
        raise
    finally:
        from .adapters import tip
        for key, path in (("adapter", tip.__file__), ("checker", __file__), ("archive", args.reference_zip)):
            with open(path, "rb") as f:
                report[key + "_sha256"] = hashlib.sha256(f.read()).hexdigest()
        report["elapsed_seconds"] = time.perf_counter() - started
        report["reference_console"] = logs.getvalue()
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(json.dumps({"passed": report["passed"], "output": args.output}))


if __name__ == "__main__":
    main()
