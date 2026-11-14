"""Bounded official-AST forward/loss/gradient/one-update checks of three heads."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ast_env(path, class_names=(), functions=(), methods=()):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    nodes = [copy.deepcopy(classes[name]) for name in class_names]
    nodes += [copy.deepcopy(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
    for cls, method, alias in methods:
        node = copy.deepcopy(next(n for n in classes[cls].body if isinstance(n, ast.FunctionDef) and n.name == method))
        node.name = alias
        nodes.append(node)
    env = {"torch": torch, "nn": nn, "F": F, "np": np,
           "deepcopy": copy.deepcopy, "EVAL_FREQ": 100,
           "AVAI_HEADS": ["linear", "adapter"], "tqdm": lambda x: x,
           "compute_accuracy": lambda x, y: (((x.argmax(-1) == y).float().mean()*100),),
           "validate": lambda *args, **kwargs: 0.0}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec"), env)
    return env


class TextPass(nn.Module):
    def forward(self, text, eot_indices):
        return text


class TextDataset:
    def __init__(self, prototypes):
        self.prototypes = prototypes.cpu()
        self.label_tensor = torch.arange(len(prototypes))

    def __iter__(self):
        return iter((row, torch.tensor(i), torch.tensor(0)) for i, row in enumerate(self.prototypes))


def close(name, actual, expected, errors):
    actual, expected = actual.detach(), expected.detach()
    errors[name] = float((actual-expected).abs().max())
    if not torch.allclose(actual, expected, atol=2e-6, rtol=3e-6):
        raise AssertionError(name + ": max_abs=" + str(errors[name]))


def case(module, refs, method, d, bank=None):
    rng = torch.Generator(device="cpu").manual_seed(184 + d)
    if bank is None:
        c = 7
        base = torch.randn(c, d, generator=rng).cuda()
        x = torch.randn(13, d, generator=rng).cuda()
        y = (torch.arange(13) % c).cuda()
        support, support_y = x, y
        log_scale = torch.tensor(4.0, device="cuda")
    else:
        base = bank["text_prototypes"].cuda()
        c, d = base.shape
        x, y = bank["test_features"][:13].cuda(), bank["test_labels"][:13].cuda()
        support = bank["support_features"].flatten(0, 1).cuda()
        support_y = bank["support_labels"].repeat_interleave(bank["support_features"].shape[1]).cuda()
        log_scale = torch.as_tensor(bank["logit_scale"], device="cuda").log()
    scale = log_scale.exp()
    init_seed, text_seed = 70091, 70092
    recorded, errors = {}, {}
    if method == "LP":
        env = refs["clap"]
        cfg = NS(TRAINER=NS(ADAPTER=NS(INIT="RANDOM", CONSTRAINT="none", PREC="fp32")))
        torch.manual_seed(init_seed)
        ref_adapter = env["AdapterMethod"](cfg, NS(dtype=torch.float32, logit_scale=log_scale), base.clone()).cuda()
        model = NS(adapter=ref_adapter, logit_scale=log_scale)
        forward = lambda z: env["official_forward_lp"](model, z)
        model.forward_features = forward
        ours = module.LPAdapter(base, scale, initialization_seed=init_seed).cuda()
        ref_parameter, parameter = ref_adapter.prototypes, ours.prototypes
        official_step = env["official_forward_backward"]
    elif method == "TaskRes_regular":
        env = refs["taskres"]
        cfg = NS(TRAINER=NS(TaskRes=NS(RESIDUAL_SCALE=0.5, PREC="fp32")))
        learner = env["TaskResLearner"](cfg, [str(i) for i in range(c)], NS(dtype=torch.float32), base.clone()).cuda()
        model = env["CustomCLIP"].__new__(env["CustomCLIP"])
        nn.Module.__init__(model)
        model.image_encoder, model.prompt_learner = nn.Identity(), learner
        model.logit_scale, model.dtype = log_scale, torch.float32
        forward = model
        ours = module.TaskResAdapter(base, scale).cuda()
        ref_parameter, parameter = learner.text_feature_residuals, ours.text_feature_residuals
        official_step = env["official_forward_backward"]
        close("raw_fixed_base", ours.base_text_features, learner.base_text_features, errors)
        close("initial_effective_weight", ours.prototypes, learner(), errors)
    else:
        head_env = refs["cross_head"]
        head, _, _ = head_env["make_classifier_head"]("linear", "ViT-B/16" if d == 512 else "RN50",
                                                     "zeroshot", TextDataset(base), TextPass())
        model = refs["cross_logit"]["LogitHead"](head, logit_scale=float(log_scale)).cuda()
        # Retain exactly the exp(log-scale) produced by the official constructor.
        scale = model.logit_scale.exp().reshape(())
        ours = module.CrossModalAdapter(base, scale, text_seed=text_seed).cuda()
        forward = model
        ref_parameter, parameter = head.weight, ours.prototypes
    ours.initialize_support(support, support_y)
    close("initial_parameter", parameter, ref_parameter, errors)
    close("initial_logits", ours(x), forward(x), errors)
    # Nonzero perturbation tests the effective parameterization beyond initialization.
    delta = torch.randn(parameter.shape, generator=rng).to(parameter) * 0.01
    with torch.no_grad():
        parameter.add_(delta)
        ref_parameter.add_(delta)
    close("perturbed_logits", ours(x), forward(x), errors)
    losses = ours.training_loss(x, y, epoch=0, total_epochs=300)

    class RecordingSGD(torch.optim.SGD):
        def step(self, closure=None):
            recorded["gradient"] = ref_parameter.grad.detach().clone()
            return super().step(closure)

    optimizer_ref = RecordingSGD([ref_parameter], lr=0.1, momentum=0.9, weight_decay=0)
    if method == "CrossModal":
        indices = ours.last_text_indices.to(base.device)
        tx, ty = base[indices], indices

        class Criterion(nn.Module):
            def forward(self, logits, targets):
                loss = F.cross_entropy(logits, targets)
                recorded["loss"] = loss.detach().clone()
                return loss

        refs["cross_train"]["train"](
            model, nn.Identity().cuda(), TextPass().cuda(), [(x, y)], [],
            [(tx, ty, torch.zeros(len(tx), device="cuda", dtype=torch.long))],
            optimizer_ref, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_ref, 300),
            Criterion(), 1, eval_freq=100, device="cuda")
        usage = ours.last_training_usage
        if usage["image_rows"] != len(x) or usage["text_rows"] != len(x) or usage["total_rows"] != 2*len(x):
            raise AssertionError("CrossModal modality counts are not B+B")
    else:
        def update(loss):
            recorded["loss"] = loss.detach().clone()
            optimizer_ref.zero_grad()
            loss.backward()
            optimizer_ref.step()

        trainer = NS(cfg=cfg, device="cuda", model=model, model_backward_and_update=update,
                     features_test=x, labels_test=y, batch_idx=0, num_batches=2,
                     parse_batch_train=lambda batch: batch)
        if method == "LP":
            official_step(trainer, x, y)
        else:
            official_step(trainer, (x, y))
    close("loss", losses["loss"], recorded["loss"], errors)
    optimizer = torch.optim.SGD(ours.parameters(), lr=0.1, momentum=0.9, weight_decay=0)
    optimizer.zero_grad()
    losses["loss"].backward()
    close("gradient", parameter.grad, recorded["gradient"], errors)
    optimizer.step()
    close("one_SGD_parameter", parameter, ref_parameter, errors)
    close("post_step_probability", ours.predict_proba(x), forward(x).softmax(-1), errors)
    cls = {"LP": module.LPAdapter, "TaskRes_regular": module.TaskResAdapter, "CrossModal": module.CrossModalAdapter}[method]
    cfg_kwargs = {"initialization_seed": init_seed} if method == "LP" else {"text_seed": text_seed} if method == "CrossModal" else {}
    restored = cls(base, scale, **cfg_kwargs).cuda()
    restored.load_state_dict(copy.deepcopy(ours.state_dict()))
    close("state_dict_probability", restored.predict_proba(x), ours.predict_proba(x), errors)
    if method == "CrossModal":
        a = ours.training_loss(x, y, epoch=1, total_epochs=300)
        b = restored.training_loss(x, y, epoch=1, total_epochs=300)
        close("restored_next_text_batch_loss", a["loss"], b["loss"], errors)
        if not torch.equal(ours.last_text_indices, restored.last_text_indices):
            raise AssertionError("Restored private text generator changed the next text batch")
    gen = torch.Generator(device="cpu").manual_seed(10)
    state = gen.get_state().clone()
    close("deterministic_MC_argument", ours.predict_proba(x, mc_samples=1000, generator=gen), ours.deterministic_proba(x), errors)
    if not torch.equal(state, gen.get_state()):
        raise AssertionError("Deterministic prediction consumed MC generator")
    return {"method": method, "variant": ours.variant_label, "d": d, "C": c,
            "input": "synthetic" if bank is None else "shared_real_Caltech_bank",
            "support_rows": len(support), "image_batch_rows": len(x), "passed": True,
            "optimizer_steps": 1, "max_absolute_errors": errors,
            "actual_text_rows_per_training_call": len(x) if method == "CrossModal" else 0,
            "state_dict_and_private_RNG_roundtrip": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--clap-source", required=True)
    parser.add_argument("--taskres-source", required=True)
    parser.add_argument("--cross-head", required=True)
    parser.add_argument("--cross-logit", required=True)
    parser.add_argument("--cross-train", required=True)
    parser.add_argument("--real-bank", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    spec = importlib.util.spec_from_file_location("phase2_linear_adapter", args.adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    refs = {
        "clap": ast_env(args.clap_source, ("AdapterMethod",), methods=(("CustomCLIP", "forward_lp", "official_forward_lp"), ("ADAPTER", "forward_backward", "official_forward_backward"))),
        "taskres": ast_env(args.taskres_source, ("TaskResLearner", "CustomCLIP"), methods=(("TaskRes", "forward_backward", "official_forward_backward"),)),
        "cross_head": ast_env(args.cross_head, functions=("get_text_dataset_per_class", "get_zero_shot_weights", "make_classifier_head")),
        "cross_logit": ast_env(args.cross_logit, ("LogitHead",)),
        "cross_train": ast_env(args.cross_train, functions=("train",)),
    }
    bank = torch.load(args.real_bank, map_location="cpu", weights_only=True)
    report = {"scope": "phase2_linear_official_AST_core_only_not_research_results",
              "torch": torch.__version__, "GPU": torch.cuda.get_device_name(0), "dtype": "float32", "TF32": False,
              "adapter_sha256": sha(args.adapter), "checker_sha256": sha(__file__),
              "reference_sha256": {k: sha(getattr(args, k)) for k in ("clap_source", "taskres_source", "cross_head", "cross_logit", "cross_train")},
              "bank_sha256": sha(args.real_bank), "cases": [],
              "reference_auxiliary_stubs": "identity image/text encoders for already encoded features; diagnostic accuracy; constant val selection for the unique one-step CrossModal update",
              "tolerance": {"atol": 2e-6, "rtol": 3e-6}, "research_training_started": False}
    for real in (False, True):
        for d in ((512, 1024) if not real else (bank["text_prototypes"].shape[1],)):
            for method in ("LP", "TaskRes_regular", "CrossModal"):
                try:
                    report["cases"].append(case(module, refs, method, d, bank if real else None))
                except Exception as exc:
                    report["cases"].append({"method": method, "d": d, "real": real, "passed": False,
                                            "error": repr(exc), "traceback": traceback.format_exc()})
    report["all_passed"] = all(row["passed"] for row in report["cases"])
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": report["all_passed"], "cases": len(report["cases"])}))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
