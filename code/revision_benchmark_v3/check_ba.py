"""Small offline BA equivalence check against the AST-loaded official class.

Does not import the official training entrypoint or run research training.
Only controlled forward/backward and a single SGD update are performed.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import types
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from revision_benchmark_v3.adapters.ba import BAAdapter


EXPECTED_OFFICIAL_SHA256 = "5a07e1fbbc28bdd475db9be2b5f22cd45cd4530c470b2af07c46311cab20ed17"


def error(a, b):
    return float((a.detach() - b.detach()).abs().max().cpu())


def check_close(a, b, name, errors, atol=2e-6, rtol=2e-5):
    errors[name] = error(a, b)
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


class FakeCLIP(nn.Module):
    """Only supplies known raw text vectors to the original __init__."""
    def __init__(self, prototypes, logit_scale=100.0):
        super().__init__()
        self.register_buffer("text_vectors", prototypes.clone())
        scale = torch.as_tensor(logit_scale, device=prototypes.device, dtype=prototypes.dtype)
        self.register_buffer("logit_scale", scale.detach().clone().log())

    def encode_text(self, indices):
        return self.text_vectors[indices]


def load_reference(source_path):
    source_bytes = source_path.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    if source_sha != EXPECTED_OFFICIAL_SHA256:
        raise AssertionError("Official source SHA256 does not match pinned snapshot")
    tree = ast.parse(source_bytes.decode("utf-8-sig"), filename=str(source_path))
    class_node = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "BayesAdapter")
    module = ast.Module(body=[class_node], type_ignores=[])
    fake_clip = types.SimpleNamespace(
        tokenize=lambda texts: torch.tensor([int(value) for value in texts], dtype=torch.long))
    namespace = {"torch": torch, "F": F, "clip": fake_clip}
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace["BayesAdapter"], {
        "path": str(source_path), "sha256": source_sha,
        "class_ast_sha256": hashlib.sha256(ast.dump(class_node).encode()).hexdigest(),
        "class_source_lines": [class_node.lineno, class_node.end_lineno],
        "reference_strategy": "Compile unchanged official BayesAdapter class AST; inject only CLIP text input and fixed torch.randn draws.",
    }


def fixed_reference_draw(noise):
    def draw(*shape, **kwargs):
        if tuple(shape) != tuple(noise.shape):
            raise AssertionError("Unexpected torch.randn shape in official reference")
        return noise.detach().cpu().clone()
    return patch.object(torch, "randn", side_effect=draw)


def compare_dimension(reference_class, dimension, device):
    cpu_rng = torch.Generator(device="cpu").manual_seed(8500 + dimension)
    classes, batch = 5, 7
    prototypes = (torch.randn(classes, dimension, generator=cpu_rng) * 0.15).to(device)
    features = torch.randn(batch, dimension, generator=cpu_rng).to(device)
    labels = (torch.arange(batch, device=device) % classes).long()
    fake_clip = FakeCLIP(prototypes)
    reference = reference_class([str(i) for i in range(classes)], fake_clip,
                                torch.device(device), ["{}"])
    adapter = BAAdapter(prototypes, fake_clip.logit_scale.exp())
    errors = {}
    check_close(adapter.text_features_unnorm_mean, reference.text_features_unnorm_mean,
                "initial_mean", errors, atol=0, rtol=0)
    check_close(adapter.text_features_unnorm_logstd, reference.text_features_unnorm_logstd,
                "initial_logstd", errors, atol=0, rtol=0)
    check_close(adapter.prior_mean, reference.prior_mean,
                "prior_mean", errors, atol=0, rtol=0)
    check_close(adapter.prior_logstd, reference.prior_logstd,
                "prior_logstd", errors, atol=0, rtol=0)
    before_init = {key: value.clone() for key, value in adapter.state_dict().items()}
    support = torch.randn(20 * classes, dimension, generator=cpu_rng).to(device)
    adapter.initialize_support(support, torch.arange(classes, device=device).repeat(20))
    for name, value in adapter.state_dict().items():
        check_close(value, before_init[name], "support_noop_" + name, errors, atol=0, rtol=0)

    with torch.no_grad():
        perturb_mean = torch.randn(classes, dimension, generator=cpu_rng).to(device) * 0.015
        perturb_std = torch.randn(classes, generator=cpu_rng).to(device) * 0.08
        reference.text_features_unnorm_mean.add_(perturb_mean)
        reference.text_features_unnorm_logstd.add_(perturb_std)
        adapter.text_features_unnorm_mean.copy_(reference.text_features_unnorm_mean)
        adapter.text_features_unnorm_logstd.copy_(reference.text_features_unnorm_logstd)

    for epoch in [0, 75, 299]:
        noise = torch.randn(3, classes, dimension, generator=cpu_rng).to(device)
        adapter.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        actual_logits = adapter._sample_logits(features, 3, noise=noise)
        with fixed_reference_draw(noise):
            expected_logits = reference(features, num_samples=3)
        check_close(actual_logits, expected_logits, "logits_epoch_" + str(epoch), errors)
        actual = adapter.training_loss(features, labels, epoch=epoch, total_epochs=300, noise=noise)
        weight = (epoch / 300) / (1000 * classes * dimension)
        with fixed_reference_draw(noise):
            expected_loss, expected_ce, expected_regularizer = reference.get_loss(
                features, labels, num_samples=3, kl_weight=weight)
        for key, expected in [("loss", expected_loss), ("ce", expected_ce),
                              ("regularizer", expected_regularizer)]:
            check_close(actual[key], expected, key + "_epoch_" + str(epoch), errors)
        actual["loss"].backward()
        expected_loss.backward()
        for name in ["text_features_unnorm_mean", "text_features_unnorm_logstd"]:
            check_close(getattr(adapter, name).grad, getattr(reference, name).grad,
                        "gradient_" + name + "_epoch_" + str(epoch), errors)

    actual_optim = torch.optim.SGD(adapter.parameters(), lr=0.1, momentum=0.9, weight_decay=0)
    expected_optim = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.9, weight_decay=0)
    actual_optim.step()
    expected_optim.step()
    for name in ["text_features_unnorm_mean", "text_features_unnorm_logstd"]:
        check_close(getattr(adapter, name), getattr(reference, name), "one_sgd_step_" + name, errors)

    expected_deterministic = reference(features, num_samples=1, do_deterministic=True)[0].softmax(dim=1)
    check_close(adapter.deterministic_proba(features), expected_deterministic,
                "deterministic_probability", errors)
    probability_average_differences = {}
    # A legal, larger posterior std makes the two aggregation rules distinguishable.
    with torch.no_grad():
        reference.text_features_unnorm_logstd.fill_(-2.3)
        adapter.text_features_unnorm_logstd.copy_(reference.text_features_unnorm_logstd)
    for samples in [10, 1000]:
        noise = torch.randn(samples, classes, dimension, generator=cpu_rng).to(device)
        with torch.no_grad():
            actual_probability = adapter.predict_proba(features, mc_samples=samples, noise=noise)
            with fixed_reference_draw(noise):
                native_logits = reference(features, num_samples=samples)
            expected_probability = native_logits.mean(dim=0).softmax(dim=1)
            probability_average = native_logits.softmax(dim=-1).mean(dim=0)
        check_close(actual_probability, expected_probability,
                    "official_probability_L" + str(samples), errors)
        check_close(actual_probability.sum(dim=1), torch.ones(batch, device=device),
                    "probability_rowsum_L" + str(samples), errors)
        separation = error(actual_probability, probability_average)
        if separation <= 1e-5:
            raise AssertionError("Aggregation stress case did not distinguish logit/probability averages")
        probability_average_differences[str(samples)] = separation

    # Default CPU RNG behavior remains equivalent to the official CPU randn path.
    torch.manual_seed(991)
    actual_default = adapter.predict_proba(features, mc_samples=10)
    torch.manual_seed(991)
    expected_default = reference(features, num_samples=10).mean(dim=0).softmax(dim=1)
    check_close(actual_default, expected_default, "default_rng_official_cpu_path", errors)
    for generator_device in ["cpu", device]:
        first_rng = torch.Generator(device=generator_device).manual_seed(772)
        second_rng = torch.Generator(device=generator_device).manual_seed(772)
        first = adapter.predict_proba(features, mc_samples=10, generator=first_rng)
        second = adapter.predict_proba(features, mc_samples=10, generator=second_rng)
        check_close(first, second, "generator_repeat_" + generator_device, errors, atol=0, rtol=0)
    return {"dimension": dimension, "classes": classes, "batch": batch,
            "epochs_checked": [0, 75, 299], "training_MC": 3,
            "inference_MC": [10, 1000], "max_absolute_errors": errors,
            "probability_average_separation": probability_average_differences,
            "status": "passed"}


def compare_real_bank(reference_class, bank_path, device, expected_sha256=None):
    """Use actual shared text/image features, still only one diagnostic update."""
    from revision_benchmark_v3.data import epoch_plan, file_sha256, validate_bank
    bank_hash = file_sha256(bank_path)
    if expected_sha256 is not None and bank_hash != expected_sha256.lower():
        raise AssertionError("Real bank SHA256 differs from the requested frozen bank")
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    info = validate_bank(bank)
    n, augmentations, dimension = bank["support_features"].shape
    classes = len(bank["manifest"]["classnames"])
    plan = epoch_plan(n, augmentations, 8, 0, 21001, 21002)[0]
    features = torch.stack([bank["support_features"][i, a] for i, a in plan]).to(device)
    labels = torch.tensor([int(bank["support_labels"][i]) for i, a in plan],
                          dtype=torch.long, device=device)
    prototypes = bank["text_prototypes"].to(device)
    fake_clip = FakeCLIP(prototypes, bank["logit_scale"])
    reference = reference_class([str(i) for i in range(classes)], fake_clip,
                                torch.device(device), ["{}"])
    # The official class consumes exp(logit_scale); record any exp/log roundtrip.
    effective_scale = fake_clip.logit_scale.exp()
    adapter = BAAdapter(prototypes, effective_scale)
    adapter.initialize_support(bank["support_features"].reshape(-1, dimension).to(device),
                               bank["support_labels"].repeat_interleave(augmentations).to(device))
    rng = torch.Generator(device="cpu").manual_seed(11429)
    with torch.no_grad():
        delta_mean = torch.randn(classes, dimension, generator=rng).to(device) * 0.005
        delta_logstd = torch.randn(classes, generator=rng).to(device) * 0.05
        reference.text_features_unnorm_mean.add_(delta_mean)
        reference.text_features_unnorm_logstd.add_(delta_logstd)
        adapter.text_features_unnorm_mean.copy_(reference.text_features_unnorm_mean)
        adapter.text_features_unnorm_logstd.copy_(reference.text_features_unnorm_logstd)
    errors = {}
    noise = torch.randn(3, classes, dimension, generator=rng).to(device)
    check_close(adapter._sample_logits(features, 3, noise=noise),
                _reference_logits(reference, features, noise), "real_sampled_logits", errors)
    actual = adapter.training_loss(features, labels, epoch=75, total_epochs=300, noise=noise)
    with fixed_reference_draw(noise):
        expected = reference.get_loss(features, labels, num_samples=3,
                                      kl_weight=(75 / 300) / (1000 * classes * dimension))
    for key, value in zip(["loss", "ce", "regularizer"], expected):
        check_close(actual[key], value, "real_" + key, errors)
    actual["loss"].backward()
    expected[0].backward()
    for name in ["text_features_unnorm_mean", "text_features_unnorm_logstd"]:
        check_close(getattr(adapter, name).grad, getattr(reference, name).grad,
                    "real_gradient_" + name, errors)
    for model in [adapter, reference]:
        torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0).step()
    for name in ["text_features_unnorm_mean", "text_features_unnorm_logstd"]:
        check_close(getattr(adapter, name), getattr(reference, name),
                    "real_one_step_" + name, errors)
    test_count = min(8, len(bank["test_labels"]))
    test_features = bank["test_features"][:test_count].to(device)
    prediction_noise = torch.randn(10, classes, dimension, generator=rng).to(device)
    with torch.no_grad():
        expected_probabilities = _reference_logits(reference, test_features, prediction_noise).mean(0).softmax(1)
        actual_probabilities = adapter.predict_proba(test_features, mc_samples=10, noise=prediction_noise)
    check_close(actual_probabilities, expected_probabilities, "real_official_probability", errors)
    return {"status": "passed", "diagnostic_only": True, "bank_path": str(bank_path),
            "bank_sha256": bank_hash, "bank_validation": info,
            "actual_support_batch": [{"image_id": bank["manifest"]["support"][i]["id"],
                                      "image_index": i, "augmentation_id": a,
                                      "label": int(bank["support_labels"][i])} for i, a in plan],
            "test_ids": [row["id"] for row in bank["manifest"]["test"][:test_count]],
            "bank_logit_scale": float(bank["logit_scale"]),
            "reference_effective_logit_scale": float(effective_scale),
            "classes": classes, "dimension": dimension, "training_MC": 3,
            "prediction_MC": 10, "diagnostic_SGD_updates": 1,
            "parameters_perturbed_for_KL_test": True,
            "max_absolute_errors": errors,
            "scope": "Small real-feature input equivalence; not a model-performance experiment"}


def _reference_logits(reference, features, noise):
    with fixed_reference_draw(noise):
        return reference(features, num_samples=noise.shape[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--expected-bank-sha256")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite an existing BA audit: " + str(args.output))
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    reference_class, reference_evidence = load_reference(args.official_source)
    result = {"method": "BA", "status": "running", "reference": reference_evidence,
              "device": args.device, "torch_version": torch.__version__,
              "cuda_version": torch.version.cuda, "dtype": "float32", "TF32": False,
              "adapter_sha256": hashlib.sha256(Path(__file__).with_name("adapters").joinpath("ba.py").read_bytes()).hexdigest(),
              "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "research_training_started": False,
              "scope": "Toy fixed-noise forward, backward and one SGD step only"}
    if args.device.startswith("cuda"):
        result["gpu"] = torch.cuda.get_device_name(torch.device(args.device))
    try:
        result["checks"] = [compare_dimension(reference_class, dimension, args.device)
                            for dimension in [1024, 512]]
        if args.bank is not None:
            result["real_bank_check"] = compare_real_bank(reference_class, args.bank,
                                                          args.device, args.expected_bank_sha256)
            result["scope"] = "Toy checks plus bounded real-feature equivalence; no research training"
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = repr(exc)
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
