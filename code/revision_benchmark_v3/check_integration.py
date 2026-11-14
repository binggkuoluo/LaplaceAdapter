"""Bounded synthetic end-to-end checks of run_core wiring; no research data."""
import argparse
import json
from pathlib import Path

import torch

from revision_benchmark_v3.data import canonical_hash, epoch_plan, validate_bank
from revision_benchmark_v3.metrics import evaluate
from revision_benchmark_v3.run_core import run_integration


def _fixture():
    rng = torch.Generator(device="cpu").manual_seed(9094)
    classes, originals, augmentations, dimension, tests = 3, 6, 20, 12, 6
    labels = torch.arange(originals, dtype=torch.long) % classes
    test_labels = torch.arange(tests, dtype=torch.long) % classes
    manifest = {"schema": "LA_SHARED_MANIFEST_V1", "dataset": "synthetic_integration_fixture",
                "shot": 2, "support_seed": 1, "support_seed_is_new_plan": True,
                "classnames": ["class_" + str(i) for i in range(classes)],
                "support": [{"id": "support/%d" % i, "label": int(labels[i])}
                            for i in range(originals)],
                "test": [{"id": "test/%d" % i, "label": int(test_labels[i])}
                         for i in range(tests)]}
    manifest["identity_hash"] = canonical_hash(manifest)
    return {"schema": "LA_SHARED_BANK_V1", "manifest": manifest,
            "support_features": torch.randn(originals, augmentations, dimension, generator=rng),
            "support_labels": labels,
            "test_features": torch.randn(tests, dimension, generator=rng),
            "test_labels": test_labels,
            "text_prototypes": torch.randn(classes, dimension, generator=rng) * 0.2,
            "logit_scale": torch.tensor(10.0),
            "metadata": {"synthetic_fixture": True, "backbone": "synthetic_d12",
                         "image_encoder_loaded": False}}


def check(output_dir, device="cpu"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    bank_path = output_dir / "synthetic_bank.pt"
    torch.save(_fixture(), bank_path)
    checks = []
    invalid = _fixture()
    invalid['manifest']['shot'] = 1
    invalid['manifest']['identity_hash'] = canonical_hash({k:v for k,v in invalid['manifest'].items() if k != 'identity_hash'})
    try:
        validate_bank(invalid)
    except ValueError as error:
        assert 'shot' in str(error)
    else:
        raise AssertionError('Incorrect declared shot count was accepted')
    checks.append('per_class_shot_budget_is_enforced')
    # Invalid bounds must fail before any output is created or model runs.
    for key, value in [("steps", 4), ("test_limit", 17), ("posterior_limit", 33)]:
        forbidden = output_dir / ("must_not_exist_" + key)
        try:
            run_integration(bank_path, forbidden, device=device, **{key: value})
        except ValueError:
            assert not forbidden.exists()
        else:
            raise AssertionError("Integration research-budget guard failed: " + key)
    checks.append("steps_test_posterior_hard_bounds_before_any_run")
    run_dir = output_dir / "core_run"
    report = run_integration(bank_path, run_dir, device=device, steps=3,
                             test_limit=4, posterior_limit=4, mc_samples=7)
    assert report["status"] == "passed_integration_only"
    assert report["diagnostic_only"] and not report["formal_results"]
    assert not report["research_training_started"]
    assert report["CLAP_LA_center_coupling"]["status"] == "passed"
    checks.append("three_method_training_center_and_posterior_wiring")
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    config = report["config"]
    stream_hash = report["shared_executed_batch_stream_sha256"]
    for entry in report["shared_executed_batch_stream"]:
        plan = epoch_plan(6, 20, 256, entry["epoch_zero_based"],
                          config["batch_seed"], config["augmentation_seed"])
        observed = [(row["image_index"], row["augmentation_id"])
                    for row in entry["executed_rows"]]
        assert observed == plan[0] and len(observed) == 6
        assert len({i for i, a in observed}) == 6
    checks.append("same_replayable_image_ID_and_augmentation_ID_stream")
    center_probability = None
    for method in ["CLAP", "BA", "LA"]:
        item = report["methods"][method]
        assert item["executed_batch_stream_sha256"] == stream_hash
        assert item["initialization_rows"] == 120 and item["updates"] == 3
        expected_count = 3*12 + (3 if method == 'BA' else 0)
        assert item['parameter_inventory']['optimizer_trainable_parameters'] == expected_count
        assert item['storage']['roundtrip_check_passed']
        assert item['storage']['restored_prediction_max_abs_error'] < 2e-6
        assert item['full_checkpoint_file_bytes'] > 0
        payload = torch.load(run_dir / method / "probabilities.pt", map_location="cpu", weights_only=True)
        expected_ids = [row["id"] for row in bank["manifest"]["test"][:4]]
        assert payload["sample_ids"] == expected_ids and payload["probabilities"].shape == (4, 3)
        recomputed = evaluate(payload["probabilities"].numpy(), payload["labels"].numpy(),
                              sample_ids=payload["sample_ids"])
        assert recomputed == item["metrics"]
        checkpoint = torch.load(run_dir / method / "checkpoint.pt", map_location="cpu", weights_only=True)
        assert checkpoint["diagnostic_only"] and checkpoint["bank_sha256"] == config["bank_sha256"]
        center = torch.load(run_dir / method / "center.pt", map_location="cpu", weights_only=True)
        assert checkpoint["center_tensor_sha256"] == center["center_tensor_sha256"]
        if method == "LA":
            posterior = torch.load(run_dir / method / "posterior_debug_subset.pt",
                                   map_location="cpu", weights_only=True)
            assert posterior["posterior_scope"] == "subset_debug_only"
            assert posterior["evidence"]["selected_rows"] == 4
            assert not posterior["evidence"]["scientific_full_posterior_claim_allowed"]
            assert torch.equal(posterior["posterior"]["posterior_center"], center["center"])
            trace = torch.load(run_dir / method / "training_trace.pt", map_location="cpu", weights_only=True)
            center_probability = trace["steps"][-1]["center_probability"]
    checks.append("safe_artifacts_probabilities_metrics_and_subset_posterior_labels")
    control = torch.load(run_dir / "LA_center" / "probabilities.pt", map_location="cpu", weights_only=True)
    assert torch.equal(control["probabilities"], center_probability)
    assert control["center_tensor_sha256"] == report["methods"]["LA"]["center_tensor_sha256"]
    checks.append("LA_deterministic_control_derived_from_exact_same_checkpoint")
    try:
        run_integration(bank_path, run_dir, device=device)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing integration output was overwritten")
    checks.append("existing_output_rejected_without_overwrite")
    result = {"status": "passed", "diagnostic_only": True,
              "research_training_started": False, "synthetic_fixture_only": True,
              "device": device, "checks": checks, "core_summary": str(run_dir / "summary.json")}
    (output_dir / "check_integration.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(check(args.output, args.device), indent=2))


if __name__ == "__main__":
    main()
