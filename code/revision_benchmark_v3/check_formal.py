"""Acceptance of the production entry; every output is diagnostic only."""
import argparse
import json
from pathlib import Path

import torch

from revision_benchmark_v3.check_integration import _fixture
from revision_benchmark_v3.data import canonical_hash
from revision_benchmark_v3.registry import METHODS
from revision_benchmark_v3.run_formal import evaluate_run, fit


def check(output, *, device="cpu", real_bank=None, methods=METHODS):
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError("methods must be distinct registered methods")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    if real_bank is None:
        bank = _fixture()
        # >256 originals forces the runner to execute a second batch. This
        # catches the partial-epoch behavior intentionally used by run_core.
        rng = torch.Generator(device="cpu").manual_seed(90812)
        n, a, d = 258, 20, 12
        y = torch.arange(n) % 3
        bank["manifest"].update(dataset="caltech101", shot=86,
                                 support=[{"id": "support/%d" % i, "label": int(y[i])} for i in range(n)])
        bank["manifest"]["identity_hash"] = canonical_hash({k: v for k, v in bank["manifest"].items()
                                                            if k != "identity_hash"})
        bank["support_features"] = torch.randn(n, a, d, generator=rng)
        bank["support_labels"] = y
        path = out / "synthetic_caltech_named_only_for_profile_not_scientific.pt"
        torch.save(bank, path)
    else:
        path = Path(real_bank)
        bank = torch.load(path, map_location="cpu", weights_only=True)
    reports = {}
    hashes = set()
    n, a, d = bank["support_features"].shape
    for method in methods:
        target = out / method.replace("+", "plus")
        result = fit(path, target, method, device=device, epochs=2, diagnostic=True)
        usage = result["training_usage"]
        if method == "TipA":
            assert usage["updates"] == usage["image_presentations"] == 0
        elif method == "LP++":
            assert usage["image_presentations"] == n*a*2 and usage["updates"] == 2
            assert result["parameters"]["manually_updated_parameters_outside_optimizer"] == len(bank["text_prototypes"])
        else:
            assert usage["image_presentations"] == n*2
            assert usage["updates"] == ((n+255)//256)*2
            hashes.add(usage["actual_stream_sha256"])
        if method == "CrossModal":
            assert usage["text_presentations"] == n*2
        else:
            assert usage["text_presentations"] == 0
        evaluation = evaluate_run(target, device=device, mc_samples=7, prediction_batch_size=3,
                                  test_limit=6, posterior_limit=6)
        assert evaluation["status"] == "evaluation_complete"
        assert evaluation["diagnostic_only"] and not evaluation["formal_results"]
        assert all("mmce" in values for values in evaluation["metrics"].values())
        if method == "BA":
            assert set(evaluation["metrics"]) == {"BA_logit_mean", "BA_probability_mean"}
            # Explicit common-noise check for both inference variants.
            from revision_benchmark_v3.adapters.ba import BAAdapter
            model = BAAdapter(bank["text_prototypes"], bank["logit_scale"]).to(device)
            features = bank["test_features"][:2].to(device)
            noise = torch.randn(7, *bank["text_prototypes"].shape, generator=torch.Generator().manual_seed(14)).to(device)
            stats = model.predictive_statistics(features, mc_samples=7, noise=noise)
            for aggregation in ("logit_mean", "probability_mean"):
                p = model.predict_proba(features, mc_samples=7, noise=noise, aggregation=aggregation)
                assert torch.equal(stats[aggregation], p)
        if method == "LA":
            assert evaluation["posterior"]["observations"] == 6
            assert evaluation["posterior"]["fitted_center_preserved"]
            assert "deterministic_same_LA_center" in evaluation["metrics"]
            again = evaluate_run(target, device=device, mc_samples=3, prediction_batch_size=3,
                                 test_limit=6, posterior_limit=6)
            assert any(p["phase"] == "posterior_construction" and p["status"] == "reused" for p in again["phases"])
        reports[method] = {"fit": result["status"], "evaluation": evaluation["status"],
                           "training_usage": usage, "parameters": result["parameters"],
                           "storage": evaluation["storage"], "phases": evaluation["phases"]}
    assert len(hashes) <= 1, "Shared-SGD methods consumed different image/view streams"
    # Training-critical rejection must happen before producing any artifacts.
    invalid_out = out / "invalid_research_short_budget"
    try:
        fit(path, invalid_out, "CLAP", device=device, epochs=2)
    except ValueError:
        assert not invalid_out.exists()
    else:
        raise AssertionError("Short research run was accepted without diagnostic flag")
    result = {"status": "passed", "scope": "production_entry_acceptance_only_not_research_results",
              "real_bank": real_bank is not None, "N_originals": n, "augmentation_views": a,
              "dimension": d, "same_common_SGD_input_stream": True,
              "all_nine_methods_fit_export_load_evaluate": set(methods) == set(METHODS),
              "tested_methods": list(methods), "research_training_started": False,
              "methods": reports}
    (out / "acceptance_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "methods"}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--real-bank")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    check(args.output, device=args.device, real_bank=args.real_bank, methods=args.methods)
