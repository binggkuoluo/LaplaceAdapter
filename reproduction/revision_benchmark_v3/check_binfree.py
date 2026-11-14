"""Independent dense-formula verification of exact Laplacian MMCE recurrence."""
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np

from .binfree import mmce, mmce_from_probabilities, MMCE_BANDWIDTH, MMCE_SOURCE


def dense_mmce(confidence, correctness, bandwidth):
    """Small independent Eq. (7) reference; never used for large datasets."""
    c = np.asarray(confidence, dtype=np.float64)
    residual = np.asarray(correctness, dtype=np.float64) - c
    kernel = np.exp(-np.abs(c[:, None] - c[None, :]) / bandwidth)
    total = math.fsum((residual[:, None] * residual[None, :] * kernel).ravel())
    if total < -1e-12:
        raise AssertionError("dense PSD kernel quadratic became substantially negative")
    return math.sqrt(max(0, total)) / len(c)


def compare(name, actual, expected, checks, atol=2e-12):
    difference = abs(actual - expected)
    passed = difference <= atol
    checks[name] = {"passed": bool(passed), "value": float(actual),
                    "reference": float(expected), "abs_difference": float(difference),
                    "atol": atol}
    if not passed:
        raise AssertionError("%s differs by %s" % (name, difference))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rng = np.random.RandomState(20261029)
    checks = {}
    for n in (1, 2, 3, 17, 64, 257):
        confidence = rng.uniform(0, 1, n)
        correctness = rng.randint(0, 2, n)
        for h in (.2, .4, 1.0):
            actual = mmce(confidence, correctness, bandwidth=h)
            compare("random_n%d_h%s" % (n, h), actual,
                    dense_mmce(confidence, correctness, h), checks)
    tied = np.array([0, 0, .25, .25, .25, .5, .5, .8, .8, 1, 1], dtype=np.float64)
    correct = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    compare("mixed_ties_dense", mmce(tied, correct), dense_mmce(tied, correct, .4), checks)
    for n in (1, 2, 37):
        confidence = np.linspace(0, 1, n)
        for value in (0, 1):
            correct = np.full(n, value)
            compare("all_%s_n%d" % ("correct" if value else "wrong", n),
                    mmce(confidence, correct), dense_mmce(confidence, correct, .4), checks)
    confidence = np.full(100, .8)
    correct = np.r_[np.ones(80), np.zeros(20)]
    compare("all_tied_exact_calibration", mmce(confidence, correct), 0.0, checks)
    compare("all_tied_analytic_nonzero", mmce(confidence, np.ones(100)), .2, checks)
    compare("N1_correct", mmce([.7], [1]), .3, checks)
    compare("N1_wrong", mmce([.7], [0]), .7, checks)
    compare("unit_upper_bound", mmce([1.0] * 17, [0] * 17), 1.0, checks)
    compare("perfect_confident_correct", mmce([1.0] * 17, [1] * 17), 0.0, checks)
    # Exact ties cannot depend on which correctness label occurs first.
    confidence = rng.choice(np.linspace(0, 1, 21), 257)
    correct = rng.randint(0, 2, len(confidence))
    original = mmce(confidence, correct)
    for index in range(5):
        permutation = rng.permutation(len(confidence))
        compare("permutation_%d" % index,
                mmce(confidence[permutation], correct[permutation]), original, checks, atol=0)
    probability = np.array([[.7, .2, .1], [.2, .5, .3], [.2, .4, .4], [1, 0, 0]])
    labels = np.array([0, 2, 1, 0], dtype=np.int64)
    compare("probability_api_top_label_tie_first_index", mmce_from_probabilities(probability, labels),
            mmce([.7, .5, .4, 1], [1, 0, 1, 1]), checks, atol=0)
    invalid = [([], [], .4), ([np.nan], [0], .4), ([1.1], [1], .4), ([.5], [.2], .4),
               ([.5], [0], 0), ([.5], [0], -1), ([.5], [0], float("inf"))]
    for index, (c, r, h) in enumerate(invalid):
        try:
            mmce(c, r, bandwidth=h)
        except ValueError:
            checks["invalid_%d" % index] = {"passed": True}
        else:
            raise AssertionError("invalid input accepted")
    # ImageNet-scale count: this call only sorts length-n arrays and runs the
    # scalar recurrence. No dense formula or n-by-n allocation occurs here.
    confidence = rng.uniform(0, 1, 50000)
    correct = rng.randint(0, 2, len(confidence))
    start = time.perf_counter()
    large = mmce(confidence, correct)
    elapsed = time.perf_counter() - start
    checks["ImageNet_50000_linear_storage"] = {
        "passed": bool(math.isfinite(large) and 0 <= large <= 1),
        "count": 50000, "mmce": large, "elapsed_seconds": elapsed,
        "dense_reference_not_run_at_large_N": True}
    from . import binfree
    with open(binfree.__file__, "rb") as f:
        implementation_hash = hashlib.sha256(f.read()).hexdigest()
    report = {"metric": "unweighted_top_label_MMCE_sqrt_V_statistic",
              "units": "0..1", "bandwidth": MMCE_BANDWIDTH,
              "source": MMCE_SOURCE, "source_formula": "Eq7_page3",
              "source_bandwidth": "Section6_page5_width0.4",
              "diagonal_included": True, "weighted_MMCE": False,
              "complexity": "O(N log N) time, O(N) memory",
              "no_training_required": True, "numpy": np.__version__,
              "implementation_sha256": implementation_hash,
              "checks": checks, "passed": all(item["passed"] for item in checks.values())}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({"passed": report["passed"], "checks": len(checks),
                      "bandwidth": MMCE_BANDWIDTH, "large_N_seconds": elapsed,
                      "output": args.output}))


if __name__ == "__main__":
    main()
