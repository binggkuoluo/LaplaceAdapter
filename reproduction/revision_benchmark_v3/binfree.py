"""Bin-free top-label calibration: unweighted MMCE, evaluated on CPU float64.

Primary source: Kumar, Sarawagi and Jain, ICML 2018, Eq. (7), page 3;
https://proceedings.mlr.press/v80/kumar18a/kumar18a.pdf
Section 6 (page 5) specifies k(c,c')=exp(-abs(c-c')/0.4). The default
bandwidth is therefore 0.4, fixed across methods without dataset/test tuning.

For confidence c_i=max_k p_ik and correctness r_i=1[argmax p_i=y_i],

  MMCE = sqrt(sum_ij (r_i-c_i)(r_j-c_j) k(c_i,c_j) / n**2).

This is the original UNWEIGHTED V-statistic including i=j, followed by a
square root; it is not MMCE_w, a U-statistic, ECE, or an unbiased estimator.
The result is on the 0..1 scale, not multiplied by 100. It measures top-label
calibration, not the entire multiclass probability vector's calibration.

Implementation: sort confidence, group exact ties, and use the Laplacian
kernel's AR(1) factorization. With grouped residual sums e_j and sorted c_j,
let a_j=exp(-(c_j-c_{j-1})/h), t_G=e_G and
t_j=e_j+a_{j+1}t_{j+1}. Then the quadratic sum is

  t_1**2 + sum_{j=2..G} (1-a_j**2)*t_j**2.

All terms are nonnegative, avoiding cancellation from separately summing
large positive and negative pair contributions. Sorting costs O(n log n),
the recurrence O(n), and storage O(n); no n-by-n matrix is allocated.
"""
import math

import numpy as np


MMCE_BANDWIDTH = 0.4
MMCE_SOURCE = "https://proceedings.mlr.press/v80/kumar18a/kumar18a.pdf"


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def mmce(confidence, correctness, *, bandwidth=MMCE_BANDWIDTH):
    """Return sqrt(unweighted MMCE V-statistic), including diagonal pairs.

    Inputs are equally sized, nonempty one-dimensional arrays. Correctness
    must contain only 0/1 or booleans. Exact confidence ties are aggregated
    without a label-dependent ordering rule. This is an evaluation function,
    not a differentiable training regularizer.
    """
    confidence = _numpy(confidence).astype(np.float64, copy=False)
    correctness = _numpy(correctness)
    if confidence.ndim != 1 or correctness.shape != confidence.shape or not len(confidence):
        raise ValueError("confidence and correctness must be matching nonempty vectors")
    if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("confidence must be finite and lie in [0,1]")
    if not np.isin(correctness, [0, 1]).all():
        raise ValueError("correctness must contain binary 0/1 values")
    bandwidth = float(bandwidth)
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    order = np.argsort(confidence, kind="mergesort")
    sorted_confidence = confidence[order]
    sorted_correctness = correctness[order].astype(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_confidence)) + 1]
    values = sorted_confidence[starts]
    counts = np.diff(np.r_[starts, len(confidence)])
    correct_counts = np.add.reduceat(sorted_correctness, starts)
    residual_sums = correct_counts.astype(np.float64) - counts * values
    tail = float(residual_sums[-1])
    positive_terms = []
    for index in range(len(values) - 1, 0, -1):
        gap_over_width = float((values[index] - values[index - 1]) / bandwidth)
        decay = math.exp(-gap_over_width)
        innovation = -math.expm1(-2 * gap_over_width)
        positive_terms.append(innovation * tail * tail)
        tail = float(residual_sums[index - 1]) + decay * tail
    positive_terms.append(tail * tail)
    quadratic = math.fsum(positive_terms)
    result = math.sqrt(quadratic) / len(confidence)
    if not math.isfinite(result) or result > 1 + 1e-12:
        raise FloatingPointError("MMCE result violated its [0,1] numerical bound")
    return min(1.0, result)


def mmce_from_probabilities(probabilities, labels, *, bandwidth=MMCE_BANDWIDTH):
    """Top-label MMCE from normalized [N,C] probabilities and integer labels."""
    probability = _numpy(probabilities).astype(np.float64, copy=False)
    labels = _numpy(labels)
    if probability.ndim != 2 or min(probability.shape) < 1:
        raise ValueError("probabilities must be a nonempty [N,C] matrix")
    if labels.ndim != 1 or len(labels) != len(probability) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be one integer target per probability row")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("probabilities must be finite and lie in [0,1]")
    if not np.allclose(probability.sum(-1), 1, atol=2e-5, rtol=0):
        raise ValueError("probability rows must sum to one; no silent renormalization")
    if ((labels < 0) | (labels >= probability.shape[1])).any():
        raise ValueError("labels lie outside the target class space")
    predicted = probability.argmax(-1)
    confidence = probability[np.arange(len(probability)), predicted]
    return mmce(confidence, predicted == labels, bandwidth=bandwidth)
