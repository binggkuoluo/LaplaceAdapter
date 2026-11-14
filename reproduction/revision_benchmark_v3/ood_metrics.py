"""Prepared OOD metrics; independent of models, training, network and torch.

Status: preparation only. Static AST validation is not numerical acceptance or
evidence of an OOD experiment. All input scores must increase toward ID.

AUROC = P(score_ID > score_OOD) + .5*P(equal). FPR95 uses the first ID
acceptance rank achieving TPR>=.95, includes the entire exact-score tie, and
reports the achieved TPR. AP is the noninterpolated sum of recall increments
times precision at the end of each score-tie block, using actual prevalence.
AP-Out makes OOD positive and negates the original ID-high scores.
All reported scalar metrics use fractions, never percentages.
"""
import math

import numpy as np


SCHEMA = "LA_PREPARED_OOD_METRICS_V1"


def _scores(values, label):
    original = np.asarray(values)
    if original.ndim != 1 or not len(original):
        raise ValueError(label + " scores must be a nonempty one-dimensional array")
    if original.dtype.kind not in "biuf":
        raise TypeError(label + " scores must be real numeric values")
    result = original.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(label + " scores must be finite")
    return result


def _average_precision(scores, positive):
    # Private inputs are already nonempty, finite, aligned and binary.
    count_positive = int(np.count_nonzero(positive))
    if count_positive == 0 or count_positive == len(positive):
        raise ValueError("AP requires both positive and negative samples")
    order = np.argsort(-scores, kind="mergesort")
    ranked, truth = scores[order], positive[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1]
    true_positive = np.cumsum(truth, dtype=np.int64)[ends]
    observed = ends + 1
    delta_true_positive = np.diff(np.r_[0, true_positive])
    precision = true_positive / observed.astype(np.float64)
    terms = delta_true_positive.astype(np.float64) / count_positive * precision
    return float(math.fsum(float(value) for value in terms))


def ood_metrics(id_scores, ood_scores, *, target_tpr=0.95):
    """Return exact-score, tie-aware AUROC/FPR/AP for ID-high inputs.

    Inputs are all scores from one trained run, one OOD set, one temperature
    condition and one score definition. Do not concatenate heterogeneous OOD
    sets or training seeds before calling this function. Repeated numeric
    scores are valid; missing/nonfinite scores, empty strata and wrong shapes
    are errors. Upstream code must separately validate unique sample IDs.
    """
    inside, outside = _scores(id_scores, "ID"), _scores(ood_scores, "OOD")
    if isinstance(target_tpr, (bool, np.bool_)):
        raise ValueError("target_tpr must be a real number in (0,1]")
    target_tpr = float(target_tpr)
    if not math.isfinite(target_tpr) or not 0 < target_tpr <= 1:
        raise ValueError("target_tpr must lie in (0,1]")
    n_id, n_ood = len(inside), len(outside)

    sorted_ood = np.sort(outside, kind="mergesort")
    strictly_lower = np.searchsorted(sorted_ood, inside, side="left")
    lower_or_equal = np.searchsorted(sorted_ood, inside, side="right")
    pair_credit = strictly_lower.astype(np.float64) + 0.5 * (lower_or_equal - strictly_lower)
    auroc = float(math.fsum(float(value) for value in pair_credit) / (n_id * n_ood))

    ranked_id = np.sort(inside, kind="mergesort")[::-1]
    rank = max(1, min(n_id, int(math.ceil(target_tpr * n_id))))
    # Compare actual rank/n fractions to avoid a floating multiplication causing
    # an off-by-one at an exactly attained target such as .14 with N=100.
    while rank > 1 and (rank - 1) / n_id >= target_tpr:
        rank -= 1
    while rank / n_id < target_tpr:
        rank += 1
    threshold = float(ranked_id[rank - 1])
    accepted_id = int(np.count_nonzero(inside >= threshold))
    accepted_ood = int(np.count_nonzero(outside >= threshold))
    achieved_tpr, false_positive_rate = accepted_id / n_id, accepted_ood / n_ood
    require_both = accepted_id >= rank and achieved_tpr >= target_tpr
    if not require_both:
        raise ArithmeticError("ID quantile threshold did not achieve the requested TPR")

    joined = np.concatenate((inside, outside))
    id_positive = np.r_[np.ones(n_id, dtype=np.bool_), np.zeros(n_ood, dtype=np.bool_)]
    ap_in = _average_precision(joined, id_positive)
    ap_out = _average_precision(-joined, ~id_positive)
    metrics = {"auroc": auroc, "fpr95": false_positive_rate,
               "tnr95": 1.0 - false_positive_rate, "ap_in": ap_in, "ap_out": ap_out}
    for name, value in metrics.items():
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ArithmeticError("OOD metric outside [0,1]: " + name)
    result = {"schema": SCHEMA, "unit": "fraction_0_to_1", "N_ID": n_id, "N_OOD": n_ood,
              "ID_prevalence": n_id / (n_id + n_ood), "OOD_prevalence": n_ood / (n_id + n_ood),
              "score_convention": "larger_score_means_more_ID", **metrics,
              "fpr95_details": {"requested_TPR": target_tpr, "achieved_TPR": achieved_tpr,
                  "threshold_ID_high": threshold, "acceptance": "score_greater_than_or_equal_threshold",
                  "minimum_ID_acceptance_rank": rank, "accepted_ID": accepted_id, "accepted_OOD": accepted_ood,
                  "ties": "include_entire_exact_score_tie_block", "interpolation": "none"},
              "AUROC_definition": "pair_probability_ID_greater_plus_half_exact_ties",
              "AP_definition": "noninterpolated_average_precision_at_complete_exact_score_tie_blocks",
              "AP_In_positive_class": "ID", "AP_In_score": "original_ID_high_score",
              "AP_Out_positive_class": "OOD", "AP_Out_score": "negative_original_ID_high_score",
              "heterogeneous_metric_average": None}
    # Names FPR95/TNR95 are reserved for target .95. Other targets are explicit.
    if target_tpr != 0.95:
        result["fpr_at_target_tpr"] = result.pop("fpr95")
        result["tnr_at_target_tpr"] = result.pop("tnr95")
        result["threshold_details"] = result.pop("fpr95_details")
    return result
