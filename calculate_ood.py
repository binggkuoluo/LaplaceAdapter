from __future__ import print_function
import numpy as np
import os


# ===================== 1. Original metric calculation functions (preserving original logic) =====================
def tpr95(dir_name):
    # calculate the falsepositive error when tpr is 95%
    try:
        cifar = np.loadtxt('%s/cifar10_confidence_T1.0.txt' % dir_name, delimiter=',')
        other = np.loadtxt('%s/Lsunood_confidence_T1.0.txt' % dir_name, delimiter=',')
    except Exception as e:
        print(f"Failed to read file for {tpr95.__name__}: {dir_name} | Error: {e}")
        return None

    Y1 = other
    X1 = cifar
    end = np.max([np.max(X1), np.max(Y1)])
    start = np.min([np.min(X1), np.min(Y1)])
    gap = (end - start) / 200000  # precision:200000

    total = 0.0
    fpr = 0.0
    for delta in np.arange(start, end, gap):
        tpr = np.sum(np.sum(X1 >= delta)) / float(len(X1))
        error2 = np.sum(np.sum(Y1 > delta)) / float(len(Y1))
        if tpr <= 0.96 and tpr >= 0.94:
            fpr += error2
            total += 1
    if total == 0:
        print(f'corner case in {dir_name}')
        fprBase = 1
    else:
        fprBase = fpr / total

    return fprBase


def auroc(dir_name):
    # calculate the AUROC
    try:
        cifar = np.loadtxt('%s/cifar10_confidence_T1.0.txt' % dir_name, delimiter=',')
        other = np.loadtxt('%s/Lsunood_confidence_T1.0.txt' % dir_name, delimiter=',')
    except Exception as e:
        print(f"Failed to read file for {auroc.__name__}: {dir_name} | Error: {e}")
        return None

    Y1 = other
    X1 = cifar
    end = np.max([np.max(X1), np.max(Y1)])
    start = np.min([np.min(X1), np.min(Y1)])
    gap = (end - start) / 200000

    aurocBase = 0.0
    fprTemp = 1.0
    for delta in np.arange(start, end, gap):
        tpr = np.sum(np.sum(X1 >= delta)) / float(len(X1))
        fpr = np.sum(np.sum(Y1 > delta)) / float(len(Y1))
        aurocBase += (-fpr + fprTemp) * tpr
        fprTemp = fpr

    return aurocBase


def auprIn(dir_name):
    # calculate the AUPR
    try:
        cifar = np.loadtxt('%s/cifar10_confidence_T1.0.txt' % dir_name, delimiter=',')
        other = np.loadtxt('%s/Lsunood_confidence_T1.0.txt' % dir_name, delimiter=',')
    except Exception as e:
        print(f"Failed to read file for {auprIn.__name__}: {dir_name} | Error: {e}")
        return None

    Y1 = other
    X1 = cifar
    end = np.max([np.max(X1), np.max(Y1)])
    start = np.min([np.min(X1), np.min(Y1)])
    gap = (end - start) / 200000

    auprBase = 0.0
    recallTemp = 1.0
    for delta in np.arange(start, end, gap):
        tp = np.sum(np.sum(X1 >= delta)) / float(len(X1))
        fp = np.sum(np.sum(Y1 >= delta)) / float(len(Y1))
        if tp + fp == 0: continue
        precision = tp / (tp + fp)
        recall = tp
        auprBase += (recallTemp - recall) * precision
        recallTemp = recall
    auprBase += recall * precision

    return auprBase


def auprOut(dir_name):
    # calculate the AUPR
    try:
        cifar = np.loadtxt('%s/cifar10_confidence_T1.0.txt' % dir_name, delimiter=',')
        other = np.loadtxt('%s/Lsunood_confidence_T1.0.txt' % dir_name, delimiter=',')
    except Exception as e:
        print(f"Failed to read file for {auprOut.__name__}: {dir_name} | Error: {e}")
        return None

    Y1 = other
    X1 = cifar
    end = np.max([np.max(X1), np.max(Y1)])
    start = np.min([np.min(X1), np.min(Y1)])
    gap = (end - start) / 200000

    auprBase = 0.0
    recallTemp = 1.0
    for delta in np.arange(end, start, -gap):
        fp = np.sum(np.sum(X1 < delta)) / float(len(X1))
        tp = np.sum(np.sum(Y1 < delta)) / float(len(Y1))
        if tp + fp == 0: break
        precision = tp / (tp + fp)
        recall = tp
        auprBase += (recallTemp - recall) * precision
        recallTemp = recall
    auprBase += recall * precision

    return auprBase


def detection(dir_name):
    # calculate the minimum detection error
    try:
        cifar = np.loadtxt('%s/cifar10_confidence_T1.0.txt' % dir_name, delimiter=',')
        other = np.loadtxt('%s/Lsunood_confidence_T1.0.txt' % dir_name, delimiter=',')
    except Exception as e:
        print(f"Failed to read file for {detection.__name__}: {dir_name} | Error: {e}")
        return None

    Y1 = other
    X1 = cifar
    end = np.max([np.max(X1), np.max(Y1)])
    start = np.min([np.min(X1), np.min(Y1)])
    gap = (end - start) / 200000

    errorBase = 1.0
    for delta in np.arange(start, end, gap):
        tpr = np.sum(np.sum(X1 < delta)) / float(len(X1))
        error2 = np.sum(np.sum(Y1 > delta)) / float(len(Y1))
        errorBase = np.minimum(errorBase, (tpr + error2) / 2.0)

    return errorBase


def calculate_single_seed_metrics(dir_name):
    """Calculate all metrics for a single seed, return dictionary"""
    metrics = {}

    # Modified: read files from test_results subdirectory
    test_results_dir = os.path.join(dir_name, "test_results")

    # Check if directory exists
    if not os.path.exists(test_results_dir):
        print(f"Directory does not exist: {test_results_dir}")
        return None

    metrics['fpr95'] = tpr95(test_results_dir)
    metrics['auroc'] = auroc(test_results_dir)
    metrics['detection_error'] = detection(test_results_dir)
    metrics['aupr_in'] = auprIn(test_results_dir)
    metrics['aupr_out'] = auprOut(test_results_dir)

    # Filter invalid values (None)
    valid = all(v is not None for v in metrics.values())
    if not valid:
        print(f"Warning: {dir_name} some metrics failed to compute, this seed will be ignored")
        return None
    return metrics


# ===================== 2. Batch calculate average metrics for different shots =====================
def calculate_shot_average_metrics(base_dir):
    """
    Calculate average metrics across all seeds for different shots
    :param base_dir: Base path (up to kl directory)
    :return: shot_metrics: {shot: {metric: mean_value}}
    """
    # Configure shot and seed lists (can be modified as needed)
    shots = [1, 2, 4, 8, 16, 32]
    seeds = [1, 2, 3]

    # Store metrics for each shot across all seeds
    shot_seed_metrics = {shot: {
        'fpr95': [], 'auroc': [], 'detection_error': [], 'aupr_in': [], 'aupr_out': []
    } for shot in shots}

    # Iterate over all shots and seeds
    for shot in shots:
        print(f"\n========== Processing {shot} shots ==========")
        for seed in seeds:
            # Try two possible directory names (support _OOD suffix)
            dir_name_without_ood = os.path.join(base_dir, f"{shot}shots", f"{seed}seed")
            dir_name_with_ood = os.path.join(base_dir, f"{shot}shots", f"{seed}seed_OOD")

            # Prefer directory with _OOD, fallback to without suffix
            if os.path.exists(dir_name_with_ood):
                dir_name = dir_name_with_ood
                print(f"Using directory: {dir_name}")
            elif os.path.exists(dir_name_without_ood):
                dir_name = dir_name_without_ood
                print(f"Using directory: {dir_name}")
            else:
                print(f"Directory does not exist: {dir_name_without_ood} or {dir_name_with_ood}")
                continue

            print(f"Calculating metrics...")

            # Calculate single seed metrics
            seed_metrics = calculate_single_seed_metrics(dir_name)
            if seed_metrics is None:
                print(f"  Skipping {dir_name}")
                continue

            # Collect metrics
            for metric_name in shot_seed_metrics[shot].keys():
                shot_seed_metrics[shot][metric_name].append(seed_metrics[metric_name])

            print(f"  Successfully collected {len(seed_metrics)} metrics")

    # Calculate average metrics for each shot
    shot_avg_metrics = {}
    for shot in shots:
        metrics = shot_seed_metrics[shot]
        avg_metrics = {}
        print(f"\n{'=' * 50}")
        print(f"{shot} shots statistics (total {len(metrics['fpr95'])} valid seeds):")
        print(f"{'=' * 50}")

        for metric_name, values in metrics.items():
            if len(values) == 0:
                avg_metrics[metric_name] = None
                print(f"  {metric_name}: No valid data")
                continue

            # Calculate mean and standard deviation
            mean_val = np.mean(values)
            std_val = np.std(values)
            avg_metrics[metric_name] = mean_val

            # Format output
            if metric_name == 'fpr95':
                tnr = (1 - mean_val) * 100
                tnr_std = std_val * 100
                print(f"  TNR at TPR 95%: {tnr:.3f}% ± {tnr_std:.3f}% (raw fpr95: {mean_val:.6f} ± {std_val:.6f})")
            elif metric_name == 'auroc':
                print(f"  AUROC: {mean_val * 100:.3f}% ± {std_val * 100:.3f}%")
            elif metric_name == 'detection_error':
                det_acc = (1 - mean_val) * 100
                det_acc_std = std_val * 100
                print(
                    f"  Detection acc: {det_acc:.3f}% ± {det_acc_std:.3f}% (raw error: {mean_val:.6f} ± {std_val:.6f})")
            elif metric_name == 'aupr_in':
                print(f"  AUPR In: {mean_val * 100:.3f}% ± {std_val * 100:.3f}%")
            elif metric_name == 'aupr_out':
                print(f"  AUPR Out: {mean_val * 100:.3f}% ± {std_val * 100:.3f}%")

        shot_avg_metrics[shot] = avg_metrics

    return shot_avg_metrics


# ===================== Main function execution =====================
if __name__ == "__main__":
    # Modify to your actual path
    base_dir = '/root/autodl-tmp/LA/BayesAdapter/FINAL/debug/caltech101/SGD_lr1e-1_B256_ep300/kl'

    print("=" * 70)
    print("OOD Metric Calculation Script")
    print(f"Base path: {base_dir}")
    print("=" * 70)

    # Calculate average metrics for all shots
    shot_avg_metrics = calculate_shot_average_metrics(base_dir)

    # Output summary table
    print("\n" + "=" * 70)
    print("Summary of Average Metrics for All Shots")
    print("=" * 70)
    print(
        f"{'Shot':<6} {'TNR@TPR95(%)':<14} {'AUROC(%)':<12} {'Detection Acc(%)':<16} {'AUPR In(%)':<12} {'AUPR Out(%)':<12}")
    print("-" * 75)

    for shot in [1, 2, 4, 8, 16, 32]:
        if shot not in shot_avg_metrics:
            continue

        metrics = shot_avg_metrics[shot]

        # Safely get values (handle None and string types)
        fpr95_val = metrics.get('fpr95')
        auroc_val = metrics.get('auroc')
        det_err_val = metrics.get('detection_error')
        aupr_in_val = metrics.get('aupr_in')
        aupr_out_val = metrics.get('aupr_out')

        # Check if values are valid
        if fpr95_val is not None and not isinstance(fpr95_val, str) and not np.isnan(fpr95_val):
            tnr = f"{(1 - fpr95_val) * 100:.3f}"
        else:
            tnr = "N/A"

        if auroc_val is not None and not isinstance(auroc_val, str) and not np.isnan(auroc_val):
            auroc = f"{auroc_val * 100:.3f}"
        else:
            auroc = "N/A"

        if det_err_val is not None and not isinstance(det_err_val, str) and not np.isnan(det_err_val):
            det_acc = f"{(1 - det_err_val) * 100:.3f}"
        else:
            det_acc = "N/A"

        if aupr_in_val is not None and not isinstance(aupr_in_val, str) and not np.isnan(aupr_in_val):
            aupr_in = f"{aupr_in_val * 100:.3f}"
        else:
            aupr_in = "N/A"

        if aupr_out_val is not None and not isinstance(aupr_out_val, str) and not np.isnan(aupr_out_val):
            aupr_out = f"{aupr_out_val * 100:.3f}"
        else:
            aupr_out = "N/A"

        print(f"{shot:<6} {tnr:<14} {auroc:<12} {det_acc:<16} {aupr_in:<12} {aupr_out:<12}")

    # Save results to CSV
    import csv

    csv_path = os.path.join(base_dir, 'shot_average_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Shot', 'FPR95', 'TNR@TPR95(%)', 'AUROC(%)',
            'Detection Error', 'Detection Acc(%)', 'AUPR In(%)', 'AUPR Out(%)'
        ])

        for shot in [1, 2, 4, 8, 16, 32]:
            if shot not in shot_avg_metrics:
                continue

            metrics = shot_avg_metrics[shot]

            fpr95_val = metrics.get('fpr95')
            auroc_val = metrics.get('auroc')
            det_err_val = metrics.get('detection_error')
            aupr_in_val = metrics.get('aupr_in')
            aupr_out_val = metrics.get('aupr_out')

            # Safe handling
            fpr95 = fpr95_val if (
                        fpr95_val is not None and not isinstance(fpr95_val, str) and not np.isnan(fpr95_val)) else ''
            tnr = (1 - fpr95_val) * 100 if (
                        fpr95_val is not None and not isinstance(fpr95_val, str) and not np.isnan(fpr95_val)) else ''
            auroc = auroc_val * 100 if (
                        auroc_val is not None and not isinstance(auroc_val, str) and not np.isnan(auroc_val)) else ''
            det_err = det_err_val if (det_err_val is not None and not isinstance(det_err_val, str) and not np.isnan(
                det_err_val)) else ''
            det_acc = (1 - det_err_val) * 100 if (
                        det_err_val is not None and not isinstance(det_err_val, str) and not np.isnan(
                    det_err_val)) else ''
            aupr_in = aupr_in_val * 100 if (
                        aupr_in_val is not None and not isinstance(aupr_in_val, str) and not np.isnan(
                    aupr_in_val)) else ''
            aupr_out = aupr_out_val * 100 if (
                        aupr_out_val is not None and not isinstance(aupr_out_val, str) and not np.isnan(
                    aupr_out_val)) else ''

            writer.writerow([shot, fpr95, tnr, auroc, det_err, det_acc, aupr_in, aupr_out])

    print("\n" + "=" * 70)
    print(f"Results saved to: {csv_path}")
    print("=" * 70)