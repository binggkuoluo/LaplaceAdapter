"""Shared definitions for the complete10692-observation11-dataset analysis. No extraction or remote execution on import."""
from pathlib import Path
import collections
import csv
import hashlib
import itertools
import json

D = Path(__file__).resolve().parent
W = Path(__file__).resolve().parents[2]
DATASETS = ['caltech101', 'dtd', 'oxford_pets', 'ucf101', 'eurosat', 'sun397',
            'fgvc_aircraft', 'food101', 'oxford_flowers', 'stanford_cars', 'imagenet']
BACKBONES = ['RN50', 'ViT-B/16']
SHOTS = [1, 2, 4, 8, 16, 32]
METHODS = ['LP', 'TipA', 'TipA-f', 'CrossModal', 'TaskRes_regular', 'LP++', 'CLAP', 'BA', 'LA']
KEYS = ['dataset', 'backbone', 'shot', 'seed', 'method', 'condition']
CORE = ['accuracy_percent', 'ece_percent', 'aece_percent', 'nll', 'brier_sum_classes', 'mmce', 'aurc']
THRESHOLDS = [.8, .85, .9, .95, .99]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, value):
    (D / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def flatten_metrics(m):
    value = {k: m[k] for k in CORE}
    for t in THRESHOLDS:
        for key in ['sample_coverage_percent', 'selected_true_class_coverage_percent', 'predicted_class_diversity_percent',
                    'selected_count', 'selected_accuracy_percent']:
            value['threshold_%s_%s' % (t, key)] = m['coverage'][str(t)][key]
    for bins in ['15', '20']:
        for key in ['ece_percent', 'aece_percent']:
            value[key + '_bins' + bins] = m['bin_sensitivity'][bins][key]
    return value



EXPECTED_CLASS=dict(caltech101=100,dtd=47,oxford_pets=37,ucf101=101,eurosat=10,sun397=397,fgvc_aircraft=100,food101=101,oxford_flowers=102,stanford_cars=196,imagenet=1000)
