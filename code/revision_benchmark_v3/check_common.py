"""Meaningful edge-case checks; never trains a research model."""
import copy
import json
import tempfile
from pathlib import Path
import numpy as np
from revision_benchmark_v3.data import create_manifest, epoch_plan
from revision_benchmark_v3.metrics import evaluate


def run():
    checks = []
    for n in (1, 10, 100, 256, 257, 1000):
        plan = epoch_plan(n, 20, 256, 3, 11, 12)
        rows = [x for batch in plan for x in batch]
        assert len(rows) == n and sorted(i for i, _ in rows) == list(range(n))
        assert all(0 <= a < 20 for _, a in rows)
        assert plan == epoch_plan(n, 20, 256, 3, 11, 12)
        assert len(plan[-1]) == (n % 256 or 256)
    checks.append('original_once_tail_and_small_support_budget')
    p = [[.8,.2],[.8,.2],[.2,.8],[.2,.8]]
    m = evaluate(p, [0,1,0,1], thresholds=(.8,))
    assert m['coverage']['0.8']['selected_count'] == 0
    assert m['coverage']['0.8']['selected_accuracy_percent'] is None
    assert abs(m['aece_percent']-30) < 1e-10
    assert sum(b['count'] for b in m['aece_bins']) == 4
    assert abs(m['aurc']-.5) < 1e-12
    perm = [2,0,3,1]
    assert evaluate(np.asarray(p)[perm], np.asarray([0,1,0,1])[perm])['aurc'] == m['aurc']
    checks.append('strict_threshold_empty_tied_calibration_tie_neutral_AURC')
    m = evaluate([[1.,0.],[0.,1.]], [0,1])
    assert m['accuracy_percent'] == 100 and m['nll'] == 0 and m['brier_sum_classes'] == 0 and m['aurc'] == 0
    checks.append('perfect_prediction_metrics')
    for bad in ([[.6,.6]], [[float('nan'), .5]], [[-.1,1.1]]):
        try:
            evaluate(bad, [0])
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid probability accepted')
    checks.append('invalid_probability_rejected')
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source = {'train': [['a',0,'A'],['b',0,'A'],['c',1,'B'],['d',1,'B']],
                  'val': [], 'test': [['e',0,'A'],['f',1,'B']]}
        for row in source['train']+source['test']:
            (root/row[0]).write_bytes(b'fixture')
        split = root/'split.json'
        split.write_text(json.dumps(source))
        m1 = create_manifest(split, root, 'fixture', 1, 1)
        assert m1 == create_manifest(split, root, 'fixture', 1, 1)
        assert len(m1['support']) == 2 and len(m1['test']) == 2
        bad = copy.deepcopy(source)
        bad['test'][0] = source['train'][0]
        split.write_text(json.dumps(bad))
        try:
            create_manifest(split, root, 'fixture', 1, 1)
        except ValueError:
            pass
        else:
            raise AssertionError('Overlapping partitions accepted')
    checks.append('manifest_sampling_identity_and_no_leakage')
    return {'status': 'passed', 'checks': checks, 'research_training_started': False}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
