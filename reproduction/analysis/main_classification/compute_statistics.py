"""Use the frozen analysis primitives; no prediction/temperature recomputation."""
from pathlib import Path
import argparse
import os
import csv
import hashlib
import importlib.util
import json
import itertools
import collections
import numpy as np

SOURCE_DIR = Path(__file__).resolve().parent
D = Path(os.environ.get('LAPLACE_ANALYSIS_DIR', str(SOURCE_DIR))).resolve()
W = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('frozen_statistics', W / 'revision_benchmark_v3/statistics.py')
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
spec2 = importlib.util.spec_from_file_location('classification_data', SOURCE_DIR / 'prepare_statistics_data.py')
P = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(P)
CORE = P.CORE
COVERAGE = ['threshold_%s_%s' % (t, metric) for t in [.8, .85, .9, .95, .99]
            for metric in ['sample_coverage_percent', 'selected_true_class_coverage_percent', 'predicted_class_diversity_percent']]
METRICS = CORE + COVERAGE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(name, rows):
    with (D / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def save(name, value):
    (D / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def data():
    rows = list(csv.DictReader((D / 'raw_per_run.csv').open(encoding='utf-8-sig', newline='')))
    assert len(rows) == 10692
    for row in rows:
        row['shot'] = int(row['shot']); row['seed'] = int(row['seed'])
        for metric in METRICS + ['ece_percent_bins15', 'ece_percent_bins20', 'aece_percent_bins15', 'aece_percent_bins20']:
            row[metric] = float(row[metric]); assert np.isfinite(row[metric])
    return rows


def arrays(rows):
    index = {(r['dataset'], r['backbone'], r['shot'], r['seed'], r['method'], r['condition']): r for r in rows}
    assert len(index) == 10692
    return {(bone, condition, method, metric): np.array([[[index[(ds, bone, shot, seed, method, condition)][metric]
                 for seed in [1,2,3]] for shot in P.SHOTS] for ds in P.DATASETS], dtype=np.float64)
            for bone, condition, method, metric in itertools.product(P.BACKBONES, ['T1','P2','P3'], P.METHODS, METRICS)}


def summary(rows, cubes):
    groups = collections.defaultdict(list)
    models = collections.defaultdict(set)
    hist = collections.defaultdict(set)
    banks = collections.defaultdict(set)
    for row in rows:
        key = tuple(row[k] for k in ['dataset','backbone','shot','method','condition'])
        groups[key].append(row)
        mk = tuple(row[k]for k in ['dataset','backbone','shot','seed','method'])
        models[mk].add(row['fit_checkpoint_SHA256_from_report']); banks[mk].add(row['bank_SHA256'])
        if row['condition'] == 'P2':
            hist[(row['dataset'],row['backbone'],row['shot'],row['seed'])].add(float(row['temperature']))
    assert all(len(v)==1 for v in models.values()), 'Temperature panels must reuse one fitted checkpoint'
    assert all(len(v)==1 for v in banks.values()), 'Temperature panels must preserve original bank'
    assert all(len(v)==1 for v in hist.values()), 'P2 shares exact historical LA temperature across all nine methods'
    output = []
    for key, group in sorted(groups.items()):
        group.sort(key=lambda x:x['seed']); assert [x['seed']for x in group]==[1,2,3]
        row = dict(zip(['dataset','backbone','shot','method','condition'], key))
        row.update(seed_count=3, SD_ddof=1, test_count=int(group[0]['test_count']),
                   support_N_min=min(int(x['support_original_count'])for x in group),
                   support_N_max=max(int(x['support_original_count'])for x in group),
                   temperature_seed1=float(group[0]['temperature']),temperature_seed2=float(group[1]['temperature']),
                   temperature_seed3=float(group[2]['temperature']))
        for metric in METRICS + ['ece_percent_bins15','ece_percent_bins20','aece_percent_bins15','aece_percent_bins20']:
            r = S.summarize_runs([x[metric]for x in group])
            row[metric+'_mean']=r['mean'];row[metric+'_SD']=r['sample_SD']
        output.append(row)
    assert len(output)==3564
    write_csv('summary.csv',output)
    macro = [];by_shot=[]
    for bone, condition, method in itertools.product(P.BACKBONES,['T1','P2','P3'],P.METHODS):
        row=dict(backbone=bone,condition=condition,method=method,datasets=11,shots=6,seeds=3,ImageNet_included=True)
        for metric in METRICS:
            a=cubes[(bone,condition,method,metric)]
            seed=S.summarize_runs(a.mean(axis=(0,1)))
            row[metric+'_mean']=float(a.mean())
            row[metric+'_seed_macro_SD']=seed['sample_SD']
            row[metric+'_between_dataset_SD']=float(a.mean(axis=(1,2)).std(ddof=1))
        macro.append(row)
        for s, shot in enumerate(P.SHOTS):
            row=dict(backbone=bone,condition=condition,method=method,shot=shot,datasets=11,seeds=3)
            for metric in METRICS:
                a=cubes[(bone,condition,method,metric)][:,s,:]
                r=S.summarize_runs(a.mean(axis=0))
                row[metric+'_mean']=float(a.mean());row[metric+'_seed_macro_SD']=r['sample_SD']
            by_shot.append(row)
    write_csv('macro.csv',macro);write_csv('macro_by_shot.csv',by_shot)
    save('model_identity_audit.json',dict(status='passed',fitted_model_cells=len(models),temperature_panels=3,
         all_three_conditions_share_exact_checkpoint=True,all_three_conditions_share_bank=True,
         P2_all_nine_methods_share_exact_cell_temperature=True,not_three_independent_models=True))
    save('summary_ready.json',dict(status='complete',summary_rows=len(output),macro_rows=len(macro),
         macro_by_shot_rows=len(by_shot),metric_count=len(METRICS),SD_ddof=1,ImageNet_excluded=False,
         files={n:sha(D/n)for n in ['summary.csv','macro.csv','macro_by_shot.csv','raw_per_run.csv']}))
    print(json.dumps(dict(summary='ready',rows=len(output),macro=54,macro_by_shot=324)),flush=True)


def contrasts(cubes, condition):
    metadata = S.family_metadata()
    families={k:metadata['families'][k] for k in ['classification_ACC_ECE','NLL','coverage40']}
    membership={}
    for family, record in families.items():
        for test in record['tests']:
            column=test['metric'] if test['threshold'] is None else 'threshold_%s_%s'%(test['threshold'],test['metric'])
            membership[(test['backbone'],test['right'],column)]=(family,test['test_id'])
    result=[];resampling=None
    for bone, right, metric in itertools.product(P.BACKBONES,['BA_logit_mean','CLAP'],METRICS):
        a=cubes[(bone,condition,'LA',metric)];b=cubes[(bone,condition,'BA'if right=='BA_logit_mean'else right,metric)]
        bootstrap=S.paired_dataset_bootstrap(a,b,n_bootstrap=10000,seed=20261030)
        if resampling is None:resampling=bootstrap['resample_indices_sha256']
        assert bootstrap['resample_indices_sha256']==resampling
        family,testid=membership.get((bone,right,metric),('supportive_CI_only',None))
        formal=family!='supportive_CI_only'
        test=S.exact_signflip((a-b).mean(axis=(1,2)))if formal else None
        result.append(dict(condition=condition,backbone=bone,left='LA',right=right,metric=metric,
            family=family,test_id=testid,formal_hypothesis=formal,point_LA_minus_reference=bootstrap['point_difference_left_minus_right'],
            CI95_low=bootstrap['CI95_percentile'][0],CI95_high=bootstrap['CI95_percentile'][1],
            raw_two_sided_exact_p=test['two_sided_exact_p']if test else None,Holm_within_family_p=None,
            dataset_blocks=11,shots=6,training_support_seeds=3,bootstrap=10000,bootstrap_seed=20261030,
            resampling_indices_SHA256=resampling,exact_sign_patterns=test['enumerated_sign_patterns']if test else None,
            lower_is_better=metric in ['ece_percent','aece_percent','nll','brier_sum_classes','mmce','aurc'],
            ImageNet_included=True))
        if len(result)%12==0:print(json.dumps(dict(condition=condition,contrasts=len(result))),flush=True)
    for family,record in families.items():
        r=[x for x in result if x['family']==family]
        assert len(r)==record['family_size']
        adjusted=S.holm_adjust({x['test_id']:x['raw_two_sided_exact_p']for x in r})
        for x in r:x['Holm_within_family_p']=adjusted[x['test_id']]
    write_csv('paired_contrasts_'+condition+'.csv',result)
    save('analysis_metadata_'+condition+'.json',dict(condition=condition,
        statistics_source_SHA256=sha(W/'revision_benchmark_v3/statistics.py'),families=families,
        original_family_metadata=metadata,resample_indices_SHA256=resampling,
        temperature_conditions_analyzed_separately=True,across_family_or_across_temperature_global_FWER_claim=False,
        supportive_CI_has_no_p_test=True,CI_unit='equal_dataset_blocks_then_whole_cross_shot_seed_vectors',
        p_unit='11_dataset_mean_differences_across_all_six_shots_and_three_seeds',
        conditional_on_complete_eleven_dataset_suite=True))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--condition',choices=['T1','P2','P3']);ap.add_argument('--summary-only',action='store_true')
    args=ap.parse_args();rows=data();cubes=arrays(rows)
    if args.condition:contrasts(cubes,args.condition)
    else:
        summary(rows,cubes)
        if not args.summary_only:
            for condition in ['T1','P2','P3']:contrasts(cubes,condition)
