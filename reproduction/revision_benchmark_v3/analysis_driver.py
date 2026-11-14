"""Hash-bound completed-run collection and paired, prespecified analysis.

No bank/model/tensor loading or model execution. Actual manifest JSONs provide
dataset, shot, ID and class-order evidence; directory names never define cells.
Missing, duplicated or incompatible planned cells are errors, never dropped.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .data import canonical_hash, file_sha256
from .protocol import role_seeds
from . import statistics as stats

SCHEMA = 'LA_V3_ANALYSIS_COLLECTION_V1'
PROTOCOL = 'LA-FAIR-V3-IMPLEMENTATION-20261030'
_WEIGHTS = {'afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762':'RN50',
            '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f':'ViT-B/16'}
_CELL = ('scope','dataset','backbone','shot','seed','method','condition')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _cell(row):
    return tuple(row[name] for name in _CELL)


def expected_cells_from_plan(plan, *, scope='classification', condition='T1'):
    """Main evaluate/OOD_session task keys only; mechanism tasks stay separate."""
    if isinstance(plan,(str,Path)):
        plan = _read(plan)
    result = []
    for task in plan['tasks']:
        key = task['key']
        if scope == 'classification' and task['operation'] == 'evaluate' and key.get('condition') == condition and not key.get('scope'):
            result.append(dict(scope=scope,condition=condition,temperature=task['settings']['temperature'],
                               **{name:key[name] for name in ('dataset','backbone','shot','seed','method')}))
        elif scope == 'OOD' and task['operation'] == 'OOD_session' and key.get('condition') == condition:
            result.append(dict(scope=scope,dataset='cifar10',backbone='RN50',shot=None,seed=key['seed'],
                               method=key['method'],condition=condition,temperature=1.))
    if not result:
        raise ValueError('No matching prespecified main tasks exist')
    if len({_cell(row) for row in result}) != len(result):
        raise ValueError('The task plan has duplicate expected cells')
    return result


def _outer_seed(config):
    names = {'batch_seed':'batch_seed','augmentation_seed':'augmentation_seed',
             'mc_seed':'MC_seed','initialization_seed':'initialization_seed','text_seed':'text_seed'}
    matches = [seed for seed in (1,2,3) if all(config.get(names[key]) == value for key,value in role_seeds(seed).items())]
    if len(matches) != 1:
        raise ValueError('Actual configured streams do not identify one prespecified outer seed')
    return matches[0]


def collect_reports(bindings, expected_cells, *, protocol_id=PROTOCOL, condition='T1',
                    scope='classification', allow_engineering=False):
    """bindings=[{evaluation_dir,manifest_path,backbone?}], require EXACT expected cells.

    A synthetic-only engineering override never becomes a scientific collection.
    Fixed shared temperatures require explicit expected-cell temperature values.
    """
    expected = [dict(row) for row in expected_cells]
    if not expected or any(row['scope'] != scope or row['condition'] != condition for row in expected):
        raise ValueError('Expected cells must declare one nonempty scope/condition')
    expected_map = {_cell(row):row for row in expected}
    if len(expected_map) != len(expected):
        raise ValueError('Duplicated expected cells')
    records,found,code = [],set(),{}
    for binding in bindings:
        directory = Path(binding['evaluation_dir']).resolve()
        run = directory.parent
        report_path,config_path,manifest_path = directory/'evaluation_report.json',run/'config.json',Path(binding['manifest_path']).resolve()
        report,config,manifest = _read(report_path),_read(config_path),_read(manifest_path)
        if report.get('status') != 'evaluation_complete' or config.get('protocol_id') != protocol_id:
            raise ValueError('Run is incomplete or belongs to a different protocol')
        synthetic = config.get('bank_metadata',{}).get('synthetic_fixture') is True
        scientific = config.get('formal_results') is True and report.get('formal_results') is True
        if (not allow_engineering and (not scientific or report.get('diagnostic_only') or synthetic)) or (allow_engineering and not synthetic):
            raise ValueError('Scientific/engineering provenance mismatch; flags cannot promote diagnostic data')
        if report.get('config_sha256') != canonical_hash(config):
            raise ValueError('Evaluation configuration hash mismatch')
        fit = _read(run/'fit_report.json')
        checkpoint_hash = file_sha256(run/'final_fit.pt')
        if fit.get('status') != 'fit_complete' or fit.get('checkpoint_sha256') != checkpoint_hash or report.get('fit_checkpoint_sha256') != checkpoint_hash:
            raise ValueError('Fit checkpoint/receipt changed or is incomplete')
        probability_hash = file_sha256(directory/'probabilities.pt')
        if report.get('probabilities_sha256') != probability_hash:
            raise ValueError('Saved probability artifact changed')
        manifest_hash = canonical_hash({key:value for key,value in manifest.items() if key not in ('image_root','identity_hash')})
        if manifest.get('identity_hash') != manifest_hash or report.get('manifest_identity_hash') != manifest_hash:
            raise ValueError('Actual manifest does not match the evaluation')
        if report.get('bank_sha256') != config.get('bank_sha256'):
            raise ValueError('Configuration/evaluation bank identity mismatch')
        if not report.get('all_test_rows_evaluated'):
            raise ValueError('A subset evaluation cannot enter a completed grid')
        if config['profile'].get('requested_variant') != 'main':
            raise ValueError('Native/ablation/control fitting recipes cannot silently enter the main grid')
        if config['profile'].get('dataset') != manifest['dataset'] or config['profile'].get('method') != config['method']:
            raise ValueError('Profile method/dataset differs from the actual manifest')
        metadata = config['bank_metadata']
        backbone = _WEIGHTS.get(metadata.get('backbone_weights_sha256'))
        if metadata.get('model_id') == 'google/siglip-base-patch16-224':
            backbone = 'SigLIP-base-patch16-224'
        if allow_engineering:
            backbone = binding.get('backbone')
        if not backbone or binding.get('backbone',backbone) != backbone:
            raise ValueError('Backbone claim is not bound to the encoder weight identity')
        seed = _outer_seed(config)
        if scope == 'classification':
            if manifest.get('training_regime') == 'full_ID' or manifest.get('support_seed') != seed:
                raise ValueError('Few-shot support seed differs from the actual configured training streams')
            shot = manifest['shot']
        elif scope == 'OOD':
            if manifest.get('training_regime') != 'full_ID' or manifest.get('shot') is not None:
                raise ValueError('OOD must use the explicit full-ID training regime')
            shot = None
        else:
            raise ValueError('Only main classification and full-ID OOD collection are implemented')
        identity = dict(scope=scope,dataset=manifest['dataset'],backbone=backbone,shot=shot,seed=seed,
                        method=config['method'],condition=condition)
        key = _cell(identity)
        if key not in expected_map or key in found:
            raise ValueError('Unexpected or duplicate completed cell: '+repr(key))
        expected_temperature = expected_map[key].get('temperature',1. if condition == 'T1' else None)
        if expected_temperature is None or report.get('temperature') != expected_temperature:
            raise ValueError('Temperature does not match this prespecified condition')
        if not allow_engineering and (report.get('MC_samples') != 1000 or report.get('logical_batch') != 256):
            raise ValueError('Production MC/logical-batch condition differs')
        for name in ('metrics.py','binfree.py','evaluation.py','sessions.py','predictors.py'):
            digest = report.get('source_hashes',{}).get(name)
            if not digest:
                raise ValueError('Missing evaluation-source identity: '+name)
            if name in code and code[name] != digest:
                raise ValueError('Evaluation implementation drift across the paired collection: '+name)
            code[name] = digest
        required_view = 'BA_logit_mean' if config['method'] == 'BA' else config['method']
        if required_view not in report.get('metrics',{}):
            raise ValueError('Expected primary aggregation metric output is missing')
        if config['method']=='BA' and 'BA_probability_mean' not in report['metrics']:
            raise ValueError('BA same-draw probability-mean control is missing')
        if scope == 'OOD' and not report.get('OOD_metrics',{}).get('primary'):
            raise ValueError('OOD paired-set metric output is missing')
        found.add(key)
        records.append(dict(identity,metrics=report['metrics'],OOD_metrics=report.get('OOD_metrics'),
            OOD_feature_provenance=report.get('OOD_feature_provenance'),
            evaluation_dir=str(directory),report_path=str(report_path),report_sha256=file_sha256(report_path),
            config_path=str(config_path),config_sha256=canonical_hash(config),manifest_path=str(manifest_path),
            manifest_identity_hash=manifest_hash,probabilities_sha256=probability_hash,
            bank_sha256=config['bank_sha256'],checkpoint_sha256=checkpoint_hash,
            test_ids_sha256=canonical_hash([row['id'] for row in manifest['test']]),
            test_labels_sha256=canonical_hash([row['label'] for row in manifest['test']]),
            class_order_sha256=canonical_hash(manifest['classnames']),temperature=report['temperature']))
    missing = set(expected_map)-found
    if missing:
        raise ValueError('Missing %d prespecified cells; no available-case deletion: %s' % (len(missing),repr(sorted(missing,key=repr)[:8])))
    # Within each task methods share a literal bank. Across backbones test IDs,
    # labels and class ordering must also agree, despite different features.
    paired = {}
    for row in records:
        group = (row['dataset'],row['shot'],row['seed'])
        identity = (row['test_ids_sha256'],row['test_labels_sha256'],row['class_order_sha256'])
        if group in paired and paired[group] != identity:
            raise ValueError('Paired test IDs/labels/class order differ between methods or backbones')
        paired[group] = identity
    banks = {}
    for row in records:
        group = (row['dataset'],row['backbone'],row['shot'],row['seed'])
        if group in banks and banks[group] != row['bank_sha256']:
            raise ValueError('Methods within one task used different actual feature banks')
        banks[group] = row['bank_sha256']
    if scope == 'OOD':
        ood_identity = {}
        for row in records:
            provenance = row.get('OOD_feature_provenance')
            if not isinstance(provenance,dict) or not provenance:
                raise ValueError('OOD analysis requires saved actual-ID/feature hash provenance')
            identity = {name:{field:item[field] for field in ('partition','sample_count','ids_sha256','feature_sha256')}
                        for name,item in provenance.items()}
            digest = canonical_hash(identity)
            if row['backbone'] in ood_identity and ood_identity[row['backbone']] != digest:
                raise ValueError('Methods/seeds used different actual OOD identities or features')
            ood_identity[row['backbone']] = digest
    return {'schema':SCHEMA,'status':'complete','protocol_id':protocol_id,'condition':condition,'scope':scope,
        'scientific_results':not allow_engineering,'synthetic_engineering_not_scientific':bool(allow_engineering),
        'source_kind':'validated_completed_run_artifacts','verified_file_hashes':True,
        'expected_cells':expected,'record_count':len(records),'records':records,
        'evaluation_source_hashes':code,'missing_cells':[],'available_case_deletion':False,
        'model_bank_or_tensor_loaded':False}


def _axes(collection):
    def unique(name):
        return list(dict.fromkeys(row[name] for row in collection['expected_cells']))
    return {name:unique(name) for name in ('dataset','backbone','shot','seed')}


def _metric(row, view, metric, threshold):
    item = row['metrics'][view]
    if threshold is not None:
        item = item['coverage'][str(float(threshold))]
    value = item[metric]
    if isinstance(value,bool) or value is None or not np.isfinite(value):
        raise ValueError('Missing/nonfinite metric, never silently imputed: '+metric)
    return float(value)


def metric_grid(collection, *, backbone, view, metric, threshold=None):
    axes = _axes(collection)
    method = 'BA' if view in ('BA_logit_mean','BA_probability_mean') else view
    rows = {(r['dataset'],r['shot'],r['seed']):r for r in collection['records']
            if r['backbone']==backbone and r['method']==method}
    expected = set(itertools.product(axes['dataset'],axes['shot'],axes['seed']))
    if set(rows) != expected:
        raise ValueError('Metric view is not a complete [dataset,shot,seed] Cartesian grid')
    return np.array([[[_metric(rows[(d,s,k)],view,metric,threshold) for k in axes['seed']]
                       for s in axes['shot']] for d in axes['dataset']],dtype=np.float64)


def analyze_classification(collection, *, n_bootstrap=10000, seed=20261030):
    if collection.get('status')!='complete' or collection['scope']!='classification' or collection['condition']!='T1':
        raise ValueError('Confirmatory families require a complete main T1 classification collection')
    axes = _axes(collection)
    if set(axes['backbone']) != {'RN50','ViT-B/16'} or axes['seed'] != [1,2,3]:
        raise ValueError('The 8/4/40 families require both CLIP backbones and seeds 1,2,3')
    if n_bootstrap != 10000 and collection['scientific_results']:
        raise ValueError('Scientific analysis requires the prespecified 10000 bootstrap replicates')
    families = stats.family_metadata()['families']
    result = {'status':'complete','analysis':'paired_dataset_whole_shot_seed',
        'scientific_results':collection['scientific_results'],'axes':axes,'n_bootstrap':n_bootstrap,
        'families':{},'run_summaries':{},'source_record_count':collection['record_count'],
        'source_kind':collection['source_kind'],'verified_file_hashes':True,
        'coverage40_includes_prediction_diversity':True,'uncertainty_units':'whole_dataset_blocks_and_whole_cross_shot_seed_vectors',
        'global_across_family_FWER_claim':False,'supportive_CI_automatic_export_implemented':False}
    for family_name in ('classification_ACC_ECE','NLL','coverage40'):
        family = families[family_name]
        tests = []
        for test in family['tests']:
            a = metric_grid(collection,backbone=test['backbone'],view=test['left'],metric=test['metric'],threshold=test['threshold'])
            b = metric_grid(collection,backbone=test['backbone'],view=test['right'],metric=test['metric'],threshold=test['threshold'])
            boot = stats.paired_dataset_bootstrap(a,b,n_bootstrap=n_bootstrap,seed=seed)
            exact = stats.exact_signflip((a-b).mean(axis=(1,2)))
            tests.append(dict(test,left_mean=float(a.mean()),right_mean=float(b.mean()),
                bootstrap=boot,exact_signflip=exact,raw_two_sided_p=exact['two_sided_exact_p']))
            for view,values in ((test['left'],a),(test['right'],b)):
                key='|'.join(map(str,(test['backbone'],view,test['metric'],test['threshold'])))
                result['run_summaries'][key] = stats.summarize_runs(values,expected_seeds=3)
        corrected = stats.holm_adjust({item['test_id']:item['raw_two_sided_p'] for item in tests})
        for item in tests:
            item.update(Holm_p=corrected[item['test_id']],reject_familywise_05=corrected[item['test_id']]<=.05)
        result['families'][family_name] = dict(family,tests=tests,status='computed_from_complete_paired_grid')
    return result


def analyze_ood(collection, *, expected_ood_sets, n_bootstrap=10000, seed=20261030):
    """Four MSP tests, global trained-seed bundles across all six OOD sets.

    Conditional test-image bootstrap is implemented in statistics.py; this
    report-only driver does not load probability tensors and does not compute it.
    """
    if collection.get('status')!='complete' or collection['scope']!='OOD' or collection['condition']!='T1':
        raise ValueError('OOD inference requires a complete full-ID T1 collection')
    names = list(expected_ood_sets)
    if len(names)!=6 or len(set(names))!=6:
        raise ValueError('Exactly six explicitly named prespecified OOD sets are required')
    axes = _axes(collection)
    if axes['dataset'] != ['cifar10'] or axes['backbone'] != ['RN50'] or axes['seed'] != [1,2,3]:
        raise ValueError('OOD confirmatory family requires CIFAR10/RN50/three training seeds')
    if n_bootstrap != 10000 and collection['scientific_results']:
        raise ValueError('Scientific analysis requires 10000 bootstrap replicates')
    def grid(method,metric):
        rows = {row['seed']:row for row in collection['records'] if row['method']==method}
        if set(rows)!={1,2,3}:
            raise ValueError('Incomplete OOD method seed set')
        values=[]
        for k in (1,2,3):
            output=rows[k]['OOD_metrics']['primary']['per_OOD_set']
            if set(output)!=set(names):
                raise ValueError('Missing/extra OOD set; no automatic intersection')
            values.append([output[name]['msp'][metric] for name in names])
        value=np.asarray(values,dtype=np.float64)
        if not np.isfinite(value).all(): raise ValueError('Nonfinite OOD metric')
        return value
    family=stats.family_metadata()['families']['OOD_MSP']; tests=[]
    for test in family['tests']:
        a,b=grid('LA',test['metric']),grid('BA' if test['right']=='BA_logit_mean' else test['right'],test['metric'])
        boot=stats.paired_ood_bundle_bootstrap(a,b,n_bootstrap=n_bootstrap,seed=seed)
        tests.append(dict(test,left_mean=float(a.mean()),right_mean=float(b.mean()),bootstrap=boot,
            left_seed_summary=stats.ood_seed_bundle_summary(a),right_seed_summary=stats.ood_seed_bundle_summary(b),
            raw_two_sided_p=boot['seed_level_signflip']['two_sided_exact_p']))
    corrected=stats.holm_adjust({test['test_id']:test['raw_two_sided_p'] for test in tests})
    for test in tests:
        test.update(Holm_p=corrected[test['test_id']],reject_familywise_05=corrected[test['test_id']]<=.05)
    return {'status':'complete','analysis':'paired_OOD_global_training_seed_bundles',
        'scientific_results':collection['scientific_results'],'families':{'OOD_MSP':dict(family,tests=tests,status='computed')},
        'expected_OOD_sets':names,'independent_training_replicates':3,'not_eighteen_independent_trained_models':True,
        'conditional_test_image_bootstrap_in_this_report':False,
        'conditional_test_image_bootstrap_available_separately':'statistics.conditional_ood_bootstrap',
        'three_seed_minimum_two_sided_exact_p':.25,'global_across_family_FWER_claim':False}


def write_analysis(output_dir, collection, analysis):
    target=Path(output_dir); target.mkdir(parents=True,exist_ok=False)
    for name,value in (('collection.json',collection),('analysis.json',analysis)):
        (target/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    columns=['family','test_id','backbone','left','right','metric','threshold','left_mean','right_mean',
             'point_difference_left_minus_right','CI95_lower','CI95_upper','raw_two_sided_p','Holm_p','reject_familywise_05']
    with open(target/'paired_tests.csv','w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns); writer.writeheader()
        for name,family in analysis['families'].items():
            for test in family['tests']:
                row={key:test.get(key) for key in columns}; boot=test['bootstrap']
                row.update(family=name,point_difference_left_minus_right=boot['point_difference_left_minus_right'],
                           CI95_lower=boot['CI95_percentile'][0],CI95_upper=boot['CI95_percentile'][1])
                writer.writerow(row)
    return {'collection_sha256':file_sha256(target/'collection.json'),'analysis_sha256':file_sha256(target/'analysis.json'),
            'CSV_sha256':file_sha256(target/'paired_tests.csv'),'output':str(target.resolve())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bindings',required=True); parser.add_argument('--plan',required=True)
    parser.add_argument('--output',required=True); parser.add_argument('--scope',choices=('classification','OOD'),default='classification')
    parser.add_argument('--condition',default='T1'); parser.add_argument('--OOD-set',dest='ood_sets',action='append')
    args=parser.parse_args()
    expected=expected_cells_from_plan(args.plan,scope=args.scope,condition=args.condition)
    collection=collect_reports(_read(args.bindings),expected,scope=args.scope,condition=args.condition)
    analysis=analyze_classification(collection) if args.scope=='classification' else analyze_ood(collection,expected_ood_sets=args.ood_sets or [])
    print(json.dumps(write_analysis(args.output,collection,analysis),indent=2))


if __name__=='__main__': main()
