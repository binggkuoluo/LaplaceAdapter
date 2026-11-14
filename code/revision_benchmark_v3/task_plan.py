"""Generate dependency-bound task manifests only. There is no executor here."""
import argparse
import collections
import itertools
import json
from pathlib import Path

from .data import canonical_hash
from .protocol import ROOT, load_protocol, role_seeds

HANDLERS = {
    'bank':'revision_benchmark_v3.build_bank.main',
    'OOD_feature_bank':'revision_benchmark_v3.feature_partitions.extract_partition',
    'corruption_feature_bank':'revision_benchmark_v3.feature_partitions.extract_partition',
    'fit':'revision_benchmark_v3.training.fit', 'cache':'revision_benchmark_v3.training.fit',
    'evaluate':'revision_benchmark_v3.evaluation.evaluate_run',
    'temperature':'revision_benchmark_v3.evaluation.evaluate_run',
    'zero_shot':'revision_benchmark_v3.reference_driver.zero_shot',
    'zero_shot_OOD':'revision_benchmark_v3.reference_driver.zero_shot',
    'TS':'revision_benchmark_v3.evaluation.export_output_temperature_phase',
    'OOD_TS':'revision_benchmark_v3.evaluation.export_output_temperature_phase',
    'evaluation_for_TS':'revision_benchmark_v3.evaluation.evaluate_run',
    'OOD_session':'revision_benchmark_v3.evaluation.evaluate_run',
    'ensemble_OOD':'revision_benchmark_v3.reference_driver.saved_ensemble',
    'four_predictors':'revision_benchmark_v3.ablation_runner.run_operation',
    'curvature':'revision_benchmark_v3.ablation_runner.run_operation',
    'curvature_weight':'revision_benchmark_v3.ablation_runner.run_operation',
    'posterior_precision':'revision_benchmark_v3.ablation_runner.run_operation',
    'MC_prefix':'revision_benchmark_v3.ablation_runner.run_operation',
    'duration':'revision_benchmark_v3.ablation_runner.run_operation',
    'OOD_MC_prefix':'revision_benchmark_v3.session_prefix.run_prefix_session',
    'benchmark':'revision_benchmark_v3.controlled_efficiency.run_head_cost',
    'full_session_cost':'revision_benchmark_v3.controlled_efficiency.run_head_cost',
    'controlled_fit_cost':'revision_benchmark_v3.controlled_efficiency.run_fit_cost',
    'posterior_cost':'revision_benchmark_v3.controlled_efficiency.run_posterior_cost',
    'scale_cost':'revision_benchmark_v3.controlled_efficiency.run_scale_cost',
    'MC_cost':'revision_benchmark_v3.controlled_efficiency.run_head_cost',
    'corruption_session':'revision_benchmark_v3.corruption_evaluation.evaluate_corruptions',
}


def _machine(operation,key):
    if operation in ('benchmark','full_session_cost','controlled_fit_cost','posterior_cost','scale_cost','MC_cost'):
        return 'LA2'
    if 'OOD' in operation or key.get('scope')=='OOD': return 'LA4'
    if key.get('backbone') in ('ViT-B/16','SigLIP-base-patch16-224'): return 'LA3'
    if operation in ('bank','fit','cache','evaluate','temperature','zero_shot','TS') and key.get('condition','main') in ('main','T1','historical_shared','explicit_RN50_transfer') and key.get('scope','classification')=='classification':
        return 'LA1'
    return 'LA2'


def build_plan():
    p=load_protocol(); tasks=[]; by_key={}; fit_ids={}; bank_ids={}
    def add(operation, key, deps=(), **settings):
        identity=dict(operation=operation,key=key)
        task_id=operation+'-'+canonical_hash(identity)[:20]
        if task_id in by_key:
            if by_key[task_id]['settings']!=settings or by_key[task_id]['depends_on']!=list(deps):
                raise ValueError('Conflicting definitions of the same logical task')
            return task_id
        row=dict(task_id=task_id,operation=operation,key=key,depends_on=list(deps),settings=settings,
                 launch_authorized=False,readiness='requires_asset_and_implementation_binding',
                 output_relative='runs_v3/'+task_id,planned_machine=_machine(operation,key),
                 implementation_handler=HANDLERS.get(operation),
                 scientific_evidence_complete=False,real_GPU_acceptance_complete=False)
        by_key[task_id]=row; tasks.append(row); return task_id
    def bank(dataset,backbone,shot,seed,scope='classification'):
        if scope=='OOD': seed=1  # full-ID split/views are shared; only fitting streams vary.
        k=(dataset,backbone,shot,seed,scope)
        if k not in bank_ids:
            bank_ids[k]=add('bank',dict(dataset=dataset,backbone=backbone,shot=shot,seed=seed,scope=scope),
                            original_IDs_must_be_shared_between_methods_and_backbones=True,
                            actual_manifest_path=None,actual_manifest_SHA256=None,bank_path=None,
                            feature_views=20,feature_view_seed=1001,
                            include_validation=dataset in ('caltech101','eurosat','sun397') or scope=='OOD',
                            calibration_policy='100_per_class_from_5k_reserve' if scope=='OOD' else
                                ('min_16_and_minimum_actual_source_val_class_count' if dataset in ('caltech101','eurosat','sun397') else None),
                            cifar_template='a photo of a {}.' if dataset=='cifar10' else None)
        return bank_ids[k]
    def fit(dataset,backbone,shot,seed,method,condition='main',scope='classification',**options):
        k=(dataset,backbone,shot,seed,method,condition,scope)
        if k not in fit_ids:
            b=bank(dataset,backbone,shot,seed,scope)
            member=options.pop('ensemble_member',0)
            fit_ids[k]=add('cache' if method=='TipA' else 'fit',
                          dict(dataset=dataset,backbone=backbone,shot=shot,seed=seed,method=method,condition=condition,scope=scope),
                          [b],profile_variant=options.pop('profile_variant','main'),
                          seeds=role_seeds(seed,member=member),**options)
        return fit_ids[k]
    main=p['matrix']
    for ds,bb,sh,s,m in itertools.product(main['datasets'],['RN50','ViT-B/16'],main['shots'],main['outer_seeds'],main['methods']):
        f=fit(ds,bb,sh,s,m)
        add('evaluate',dict(dataset=ds,backbone=bb,shot=sh,seed=s,method=m,condition='T1'),[f],
            temperature=1.,MC=1000,save_all_class_probabilities=True,all_coverage_metrics=True)
    for ds,bb in itertools.product(main['datasets'],['RN50','ViT-B/16']):
        b=bank(ds,bb,1,1)
        add('zero_shot',dict(dataset=ds,backbone=bb),[b],no_independent_seed_replicates=True)
    registry=json.loads((ROOT/'execution_tracking/historical_temperature_registry_20261030.json').read_text(encoding='utf-8'))
    known=[r for r in registry['exact_backbone_records'] if r['backbone']=='RN50' and r['temperature'] is not None]
    for row,bb,m in itertools.product(known,['RN50','ViT-B/16'],main['methods']):
        ds,sh,s=row['dataset'],row['shot'],row['seed']
        f=fit(ds,bb,sh,s,m)
        add('temperature',dict(dataset=ds,backbone=bb,shot=sh,seed=s,method=m,
                               condition='historical_shared' if bb=='RN50' else 'explicit_RN50_transfer'),[f],
            temperature=row['temperature'],source_record=row,
            temperature_position='method_specific_per_draw_before_aggregation_not_output_TS')
    mech=list(itertools.product(['caltech101','eurosat','sun397'],[1,16],[1,2,3]))
    for ds,sh,s in mech:
        f=fit(ds,'RN50',sh,s,'LA')
        add('four_predictors',dict(dataset=ds,shot=sh,seed=s,backbone='RN50'),[f],MC=1000,same_actual_delta=True)
        for init,l2 in [('text',0.),('random_normmatched',1.),('random_normmatched',0.)]:
            condition='W04_'+init+'_L2_'+str(l2)
            af=fit(ds,'RN50',sh,s,'LA',condition,profile_variant='ablation',
                   adapter_options=dict(initialization=init,training_l2_weight=l2,initialization_seed=role_seeds(s)['initialization_seed']))
            add('evaluate',dict(scope='W04',dataset=ds,shot=sh,seed=s,condition=condition),[af],temperature=1.,MC=1000)
        for precision in p['posterior']['sensitivity_lambda']:
            add('posterior_precision',dict(dataset=ds,shot=sh,seed=s,lambda_post=precision),[f],reuse_base_curvature=True,MC=1000)
        for m,r in itertools.product(['BA','LA'],range(3)):
            mf=fit(ds,'RN50',sh,s,m)
            add('MC_prefix',dict(dataset=ds,shot=sh,seed=s,method=m,MC_repeat=r),[mf],
                MC_grid=p['MC']['grid'],seeds=role_seeds(s,mc_repeat=r),one_maximum_draw_path=True)
    for ds,s in itertools.product(['caltech101','eurosat','sun397'],[1,2,3]):
        f=fit(ds,'RN50',32,s,'LA')
        add('four_predictors',dict(dataset=ds,shot=32,seed=s,backbone='RN50'),[f],MC=1000,same_actual_delta=True,boundary_check=True)
    for s in [1,2,3]:
        f=fit('eurosat','RN50',2,s,'LA')
        add('four_predictors',dict(dataset='eurosat',shot=2,seed=s,backbone='RN50'),[f],
            MC=1000,same_actual_delta=True,extreme_shot_W02=True)
        for precision in p['posterior']['sensitivity_lambda']:
            add('posterior_precision',dict(dataset='eurosat',shot=2,seed=s,lambda_post=precision),[f],reuse_base_curvature=True,MC=1000)
        for m,r in itertools.product(['BA','LA'],range(3)):
            mf=fit('eurosat','RN50',2,s,m)
            add('MC_prefix',dict(dataset='eurosat',shot=2,seed=s,method=m,MC_repeat=r),[mf],
                MC_grid=p['MC']['grid'],seeds=role_seeds(s,mc_repeat=r),one_maximum_draw_path=True)
    for ds,sh,s in itertools.product(['eurosat','dtd'],[1,16],[1,2,3]):
        f=fit(ds,'RN50',sh,s,'LA')
        structures=['diag','classblock','full','classblock_marginal_diag','top3_diag_no_clip','legacy_top3_cap'] if ds=='eurosat' else ['diag','classblock']
        for st in structures:
            add('curvature',dict(dataset=ds,shot=sh,seed=s,structure=st),[f],factor_dtype='float64',lambda_post=10000.,MC=1000,
                FP64_top3_cap_bridge_not_frozen_FP32_reference=st=='legacy_top3_cap')
    for sh,s in itertools.product([1,16],[1,2,3]):
        f=fit('eurosat','RN50',sh,s,'LA')
        for a in [1,5,10]:
            af=fit('eurosat','RN50',sh,s,'LA','W07_train_A'+str(a),profile_variant='ablation',train_view_count=a)
            add('evaluate',dict(scope='W07_train_views',shot=sh,seed=s,A=a),[af],alpha_reference_views=20,posterior_views=20)
        for a,w in itertools.product([1,5,10,20],['sum','per_original_mean']):
            add('curvature_weight',dict(shot=sh,seed=s,A=a,weighting=w),[f],fixed_training_center=True)
        for epoch in [100,200]:
            add('duration',dict(shot=sh,seed=s,epoch=epoch),[f],checkpoint_name='fit_epoch_%04d.pt'%epoch,schedule_Tmax=300)
    for ds,sh,s in mech:
        for m,var in [('TipA-f','native_optimizer'),('TaskRes_regular','native_optimizer'),('LP++','fixed_view0'),('CLAP','flatbank_proxy'),('LA','flatbank_proxy')]:
            f=fit(ds,'RN50',sh,s,m,var,profile_variant=var)
            add('evaluate',dict(scope='recipe_control',dataset=ds,shot=sh,seed=s,method=m,variant=var),[f],temperature=1.,MC=1000)
    for sh,s in itertools.product([1,16],[1,2,3]):
        f=fit('imagenet','RN50',sh,s,'CrossModal','class_mean_text',profile_variant='class_mean_text')
        add('evaluate',dict(scope='text_pool_control',shot=sh,seed=s),[f],temperature=1.,MC=1000)
    for ds,bb,sh,s in itertools.product(['caltech101','eurosat','sun397'],['RN50','ViT-B/16'],[1,16],[1,2,3]):
        for m in ['CLAP','BA','LA']:
            f=fit(ds,bb,sh,s,m)
            cal=add('evaluation_for_TS',dict(dataset=ds,backbone=bb,shot=sh,seed=s,method=m,condition='T1_calibration_collection'),[f],
                include_calibration=True,temperature=1.,MC=1000,separate_evaluation_directory=True)
            add('TS',dict(dataset=ds,backbone=bb,shot=sh,seed=s,method=m),[cal],
                calibration_source='disjoint_source_val',per_class_cap=16,T_bounds=[.05,10.],output_TS=True)
    idbank=bank('cifar10','RN50',None,1,'OOD')
    ood_features=[]
    for dataset in p['panels']['OOD']['OOD_sets']:
        ood_features.append(add('OOD_feature_bank',dict(dataset=dataset['name'],backbone='RN50'),[idbank],
            count=dataset['count'],source_index_path=None,fixed_IDs_path=None,feature_path=None,
            original_bytes_SHA_required=True,deterministic_test_transform=True))
    for s in [1,2,3]:
        ensemble=[]
        for m in main['methods']:
            f=fit('cifar10','RN50',None,s,m,scope='OOD')
            ev=add('OOD_session',dict(seed=s,method=m,condition='T1'),[f,*ood_features],
                datasets=p['panels']['OOD']['OOD_sets'],MC=1000,global_LA_ID_OOD_draws=True,
                calibration_count=1000,include_calibration=True,automatic_output_TS=False)
            if m in ('CLAP','BA','LA'):
                add('OOD_TS',dict(seed=s,method=m),[ev],
                    calibration_count=1000,output_TS=True,aggregations=['primary']+
                        (['probability_mean'] if m=='BA' else ['deterministic_same_LA_center'] if m=='LA' else []))
            if m=='CLAP': ensemble.append(ev)
        for member in [1,2]:
            mf=fit('cifar10','RN50',None,s,'CLAP','ensemble_member_'+str(member),scope='OOD',ensemble_member=member)
            ensemble.append(add('OOD_session',dict(seed=s,method='CLAP',condition='ensemble_member_'+str(member)),[mf,*ood_features],
                datasets=p['panels']['OOD']['OOD_sets'],MC=1000,include_calibration=True,
                member=member,condition='T1',automatic_output_TS=False))
        add('ensemble_OOD',dict(seed=s,members=3),ensemble,mean_member_probabilities=True,cost_all_members=True)
        b=bank('cifar10','RN50',None,s,'OOD')
        if s==1: add('zero_shot_OOD',dict(dataset='cifar10',backbone='RN50'),[b,*ood_features],datasets=p['panels']['OOD']['OOD_sets'])
    for ds,sh,s,m in itertools.product(['caltech101','eurosat','dtd'],[1,16],[1,2,3],['CLAP','BA','LA']):
        f=fit(ds,'SigLIP-base-patch16-224',sh,s,m,scope='cross_VLM')
        add('evaluate',dict(scope='cross_VLM',dataset=ds,shot=sh,seed=s,method=m),[f],temperature=1.,MC=1000)
    for ds in ['caltech101','eurosat','dtd']:
        b=bank(ds,'SigLIP-base-patch16-224',1,1,'cross_VLM')
        add('zero_shot',dict(scope='cross_VLM',dataset=ds,backbone='SigLIP-base-patch16-224'),[b],
            no_independent_seed_replicates=True)
    for s,m,r in itertools.product([1,2,3],['BA','LA'],range(3)):
        f=fit('cifar10','RN50',None,s,m,scope='OOD')
        add('OOD_MC_prefix',dict(scope='OOD',seed=s,method=m,MC_repeat=r),[f,*ood_features],
            MC_grid=p['MC']['grid'],seeds=role_seeds(s,mc_repeat=r),
            datasets=p['panels']['OOD']['OOD_sets'],actual_maximum_draw_prefixes=True,
            full_session_ID_OOD_draw_scope=True)
    damage_banks={}
    for ds in ['eurosat','caltech101']:
        b=bank(ds,'RN50',1,1)
        damage_banks[ds]=add('corruption_feature_bank',dict(dataset=ds,backbone='RN50'),[b],
            policy=p['panels']['image_corruption'],fixed_test_IDs_from_shared_bank=True,
            source_index_path=None,condition_feature_map=None)
    for ds,sh,s,m in itertools.product(['eurosat','caltech101'],[1,2],[1,2,3],['CLAP','BA','LA']):
        f=fit(ds,'RN50',sh,s,m)
        add('corruption_session',dict(dataset=ds,shot=sh,seed=s,method=m),[f,damage_banks[ds]],
            corruption_policy=p['panels']['image_corruption'],temperature=1.,refit=False)
    for ds,bb,m in itertools.product(['eurosat','sun397'],['RN50','ViT-B/16'],main['methods']):
        f=fit(ds,bb,16,1,m)
        add('benchmark',dict(dataset=ds,backbone=bb,shot=16,seed=1,method=m),[f],
            machine='LA2',exclusive=True,warmup=20,repeats=100,
            latency_batch=1,throughput_logical_batch=256,physical_microbatching_not_yet_implemented=True,
            modes=['feature_to_probability','preprocessed_image_tensor_to_probability'],
            image_encoder_binding_required=True)
        add('full_session_cost',dict(dataset=ds,backbone=bb,shot=16,seed=1,method=m),[f],
            machine='LA2',exclusive=True,repeats=3,MC=1000)
        if m=='LA':
            for op in ('benchmark','full_session_cost'):
                add(op,dict(dataset=ds,backbone=bb,shot=16,seed=1,method='deterministic_same_LA_center'),[f],
                    center_control=True,machine='LA2',exclusive=True,warmup=20,repeats=100 if op=='benchmark' else 3)
    for bb,m,r in itertools.product(['RN50','ViT-B/16'],['CLAP','BA','LA'],[1,2,3]):
        b=bank('eurosat',bb,16,1)
        add('controlled_fit_cost',dict(dataset='eurosat',backbone=bb,shot=16,seed=1,method=m,repeat=r),[b],
            seeds=role_seeds(1),machine='LA2',exclusive=True,includes_LA_posterior=m=='LA',
            repetitions_are_not_training_seeds=True)
    for ds,bb,m,l in itertools.product(['eurosat','sun397'],['RN50','ViT-B/16'],['BA','LA'],p['MC']['grid']):
        f=fit(ds,bb,16,1,m)
        add('MC_cost',dict(dataset=ds,backbone=bb,shot=16,seed=1,method=m,L=l),[f],
            machine='LA2',exclusive=True,mc_sensitivity=True,MC=l,warmup=20,repeats=100,
            independently_executed_not_maximum_prefix_timing=True)
    structured=[t for t in tasks if t['operation']=='curvature']
    for t,r in itertools.product(structured,[1,2,3]):
        add('posterior_cost',dict(**t['key'],repeat=r),t['depends_on'],
            machine='LA2',exclusive=True,structure_settings=t['settings'],
            direct_structure_accumulation=True,repetitions_are_not_training_seeds=True)
    axes={'N':[10,20,40,80,160,320],'C':[10,20,50,100,200,500,1000],
          'd':[256,512,1024],'L':p['MC']['grid']}
    for axis,m in itertools.product(axes,['CLAP','BA','LA','deterministic_same_LA_center']):
        for value in axes[axis]:
            fixed=dict(N=1000 if axis=='C' else 160,C=10,d=512,L=1000,A=20)
            fixed[axis]=value
            add('scale_cost',dict(axis=axis,value=value,method=m),[],
                machine='LA2',exclusive=True,seed=20261030,dimensions=fixed,
                accuracy_or_other_scientific_quality_metrics_allowed=False)
    ids={t['task_id'] for t in tasks}
    assert all(set(t['depends_on'])<=ids for t in tasks)
    main_units=sum(t['operation'] in ('fit','cache') and t['key'].get('scope')=='classification'
                   and t['key']['condition']=='main' for t in tasks)
    assert main_units==3564
    result=dict(schema='LA_V3_TASK_MANIFEST_NON_EXECUTABLE',protocol=p,task_count=len(tasks),
                operation_counts=dict(collections.Counter(t['operation'] for t in tasks)),
                main_method_units=main_units,all_dependencies_exist=True,launch_authorized=False,
                assets_bound=False,real_data_or_weights_loaded=False,tasks=tasks)
    result['manifest_sha256']=canonical_hash(result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',required=True)
    args=parser.parse_args(); path=Path(args.output)
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    result=build_plan(); path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('task_count','main_method_units','operation_counts','launch_authorized')},ensure_ascii=False))


if __name__=='__main__': main()
