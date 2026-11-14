"""Training-seed summaries. Original statistics.py supplies SD and bundle inference."""
from pathlib import Path
import csv,hashlib,importlib.util,json,sys
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent;W=O.parents[2]
spec=importlib.util.spec_from_file_location('original_statistics',W/'revision_benchmark_v3/statistics.py')
st=importlib.util.module_from_spec(spec);spec.loader.exec_module(st)
G=['experiment','domain','dataset','backbone','shot','condition','method','predictor','temperature_condition','MC','ood_set','score','corruption','severity','metric','unit']
RNG=np.random.default_rng(20261030);IND=RNG.integers(3,size=(10000,3))

def write(name,rows):
    if isinstance(rows,pd.DataFrame):rows.to_csv(O/name,index=False,encoding='utf-8-sig');return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with (O/name).open('w',newline='',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)

def scalar_ci(values):
    a=np.asarray(values,dtype=float)
    s=st.summarize_runs(a,allow_incomplete=True)
    lo,hi=np.quantile(a[IND].mean(axis=1),[.025,.975])if len(a)==3 else(None,None)
    return dict(mean=s['mean'],sample_SD=s['sample_SD'],CI95_low=lo,CI95_high=hi,
        training_seed_count=len(a),expected_training_seed_count=3,complete_training_seeds=len(a)==3,
        uncertainty='observed_training_seed_percentile_bootstrap_10000'if len(a)==3 else'incomplete_seed_set_no_CI',
        seed_values_json=json.dumps(a.tolist()),SD_ddof=1)

def main():
    d=pd.read_csv(O/'quality_metrics_long.csv',dtype=str,keep_default_na=False);d['value']=d['value'].astype(float)
    assert d['source_SHA256'].str.fullmatch('[0-9a-f]{64}').all()
    # Repeated MC streams are nested observations of a trained model, never new models.
    seeded=d[d.training_seed!=''].copy();fixed=d[d.training_seed==''].copy()
    ss=seeded.groupby(G+['training_seed'],dropna=False,sort=False).agg(value=('value','mean'),
        nested_MC_observations=('value','size'),source_count=('source_path','nunique')).reset_index()
    assert ss['training_seed'].isin(['1','2','3']).all()
    rows=[]
    for key,q in ss.groupby(G,dropna=False,sort=False):
        q=q.sort_values('training_seed');r=dict(zip(G,key));r.update(scalar_ci(q.value.to_numpy()))
        r.update(independent_unit='training/support_seed',nested_MC_observations_min=int(q.nested_MC_observations.min()),
            nested_MC_observations_max=int(q.nested_MC_observations.max()),MC_streams_averaged_within_seed=bool(q.nested_MC_observations.max()>1))
        rows.append(r)
    for key,q in fixed.groupby(G,dropna=False,sort=False):
        assert len(q)==1,(key,len(q))
        r=dict(zip(G,key));r.update(mean=float(q.value.iloc[0]),sample_SD=None,CI95_low=None,CI95_high=None,
            training_seed_count=0,expected_training_seed_count=0,complete_training_seeds=None,uncertainty='single_frozen_encoder_descriptive_only',
            independent_unit='frozen_encoder_no_training_seed',seed_values_json='[]',nested_MC_observations_min=0,nested_MC_observations_max=0,
            MC_streams_averaged_within_seed=False,SD_ddof=1);rows.append(r)
    summary=pd.DataFrame(rows);write('condition_seed_summary.csv',summary)
    write('training_seed_values.csv',ss)
    # Six OOD sets are one trained-model bundle; do not turn six datasets into K=18.
    og=[k for k in G if k!='ood_set'];macro=[]
    for key,q in ss[ss.domain=='OOD'].groupby(og,dropna=False,sort=False):
        if q.ood_set.nunique()!=6 or len(q)!=18:continue
        a=q.pivot(index='training_seed',columns='ood_set',values='value').sort_index().to_numpy()
        s=st.ood_seed_bundle_summary(a);r=dict(zip(og,key));r.update(scalar_ci(a.mean(axis=1)))
        r.update(OOD_set_count=6,OOD_sets_json=json.dumps(sorted(q.ood_set.unique())),
            independent_unit='training_seed_six_OOD_set_bundle',uncertainty='seed_bundle_bootstrap_fixed_six_set_panel_10000')
        macro.append(r)
    write('OOD_six_set_bundle_summary.csv',macro)
    contrasts=[]
    def paired_id(experiment,left,right,condition=None,right_condition=None,right_experiment=None):
        a=ss[(ss.experiment==experiment)&(ss.domain=='ID')&(ss.predictor==left)]
        if condition is not None:a=a[a.condition==condition]
        b=ss[(ss.experiment==(right_experiment or experiment))&(ss.domain=='ID')&(ss.predictor==right)]
        if right_condition is not None:b=b[b.condition==right_condition]
        keys=['dataset','backbone','shot','training_seed','metric']
        for g,x in a.groupby(['dataset','backbone','shot','condition','metric'],sort=False):
            dataset,bone,shot,cond,metric=g
            if metric not in('accuracy_percent','ece_percent','nll','aurc'):continue
            y=b[(b.dataset==dataset)&(b.backbone==bone)&(b.shot==shot)]
            if right_condition is None:y=y[y.condition==cond]
            x=x.sort_values('training_seed');y=y.sort_values('training_seed')
            y=y[y.metric==metric]
            if len(x)!=3 or len(y)!=3 or list(x.training_seed)!=list(y.training_seed):continue
            diff=x.value.to_numpy()-y.value.to_numpy();r=dict(experiment=experiment,domain='ID',dataset=dataset,backbone=bone,shot=shot,
                condition=cond,left=left,right=right,right_condition=right_condition or cond,metric=metric,
                multiplicity='supportive_CI_only',comparison_direction='left_minus_right')
            s=scalar_ci(diff);r.update(s);r['point_difference']=r.pop('mean');r.update(st.exact_signflip(diff));contrasts.append(r)
    for right in('A_nonlinear_center','B_linearized_center','C_nonlinear_posterior'):
        paired_id('W01_W02','D_linearized_posterior',right)
    paired_id('SigLIP','LA','CLAP');paired_id('SigLIP','LA','BA_logit_mean');paired_id('SigLIP','LA','deterministic_same_LA_center')
    for e in('W04','W07a'):
        baseline='original_text_L2on_baseline'if e=='W04'else'W07_train_A20_baseline'
        for cond in sorted(ss[ss.experiment==e].condition.unique()):
            if cond!=baseline:paired_id(e,'LA','LA',condition=cond,right_condition=baseline)
    for cond in sorted(ss[ss.experiment=='W05'].condition.unique()):
        if cond!='lambda_10000.0':paired_id('W05','LA_linearized_L1000','LA_linearized_L1000',condition=cond,right_condition='lambda_10000.0')
    def paired_ood(experiment,left,right,condition='T1',right_experiment=None,right_condition=None,family='supportive_CI_only',bone='RN50'):
        a=ss[(ss.experiment==experiment)&(ss.domain=='OOD')&(ss.backbone==bone)&(ss.predictor==left)&(ss.condition==condition)]
        b=ss[(ss.experiment==(right_experiment or experiment))&(ss.domain=='OOD')&(ss.backbone==bone)&(ss.predictor==right)&(ss.condition==(right_condition or condition))]
        for score in ('msp','negative_predictive_entropy'):
            for metric in('auroc','fpr95'):
                aa=a[(a.score==score)&(a.metric==metric)];bb=b[(b.score==score)&(b.metric==metric)]
                if len(aa)!=18 or len(bb)!=18:continue
                aa=aa.pivot(index='training_seed',columns='ood_set',values='value').sort_index().sort_index(axis=1)
                bb=bb.pivot(index='training_seed',columns='ood_set',values='value').sort_index().sort_index(axis=1)
                assert aa.index.equals(bb.index)and aa.columns.equals(bb.columns)
                s=st.paired_ood_bundle_bootstrap(aa.to_numpy(),bb.to_numpy())
                r=dict(experiment=experiment,domain='OOD',dataset='cifar10',backbone=bone,condition=condition,left=left,right=right,
                    right_condition=right_condition or condition,right_experiment=right_experiment or experiment,metric=metric,score=score,
                    multiplicity=family if score=='msp'else'supportive_CI_only',comparison_direction='left_minus_right',
                    point_difference=s['point_difference_left_minus_right'],CI95_low=s['CI95_percentile'][0],CI95_high=s['CI95_percentile'][1],
                    training_seed_count=3,OOD_set_count=6,n_bootstrap=10000,uncertainty=s['resampling'],
                    resample_indices_SHA256=s['resample_indices_sha256'],two_sided_exact_p=s['seed_level_signflip']['two_sided_exact_p'],
                    minimum_two_sided_p=.25,per_seed_difference_json=json.dumps(s['seed_level_signflip']['all_block_differences']))
                contrasts.append(r)
    for right in('CLAP','BA_logit_mean'):paired_ood('main_OOD','LA',right,family='original_OOD_MSP_four_tests_Holm')
    for bone in('RN50','ViT-B/16'):
        for right in('A_nonlinear_center','B_linearized_center','C_nonlinear_posterior'):
            paired_ood('OOD_four_predictors','D_linearized_posterior',right,bone=bone)
    paired_ood('W03W05_OOD','LA','LA',condition='W03_classblock',right_condition='W03_diag')
    for cond in [x for x in ss[ss.experiment=='W03W05_OOD'].condition.unique()if x.startswith('W05_')]:
        paired_ood('W03W05_OOD','LA','LA',condition=cond,right_experiment='new_OOD_original_baseline',right_condition='original_lambda10000')
    for cond in ss[ss.experiment=='W04_OOD'].condition.unique():
        paired_ood('W04_OOD','LA','LA',condition=cond,right_experiment='new_OOD_original_baseline',right_condition='original_lambda10000')
    for pred in('CLAP','BA_logit_mean','LA','deterministic_same_LA_center'):
        paired_ood('OOD_posthoc',pred,pred,condition='heldout_output_TS',right_condition='T1')
    paired_ood('OOD_ensemble3','CLAP_ensemble3','CLAP',condition='ensemble3',right_experiment='main_OOD',right_condition='T1')
    # Exactly four predeclared MSP comparisons; entropy/component/TS remain supportive.
    fam=[r for r in contrasts if r.get('multiplicity')=='original_OOD_MSP_four_tests_Holm']
    assert len(fam)==4
    for r,a in zip(fam,st.holm_adjust([r['two_sided_exact_p']for r in fam])):r['Holm_adjusted_p']=a;r['family_size']=4
    for r in contrasts:
        if r['multiplicity']=='supportive_CI_only':
            for k in('two_sided_exact_p','minimum_two_sided_p','minimum_two_sided_p','blocks','enumerated_sign_patterns','null_assumption','three_block_minimum_possible_two_sided_p'):
                r.pop(k,None)
    write('matched_contrasts.csv',contrasts)
    catalog=[]
    names={10:'Predictive components and linearization',11:'Curvature structures and prior precision',12:'Prior, augmentation and training duration',
        13:'Monte Carlo convergence with nested streams',14:'OOD scores, calibration and ensemble',15:'Controlled efficiency costs by hardware and protocol',
        16:'SigLIP transfer',17:'Paired corruption robustness'}
    for i,title in names.items():
        stem='F'+str(i)+'_'+{10:'components',11:'curvature_lambda',12:'prior_augmentation',13:'MC_convergence',14:'OOD_calibration',15:'efficiency_costs',16:'SigLIP',17:'corruptions'}[i]
        catalog.append(dict(id='F'+str(i),title=title,png=str(O/(stem+'.png')),pdf=str(O/(stem+'.pdf')),svg=str(O/(stem+'.svg')),
            source_tables=['condition_seed_summary.csv','OOD_six_set_bundle_summary.csv','matched_contrasts.csv']if i!=15 else['W11_cost_conditions.csv','W11_measurements_long.csv'],
            status='pending_render',statistical_unit='independent_training_seed_K3; MC_streams_nested; OOD_sets_bundled'if i!=15 else'physical_GPU_and_protocol_specific_controlled_cost_condition',
            caption='Mean and sample SD across three independently trained/support-seeded models. Supportive comparisons do not claim significance.',
            limitations='K=3 has low inferential power; minimum two-sided exact seed signflip p=.25. Test-image uncertainty is separate.'if i!=15 else'No cross-GPU pooled speed ranking; missing/resource-NA values remain NA.'))
    (O/'figure_catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
    meta=dict(schema='EXTENSION_STATISTICS_V1',source_rows=len(d),seed_condition_rows=len(ss),summary_rows=len(summary),
        incomplete_seed_groups=int(((summary.training_seed_count>0)&(summary.training_seed_count!=3)).sum()),
        OOD_bundle_summary_rows=len(macro),contrast_rows=len(contrasts),bootstrap_repetitions=10000,bootstrap_seed=20261030,
        statistics_source=str(W/'revision_benchmark_v3/statistics.py'),statistics_SHA256=hashlib.sha256((W/'revision_benchmark_v3/statistics.py').read_bytes()).hexdigest(),
        MC_stream_policy='Average streams within each training seed before training-seed summaries and contrasts; never K9.',
        OOD_policy='Six sets bundled within trained seed. Paired contrasts crossed-resample global seed bundles and OOD set blocks.',
        zero_shot_policy='No seed SD/CI is invented for one frozen encoder.',undefined_metric_policy='Not zero-filled. Incomplete seed counts are explicit.')
    (O/'statistics_manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))

if __name__=='__main__':main()
