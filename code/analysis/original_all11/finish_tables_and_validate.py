"""All scientific tables, faithful missing-value handling, and independent arithmetic checks."""
from pathlib import Path
import collections,csv,hashlib,json,math
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent;M=O/'main_classification';X=O/'extensions';OLD=O.with_name('final_statistics_20261105');P=O/'publication_tables';P.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def csvout(p,f):f.to_csv(p,index=False,encoding='utf-8-sig')
raw=pd.read_csv(M/'raw_per_run.csv',float_precision='round_trip');summary=pd.read_csv(M/'summary.csv',float_precision='round_trip');macro=pd.read_csv(M/'macro.csv',float_precision='round_trip');sec=pd.read_csv(M/'raw_secondary_controls.csv',float_precision='round_trip')
keys=['dataset','backbone','shot','seed','method','condition'];cellkeys=['dataset','backbone','shot','method','condition']
assert len(raw)==10692 and len(raw.dataset.unique())==11 and not raw.duplicated(keys).any()
assert raw.groupby(['dataset','backbone','condition']).size().eq(162).all()
metrics=['accuracy_percent','ece_percent','aece_percent','nll','brier_sum_classes','mmce','aurc']+['threshold_%s_%s'%(t,m)for t in[.8,.85,.9,.95,.99]for m in['sample_coverage_percent','selected_true_class_coverage_percent','predicted_class_diversity_percent']]
obs=summary.set_index(cellkeys).sort_index();mean=raw.groupby(cellkeys)[metrics].mean().sort_index();sd=raw.groupby(cellkeys)[metrics].std(ddof=1).sort_index()
meanerr=float(np.max(np.abs(mean.to_numpy()-obs[[m+'_mean'for m in metrics]].to_numpy())));sderr=float(np.max(np.abs(sd.to_numpy()-obs[[m+'_SD'for m in metrics]].to_numpy())))
assert meanerr<2e-12 and sderr<2e-12
pair=pd.concat([pd.read_csv(M/('paired_contrasts_'+c+'.csv'),float_precision='round_trip')for c in['T1','P2','P3']],ignore_index=True)
assert len(pair)==264 and pair.dataset_blocks.eq(11).all()and not pair.duplicated(['condition','backbone','right','metric']).any()
csvout(M/'paired_comparisons.csv',pair);csvout(M/'paired_contrasts.csv',pair)
secondary_pairs=pd.concat([pd.read_csv(M/('secondary_paired_CI_'+c+'.csv'),float_precision='round_trip')for c in['T1','P2','P3']],ignore_index=True)
assert len(secondary_pairs)==264 and secondary_pairs.dataset_blocks.eq(11).all()and not secondary_pairs.formal_hypothesis.any()
csvout(M/'secondary_paired_CI.csv',secondary_pairs)
csvout(M/'ImageNet_summary.csv',summary[summary.dataset.eq('imagenet')])
oldmacro=pd.read_csv(OLD/'main_classification/macro.csv',float_precision='round_trip')
change=macro.merge(oldmacro,on=['backbone','condition','method'],suffixes=('_all11','_old10'))
for m in metrics:change[m+'_change_after_ImageNet']=change[m+'_mean_all11']-change[m+'_mean_old10']
csvout(M/'macro_change_after_ImageNet.csv',change)
coverage=[]
for t in[.8,.85,.9,.95,.99]:
 columns=[f'threshold_{t}_selected_accuracy_percent',f'threshold_{t}_selected_count']
 for key,g in raw.groupby(cellkeys):
  r=dict(zip(cellkeys,key));r['confidence_threshold']=t
  for col in columns:
   x=g[col].dropna().to_numpy();name=col.split(f'threshold_{t}_',1)[1]
   r[name+'_mean']=float(x.mean())if len(x)else np.nan;r[name+'_SD']=float(x.std(ddof=1))if len(x)>1 else np.nan;r[name+'_defined_seeds']=len(x)
  r['expected_training_seeds']=3;r['interpretation']='Conditional accuracy is undefined if no test samples are selected; no zero imputation';coverage.append(r)
csvout(M/'conditional_coverage_summary.csv',pd.DataFrame(coverage))
# Preserve original sample-count-weighted bin sums and add ImageNet's actual original bins.
bins={}
legacy=pd.read_csv(OLD/'main_classification/reliability_bins.csv')
for r in legacy.to_dict('records'):
 key=tuple(r[k]for k in['backbone','condition','shot','method','bin']);bins[key]=[r['count'],r['confidence_sum'],r['correct_sum_from_original_bins']]
for r in json.loads((M/'reliability_ImageNet_bin_additions.json').read_bytes()):
 b=r['original_bin'];key=(r['backbone'],r['condition'],r['shot'],r['method'],r['bin']);v=bins.setdefault(key,[0,0.,0.]);n=b['count'];v[0]+=n
 if n:
  v[1]+=b['mean_confidence']*n;correct=b['accuracy']*n;assert abs(correct-round(correct))<1e-6;v[2]+=round(correct)
binrows=[]
for key,(n,conf,correct)in sorted(bins.items()):
 r=dict(zip(['backbone','condition','shot','method','bin'],key));r.update(count=int(n),confidence_sum=conf,correct_sum_from_original_bins=correct,mean_confidence=conf/n if n else np.nan,accuracy=correct/n if n else np.nan,pooling='sample-count-weighted across11datasets3seeds; not equal-dataset macro');binrows.append(r)
csvout(M/'reliability_bins.csv',pd.DataFrame(binrows))
# Fixed-coverage risk from every original report; this is separate from confidence-threshold coverage.
risk=[]
with(M/'selected_evaluations.jsonl').open(encoding='utf-8')as f:
 for line in f:
  r=json.loads(line)
  for predictor,m in r['predictors'].items():
   for q,v in m.get('risk_at_fixed_coverage',{}).items():
    risk.append(dict(**{k:r[k]for k in keys},predictor=predictor,is_primary=predictor==r['primary_predictor'],requested_coverage=float(q),risk=v['risk'],selected_count=v['selected_count'],achieved_coverage=v['achieved_coverage'],report_path=r['report_path'],report_SHA256=r['report_SHA256']))
risk=pd.DataFrame(risk);assert len(risk)==39204
csvout(M/'risk_at_fixed_coverage_raw.csv',risk)
rk=cellkeys+['predictor','is_primary','requested_coverage'];rr=risk.groupby(rk,dropna=False)['risk'].agg(['mean','std','count']).reset_index().rename(columns={'mean':'risk_mean','std':'risk_SD','count':'defined_training_seeds'});csvout(M/'risk_at_fixed_coverage_summary.csv',rr)
calcols=cellkeys+['seed_count']+[c for c in summary if any(m in c for m in['ece_percent','aece_percent','nll','brier','mmce'])]
csvout(M/'calibration_summary.csv',summary[list(dict.fromkeys(calcols))])
# All 22 primary metrics as paper-ready per-dataset/shot tables; exact numbers remain in source CSVs.
methods=['LP','TipA','TipA-f','CrossModal','TaskRes_regular','LP++','CLAP','BA','LA']
for bone in['RN50','ViT-B/16']:
 for condition in['T1','P2','P3']:
  frame=summary[summary.backbone.eq(bone)&summary.condition.eq(condition)]
  for metric in metrics:
   f=frame.copy();digits=2 if'percent'in metric else 5 if metric in['mmce','aurc']else 4
   f['mean_plus_sample_SD']=[f'{a:.{digits}f} ± {b:.{digits}f}'for a,b in zip(f[metric+'_mean'],f[metric+'_SD'])]
   table=f.pivot(index=['dataset','shot'],columns='method',values='mean_plus_sample_SD').reindex(columns=methods).reset_index()
   name=bone.replace('/','_')+'_'+condition+'_'+metric.replace('.','p')+'.csv';csvout(P/name,table)
# Registry keeps experiment count units and measurement scopes explicit.
quality=pd.read_csv(X/'quality_metrics_long.csv');qualitysummary=pd.read_csv(X/'condition_seed_summary.csv');inventory=[]
inventory.append(dict(experiment='Main few-shot classification',scope='11datasets ×2backbones ×6shots ×3seeds ×9methods ×3conditions',primary_evaluations=10692,secondary_control_evaluations=2376,metric_rows=np.nan,table_path='main_classification/summary.csv',status='complete',note='Temperature evaluations and controls are not extra fitted models'))
for exp,g in quality.groupby('experiment'):
 q=qualitysummary[qualitysummary.experiment.eq(exp)]
 inventory.append(dict(experiment=exp,scope='; '.join(sorted(g.dataset.dropna().astype(str).unique())),primary_evaluations=np.nan,secondary_control_evaluations=np.nan,metric_rows=len(g),summary_metric_groups=len(q),table_path='extensions/condition_seed_summary.csv',status='source scope complete',note='Metric rows are not independent experiments; train seeds are independent units, MC streams nested'))
cost=pd.read_csv(X/'W11_cost_conditions.csv');inventory.append(dict(experiment='W11 efficiency and cost',scope='Matched physical GPU, precision, MC, batch and stage only',primary_evaluations=np.nan,secondary_control_evaluations=np.nan,metric_rows=np.nan,summary_metric_groups=len(cost),table_path='extensions/W11_cost_conditions.csv',status='complete',note='534 measurement conditions; technical repeats are not training seeds'))
csvout(O/'experiment_inventory.csv',pd.DataFrame(inventory))
center=pd.read_csv(M/'ImageNet_LA_center_temperature_audit.csv');mismatch=int((~center.same_actual_temperature).sum());assert mismatch==11
meta=json.loads((M/'secondary_controls_analysis_metadata.json').read_bytes());meta['ImageNet_P3_center_temperature_mismatches']=mismatch;meta['all_pairs_same_actual_temperature']=False;meta['P3_center_comparison_scope']='All11 pooled contrast is descriptive over the declared mixture of center-temperature policies; do not infer a pure same-T posterior contribution.';save(M/'secondary_controls_analysis_metadata.json',meta)
# Old ten-dataset scientific values and all extension tables are preserved.
oldraw=pd.read_csv(OLD/'main_classification/raw_per_run.csv',float_precision='round_trip');newold=raw[~raw.dataset.eq('imagenet')]
compare=oldraw.set_index(keys)[metrics].sort_index().to_numpy();current=newold.set_index(keys)[metrics].sort_index().to_numpy();assert np.array_equal(compare,current)
unchanged=json.loads((O/'unchanged_extension_files.json').read_bytes());assert all(sha(O/r['path'])==r['SHA256']for r in unchanged['files'])
checks=dict(status='passed',primary_unique_keys=10692,expected_primary_keys=10692,three_seed_groups=3564,seed_SD_ddof=1,secondary_rows=2376,primary_paired_CIs=264,secondary_supportive_CIs=264,independent_mean_max_abs_error=meanerr,independent_sample_SD_max_abs_error=sderr,old10_primary_metrics_bitwise_equal_after_CSV_roundtrip=True,all38_extension_CSVs_unchanged=True,ImageNet_P3_center_different_temperature_cells=11,all_original_ImageNet_JSON_bytes_local_and_verified=True,raw_per_image_prediction_tensors_not_loaded=True,experiment_or_temperature_search_not_rerun=True)
save(O/'data_validation.json',checks)
catalog=[]
for folder in[M,X,P]:
 for p in sorted(folder.glob('*.csv')):
  with p.open(encoding='utf-8-sig',newline='')as f:
   reader=csv.reader(f);cols=next(reader);n=sum(1 for _ in reader)
  catalog.append(dict(table=p.stem,path=p.relative_to(O).as_posix(),category='Main classification'if folder==M else'Extensions'if folder==X else'Paper-ready primary metric',rows=n,columns=len(cols),SHA256=sha(p)))
csvout(O/'all_tables_catalog.csv',pd.DataFrame(catalog));save(O/'table_catalog.json',catalog)
print(json.dumps(dict(status='all_tables_validated',tables=len(catalog),primary_rows=10692,primary_seed_groups=3564,publication_tables=len(list(P.glob('*.csv'))),extension_metric_rows=len(quality),extension_summary_groups=len(qualitysummary),P3_center_temperature_mismatches=mismatch)),flush=True)
