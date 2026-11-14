from pathlib import Path
import json,importlib.util,hashlib
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent;W=O.parents[2]
s=importlib.util.spec_from_file_location('st',W/'revision_benchmark_v3/statistics.py');st=importlib.util.module_from_spec(s);s.loader.exec_module(st)
main=pd.read_csv(O.parent/'main_classification/raw_per_run.csv',keep_default_na=False)
main_SHA=hashlib.sha256((O.parent/'main_classification/raw_per_run.csv').read_bytes()).hexdigest()
sig=pd.read_csv(O/'SigLIP_metrics_long.csv',keep_default_na=False)
sig=sig[(sig.method.isin(['LA','BA','CLAP']))&(sig.predictor.isin(['LA','BA_logit_mean','CLAP']))&(sig.domain=='ID')]
rows=[]
for r in sig.to_dict('records'):
 if r['metric']not in('accuracy_percent','ece_percent','nll'):continue
 rows.append(dict(dataset=r['dataset'],backbone='SigLIP-base224',shot=int(r['shot']),seed=int(r['training_seed']),method=r['method'],condition='T1',
     metric=r['metric'],value=r['value'],source_path=r['source_path'],source_SHA256=r['source_SHA256'],reference_report=r['reference_report'],reference_report_SHA256=r['reference_report_SHA256']))
for r in main.to_dict('records'):
 if r['dataset']not in('caltech101','eurosat','dtd')or int(r['shot'])not in(1,16)or r['method']not in('LA','BA','CLAP')or r['condition']!='T1':continue
 for metric in('accuracy_percent','ece_percent','nll'):
  rows.append(dict(dataset=r['dataset'],backbone=r['backbone'],shot=int(r['shot']),seed=int(r['seed']),method=r['method'],condition='T1',
      metric=metric,value=r[metric],source_path=(O.parent/'main_classification/raw_per_run.csv').as_posix(),source_SHA256=main_SHA,reference_report=r.get('report_path',''),reference_report_SHA256=r.get('report_SHA256','')))
d=pd.DataFrame(rows);assert len(d)==486 and not d.duplicated(['dataset','backbone','shot','seed','method','metric']).any()
d.to_csv(O/'SigLIP_CLIP_matched_per_run.csv',index=False,encoding='utf-8-sig')
summary=[]
for key,x in d.groupby(['dataset','backbone','shot','method','metric'],sort=False):
 r=dict(zip(['dataset','backbone','shot','method','metric'],key));r.update(st.summarize_runs(x.sort_values('seed').value.to_numpy()));summary.append(r)
pd.DataFrame(summary).to_csv(O/'SigLIP_CLIP_matched_seed_summary.csv',index=False,encoding='utf-8-sig')
contrasts=[]
for method in('LA','BA','CLAP'):
 for metric in('accuracy_percent','ece_percent','nll'):
  for reference in sorted(set(d.backbone)-{'SigLIP-base224'}):
   arrays=[]
   for bone in('SigLIP-base224',reference):
    q=d[(d.backbone==bone)&(d.method==method)&(d.metric==metric)]
    a=np.array([[[float(q[(q.dataset==ds)&(q.shot==shot)&(q.seed==seed)].value.iloc[0])for seed in(1,2,3)]for shot in(1,16)]for ds in('caltech101','eurosat','dtd')]);arrays.append(a)
   b=st.paired_dataset_bootstrap(*arrays);contrasts.append(dict(method=method,metric=metric,left='SigLIP-base224',right=reference,
       difference=b['point_difference_left_minus_right'],CI95_low=b['CI95_percentile'][0],CI95_high=b['CI95_percentile'][1],
       training_seed_count=3,dataset_count=3,shot_count=2,uncertainty=b['unit'],n_bootstrap=10000,multiplicity='supportive_CI_only',
       limitation='Matched supports and adapter protocol, different frozen pretrained encoders; not a universal VLM ranking.'))
pd.DataFrame(contrasts).to_csv(O/'SigLIP_CLIP_matched_contrasts.csv',index=False,encoding='utf-8-sig')
print(json.dumps(dict(per_run_metric_rows=len(d),summary_rows=len(summary),matched_cross_VLM_contrasts=len(contrasts))))
