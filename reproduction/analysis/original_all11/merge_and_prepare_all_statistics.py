"""Append verified ImageNet to unchanged prior metric observations; preserve all extension tables."""
from pathlib import Path
import base64,collections,csv,gzip,hashlib,importlib.util,itertools,json,math,shutil
import pandas as pd
O=Path(__file__).resolve().parent;W=O.parents[1];OLD=O.with_name('final_statistics_20261105');M=O/'main_classification';E=M/'ImageNet_evidence';X=O/'extensions';X.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def write(p,rows):
 assert rows
 cols=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
spec=importlib.util.spec_from_file_location('old_prepare',OLD/'main_classification/prepare_statistics_data.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
copied=[]
for p in(OLD/'extensions').iterdir():
 if p.is_file()and p.suffix in['.csv','.json','.py','.pdf','.png','.svg','.stdout','.stderr']:
  shutil.copyfile(p,X/p.name);copied.append(dict(path='extensions/'+p.name,SHA256=sha(p),bytes=p.stat().st_size))
save(O/'unchanged_extension_files.json',dict(source=str(OLD/'extensions'),files=copied))
primary=[];secondary=[];selected=[];bins=[];fixed=[];center=[];sourcechecks=[]
for path in sorted(E.glob('*_accepted_reports_v2.jsonl.gz')):
 count=0;last=None;configs=0
 with gzip.open(path,'rt',encoding='utf-8')as f:
  for line in f:
   r=json.loads(line);last=r
   if r['type']=='original_fitted_run_JSON':configs+=1;continue
   if r['type']!='evaluation':continue
   raw=base64.b64decode(r.pop('original_report_raw_base64'),validate=True);assert hashlib.sha256(raw).hexdigest()==r['report_SHA256'];report=json.loads(raw)
   r['center_temperature']=report.get('center_temperature');r['center_temperature_selection_present']=bool(report.get('center_temperature_selection_receipt'))
   selected.append(r);count+=1
   base={k:r[k]for k in old.KEYS}
   for k in['execution_host','temperature','test_count','calibration_count','support_original_count','report_path','report_SHA256','config_path','config_SHA256','fit_report_SHA256','fit_checkpoint_SHA256_from_report','probabilities_SHA256_from_report','bank_SHA256','manifest_identity_hash','source_python_canonical_SHA256','temperature_condition_original']:base[k]=r[k]
   base.update(ImageNet_included=True,effective_support_at_most32=False,primary_predictor=r['primary_predictor'])
   for predictor,m in r['predictors'].items():
    entry=dict(base,predictor=predictor,**old.flatten_metrics(m))
    entry['predictor_temperature']=r['center_temperature']if predictor=='deterministic_same_LA_center'and r['condition']=='P3'else r['temperature']
    entry['control_temperature_policy']='ImageNet_P3_LA_center_independently_selected_on_train_support'if predictor=='deterministic_same_LA_center'and r['condition']=='P3'else'parent_primary_temperature'
    (primary if predictor==r['primary_predictor']else secondary).append(entry)
    risk=m.get('risk_at_fixed_coverage')
    if isinstance(risk,dict):
     for k,v in risk.items():fixed.append(dict(**{a:r[a]for a in old.KEYS},predictor=predictor,coverage_key=k,value_json=json.dumps(v,sort_keys=True)))
   m=r['predictors'][r['primary_predictor']]
   for i,b in enumerate(m.get('ece_bins',[])):
    bins.append(dict(**{a:r[a]for a in old.KEYS},bin=i,bin_json=json.dumps(b,sort_keys=True)))
   if r['method']=='LA'and r['condition']=='P3':center.append(dict(backbone=r['backbone'],shot=r['shot'],seed=r['seed'],LA_temperature=r['temperature'],center_temperature=r['center_temperature'],independent_selection=r['center_temperature_selection_present'],same_actual_temperature=r['temperature']==r['center_temperature'],report_path=r['report_path']))
 assert last['type']=='complete'and count==last['count']==last['expected']
 sourcechecks.append(dict(path=path.name,count=count,configs=configs,SHA256=sha(path),bytes=path.stat().st_size))
assert len(primary)==972 and len(secondary)==216
assert len({tuple(r[k]for k in old.KEYS)for r in primary})==972
write(M/'ImageNet_raw_per_run.csv',primary);write(M/'ImageNet_raw_secondary_controls.csv',secondary);write(M/'ImageNet_reliability_bins_by_run.csv',bins);write(M/'ImageNet_fixed_coverage_risk_records.csv',fixed);write(M/'ImageNet_LA_center_temperature_audit.csv',center)
with(M/'ImageNet_selected_evaluations.jsonl').open('w',encoding='utf-8')as f:
 for r in selected:f.write(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
oldmain=pd.read_csv(OLD/'main_classification/raw_per_run.csv',float_precision='round_trip');oldsecondary=pd.read_csv(OLD/'main_classification/raw_secondary_controls.csv',float_precision='round_trip')
for frame in[oldmain,oldsecondary]:
 frame['predictor_temperature']=frame['temperature'];frame['control_temperature_policy']='parent_primary_temperature'
main=pd.concat([oldmain,pd.DataFrame(primary)],ignore_index=True);sec=pd.concat([oldsecondary,pd.DataFrame(secondary)],ignore_index=True)
assert len(main)==10692 and len(sec)==2376 and not main.duplicated(old.KEYS).any()
expected=set(itertools.product(old.DATASETS+['imagenet'],old.BACKBONES,old.SHOTS,[1,2,3],old.METHODS,['T1','P2','P3']))
assert set(main[old.KEYS].itertuples(index=False,name=None))==expected
assert oldmain[old.CORE].equals(main.loc[:len(oldmain)-1,old.CORE])
main.to_csv(M/'raw_per_run.csv',index=False,encoding='utf-8-sig');sec.to_csv(M/'raw_secondary_controls.csv',index=False,encoding='utf-8-sig')
shutil.copyfile(OLD/'main_classification/selected_evaluations.jsonl',M/'selected_evaluations.jsonl')
with(M/'selected_evaluations.jsonl').open('a',encoding='utf-8')as f:
 for r in selected:f.write(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
for n in ['duplicate_resolution.json','data_schema.json','family_metadata.json']:
 shutil.copyfile(OLD/'main_classification'/n,M/('legacy_'+n))
# Clone only analysis code; expand the dataset axis, never modify scientific measurements.
repls={
 'compute_statistics.py':[('9720','10692'),('3240','3564'),('datasets=10','datasets=11'),('dataset_blocks=10','dataset_blocks=11'),('ImageNet_included=False','ImageNet_included=True'),('ImageNet_excluded=True','ImageNet_excluded=False'),('10_dataset_mean','11_dataset_mean'),('conditional_on_non_ImageNet_suite=True','conditional_on_complete_eleven_dataset_suite=True')],
 'compute_secondary_statistics.py':[('2160','2376'),('720','792'),('len(group) == 180','len(group) == 198'),('datasets=10','datasets=11'),('dataset_blocks=10','dataset_blocks=11'),('ImageNet_included=False','ImageNet_included=True'),("P3_control_temperature='Reuses parent LA/BA selected temperature; the secondary control is not retuned independently.'","P3_control_temperature='Ten legacy datasets inherit parent T; ImageNet LA center independently selects its training-support T. P3 LA-versus-center pooled contrasts mix these prespecified protocols and are descriptive; do not interpret as a pure same-T posterior effect.'")],
 'plot_figures.py':[('over 10 non-ImageNet datasets','over all 11 datasets'),('ImageNet is not completed and is excluded, not imputed as zero. ','ImageNet is included using its completed original protocol. '),('10-dataset','11-dataset')],
 'plot_reliability.py':[('10 datasets','11 datasets'),('across10datasets','across11datasets')]
}
for n,pairs in repls.items():
 s=(OLD/'main_classification'/n).read_text(encoding='utf-8')
 for a,b in pairs:s=s.replace(a,b)
 (M/n).write_text(s,encoding='utf-8',newline='\n')
s=(OLD/'main_classification/prepare_statistics_data.py').read_text(encoding='utf-8')
s=s.replace("'fgvc_aircraft', 'food101', 'oxford_flowers', 'stanford_cars']","'fgvc_aircraft', 'food101', 'oxford_flowers', 'stanford_cars', 'imagenet']")
(M/'prepare_statistics_data.py').write_text(s,encoding='utf-8',newline='\n')
# Reliable bins: retain original count-weighted totals, add only matching ImageNet bins.
legacy=pd.read_csv(OLD/'main_classification/reliability_bins.csv');additions=[]
for r in selected:
 if r['method']not in['CLAP','BA','LA']or r['shot']not in[1,16]:continue
 for i,b in enumerate(r['predictors'][r['primary_predictor']]['ece_bins']):
  additions.append(dict(backbone=r['backbone'],condition=r['condition'],shot=r['shot'],method=r['method'],bin=i,original_bin=b))
save(M/'reliability_ImageNet_bin_additions.json',additions)
save(M/'extraction_complete.json',dict(status='all11_dataset_grid_complete',primary_rows=10692,ImageNet_rows=972,secondary_control_rows=2376,old10_primary_numeric_values_unchanged=True,datasets=old.DATASETS+['imagenet'],ImageNet_archives=sourcechecks,extension_files_unchanged=len(copied),primary_unique_keys=10692,ImageNet_P3_center_independent_temperature_cells=sum(x['independent_selection']for x in center),ImageNet_P3_center_actual_temperature_mismatches=sum(not x['same_actual_temperature']for x in center)))
print(json.dumps(dict(primary_rows=10692,secondary_rows=2376,ImageNet=972,extension_CSVs=sum(x['path'].endswith('.csv')for x in copied),center_temperature_mismatches=sum(not x['same_actual_temperature']for x in center))),flush=True)
