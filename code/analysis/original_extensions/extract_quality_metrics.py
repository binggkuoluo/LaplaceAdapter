"""Actual small JSON/CSV -> provenance-preserving extension metric long table."""
from pathlib import Path
import csv,hashlib,json,math,re

O=Path(__file__).resolve().parent
W=O.parents[2]
ROWS=[];SOURCES={};LINEAR=[]
BASE=['experiment','domain','dataset','backbone','shot','training_seed','MC_stream','condition',
      'method','predictor','temperature_condition','temperature','MC','ood_set','score',
      'corruption','severity','metric','value','unit','source_path','source_SHA256',
      'reference_report','reference_report_SHA256','pairing_id','independent_unit']
CORE={'accuracy_percent','ece_percent','aece_percent','nll','brier_sum_classes','aurc','mmce'}
ALIAS={'ACC_percent':'accuracy_percent','ECE_percent':'ece_percent','AECE_percent':'aece_percent',
       'NLL':'nll','AURC':'aurc','Brier_sum_classes':'brier_sum_classes'}

def js(p):
    p=Path(p);p=p if p.is_absolute()else W/p
    b=p.read_bytes();SOURCES[p.as_posix()]=hashlib.sha256(b).hexdigest()
    return json.loads(b.decode('utf-8-sig')),p

def csvrows(p):
    p=W/p;b=p.read_bytes();SOURCES[p.as_posix()]=hashlib.sha256(b).hexdigest()
    return list(csv.DictReader(b.decode('utf-8-sig').splitlines())),p

def context(p,**kw):
    d=dict(experiment='',domain='ID',dataset='eurosat',backbone='RN50',shot='',training_seed='',
        MC_stream='',condition='',method='LA',predictor='LA',temperature_condition='T1',temperature=1.,MC=1000,
        ood_set='',score='',corruption='',severity='',reference_report='',reference_report_SHA256='',
        source_path=Path(p).as_posix(),source_SHA256=SOURCES.get(Path(p).as_posix(),''),independent_unit='training/support_seed')
    d.update(kw);return d

def canonical(k):
    if k in ALIAS:return ALIAS[k]
    if k.startswith('coverage_q'):
        match=re.match(r'coverage_q(\d+)_(.+)',k)
        q=match.group(1);suffix=match.group(2)
        suffix={'sample_percent':'sample_coverage_percent','true_class_percent':'selected_true_class_coverage_percent'}.get(suffix,suffix)
        return 'coverage/'+str(int(q)/100)+'/'+suffix
    if k.startswith('coverage_'):
        match=re.match(r'coverage_([01]\.\d+)_(.+)',k)
        if match:return 'coverage/'+match.group(1)+'/'+match.group(2)
    return k.replace('coverage.','coverage/').replace('.sample_','/sample_').replace('.selected_','/selected_').replace('.predicted_','/predicted_')

def add(ctx,metric,value):
    ctx=dict(ctx)
    if ctx['predictor']in('primary','BA_released'):
        ctx['predictor']='BA_logit_mean'if ctx['method']=='BA'else ctx['method']
    if ctx['predictor']in('probability_mean','BA_probability_mean_control'):ctx['predictor']='BA_probability_mean'
    metric=canonical(metric)
    if isinstance(value,bool)or value is None:return
    try:value=float(value)
    except (ValueError,TypeError):return
    if not math.isfinite(value):return
    if metric not in CORE and not metric.startswith(('coverage/','bin_sensitivity/','risk_at_fixed_coverage/','MC_error/'))and metric not in ('auroc','fpr95','tnr95','ap_in','ap_out'):return
    d=dict(ctx,metric=metric,value=value,
        unit='percent'if metric.endswith('_percent')else'fraction'if metric in ('auroc','fpr95','tnr95','ap_in','ap_out','aurc')or metric.endswith('_fraction')else'original')
    d['pairing_id']='|'.join(str(d[x])for x in ('dataset','backbone','shot','training_seed','ood_set','score','corruption','severity'))
    ROWS.append(d)

def metrics(ctx,value,prefix=''):
    for k,v in value.items():
        key=(prefix+'/'+k).strip('/')
        if isinstance(v,dict)and k in ('coverage','bin_sensitivity','risk_at_fixed_coverage')or prefix and isinstance(v,dict):
            metrics(ctx,v,key)
        else:add(ctx,key,v)

def ood(ctx,value):
    for name,scores in value['per_OOD_set'].items():
        for score,metric in scores.items():
            c=dict(ctx,domain='OOD',ood_set=name.replace('ood::',''),score=score)
            for k in ('auroc','fpr95','tnr95','ap_in','ap_out'):
                if k in metric:add(c,k,metric[k])

def rowmeta(ctx,row):
    return dict(ctx,shot=row.get('shot',ctx['shot']),training_seed=row.get('training_seed',row.get('seed',ctx['training_seed'])),
        condition=row.get('condition',ctx['condition']),reference_report=row.get('report_path',row.get('report',ctx['reference_report'])),
        reference_report_SHA256=row.get('report_sha256',ctx['reference_report_SHA256']))

def linear(ctx,diag):
    for metric,v in diag.get('summary',{}).items():
        if isinstance(v,dict)and'mean'in v:
            LINEAR.append(dict(ctx,error_metric=metric,error_mean=v['mean'],diagnostic_values_count=v.get('count'),
                diagnostic_image_count=diag.get('rows',200),quantiles_json=json.dumps(v.get('quantiles',{}))))

def legacy():
    fresh=O/'LA2_original43_mechanisms_reports.stdout'
    if fresh.exists():
        d,p=js(fresh);assert len(d['reports'])==43
        for r in d['reports']:
            v=r['data'];x=r['identity'];assert v['status']=='complete'
            c=context(p,experiment='W01_W02'if v['operation']=='four_predictors'else'W03',shot=x['shot'],training_seed=x['seed'],condition=x['condition'],
                reference_report=r['path'],reference_report_SHA256=r['SHA256'])
            for pred,m in v['metrics'].items():metrics(dict(c,predictor=pred),m)
            if v.get('W02'):linear(c,v['W02'])
    d,p=js('execution_tracking/hourly_status/20261030T1011Z/LA2_live.json')
    for r in ([]if fresh.exists()else d['mechanisms']):
        assert r['status']=='complete'
        condition=Path(r['path']).parent.name
        c=context(p,experiment='W01_W02'if r['operation']=='four_predictors'else'W03',shot=16,training_seed=1,
            condition=condition,reference_report=r['path'])
        for pred,m in r['metrics'].items():metrics(dict(c,predictor=pred),m)
        if r.get('W02'):linear(c,r['W02'])
    d,p=js('execution_tracking/hourly_status/20261030T2255Z/mechanism_results_and_ETA_compact.json')
    for r in ([]if fresh.exists()else d['LA2']['rows']):
        assert r['status']=='complete'and r['report_hash_ok']
        c=rowmeta(context(p,experiment='W01_W02'if r['condition'].startswith('W01')else'W03'),r)
        for pred,m in r['metrics'].items():metrics(dict(c,predictor=pred),m)
        if r.get('W02'):linear(c,r['W02'])
    d,p=js('execution_tracking/hourly_status/20261031T1745Z/completed_W04_W07a_three_seed_results.json')
    for r in d['all_rows']:
        c=rowmeta(context(p,experiment=r['panel'],predictor=r['predictor']),r)
        metrics(c,dict(r['metrics'],coverage=r['coverage']))
    rows,p=csvrows('execution_tracking/hourly_status/20261031T0516Z/LA2_W05_per_condition.csv')
    assert len(rows)==30
    for r in rows:
        c=rowmeta(context(p,experiment='W05',condition='lambda_'+r['prior_precision'],predictor='LA_linearized_L1000'),r)
        metrics(c,r)
    rows,p=csvrows('execution_tracking/LA2_W06_native_resume_20261101/native_v2_supervision/final36_all486_predictor_results.csv')
    assert len(rows)==486
    for r in rows:
        c=rowmeta(context(p,experiment='W06',method=r['method'],predictor=r['predictor_role'],MC_stream=r['MC_stream'],
            MC=int(r['L']),condition='L'+r['L']),r)
        metrics(c,r)
        if r['method']=='LA'and r['MC_stream']=='0'and r['L']=='1000':
            metrics(dict(c,experiment='W04',condition='original_text_L2on_baseline',MC_stream='',predictor='LA'),r)
            metrics(dict(c,experiment='W07a',condition='W07_train_A20_baseline',MC_stream='',predictor='LA'),r)
    d,p=js('execution_tracking/hourly_status/20261031T1745Z/LA2_live.json')
    meta={x['report']:x for x in d['completed_W07bc']}
    for r in d['reports']:
        x=meta[r['path']];assert r['report_status']=='complete'and r['full_artifact_SHA_ok']
        condition=('Acurvature_%s_%s'%(x['A'],x['weighting']))if x['operation']=='curvature_weight'else'epoch_'+str(x['epoch'])
        c=rowmeta(context(p,experiment='W07bc',condition=condition),x)
        for pred,m in r['compact_metrics'].items():metrics(dict(c,predictor=pred),m)

def original_ood():
    d,p=js('execution_tracking/LA2_W06_native_resume_20261101/LA4_check_20261031T161848Z/LA4_live.json')
    actual=[]
    for r in d['reports']:
        path=r['path'];v=r['report']
        if '/formal/'not in path or not path.endswith('evaluation_report.json')or v.get('diagnostic_only'):continue
        seed=re.search(r'/seed([123])/',path)
        if not seed:continue
        seed=int(seed.group(1));method=v['method']
        member=re.search(r'/member([12])/',path)
        c=context(p,experiment='ensemble_members'if member else'main_OOD',dataset='cifar10',shot='',training_seed=seed,method=method,
            condition='T1_member'+member.group(1)if member else'T1',reference_report=path,reference_report_SHA256=r['sha256'])
        for pred,m in v['metrics'].items():metrics(dict(c,predictor=pred),m)
        for pred,om in v['OOD_metrics'].items():ood(dict(c,predictor=pred),om)
        actual.append((method,seed))
    # The remaining6 source includes only formal member0 here; diagnostic members excluded above.
    # Exact duplicate keys are removed below, never averaged.
    d,p=js('execution_tracking/user_progress_20261102/OOD_component_continuation/terminal_results/four_predictor_three_seed_results.json')
    for ident,predictors in d['all_per_run_predictor_metrics'].items():
        backbone,seed=ident.split('_seed')
        for pred,v in predictors.items():
            c=context(p,experiment='OOD_four_predictors',dataset='cifar10',backbone='ViT-B/16'if backbone=='ViTB16'else backbone,
                training_seed=int(seed),condition='T1',predictor=pred)
            metrics(c,v['ID']);ood(c,v['OOD'])
    rows,p=csvrows('execution_tracking/ood_followup_20261031/verified_posthoc_ZS_results/posthoc/ID_classification_per_run.csv')
    for r in rows:
        c=context(p,experiment='OOD_posthoc',dataset='cifar10',training_seed=int(r['training_seed']),
            method=r['method'],predictor=r['predictor'],condition=r['condition'],temperature_condition=r['condition'],temperature=1. if r['condition']=='T1'else'',reference_report=r['source_report'])
        metrics(c,r)
    # Full seed/set values, unlike mean/SD-only exports, live in the actual phase status.
    phase,p=js('execution_tracking/ood_followup_20261031/verified_posthoc_ZS_results/posthoc/phase_status.json')
    # Original source phase records all output paths; CSV below has one row per training seed.
    rows,p=csvrows('execution_tracking/ood_followup_20261031/verified_posthoc_ZS_results/posthoc/per_run_all_scores_metrics.csv')
    for r in rows:
        seed=r.get('training_seed',r.get('seed',''))
        c=context(p,experiment='OOD_posthoc',domain='OOD',dataset='cifar10',training_seed=seed,
            method=r['method'],predictor=r['predictor'],condition=r['condition'],temperature_condition=r['condition'],
            temperature=1. if r['condition']=='T1'else'',
            ood_set=r['OOD_set'].replace('ood::',''),score=r['score'],reference_report=r.get('source_report',''))
        for key in ('auroc','fpr95','tnr95','ap_in','ap_out'):add(c,key,r.get(key))

def new_packets():
    for host in ('LA1','LA2','LA3','LA4'):
        d,p=js(O/(host+'_actual_metrics.stdout'))
        for packet in d['packets']:
            for job in packet['jobs']:
                s=job['spec'];doc=next((r for r in job['documents']if Path(r['path']).name=='evaluation_report.json'),job['documents'][0]);v=doc['data']
                exp='SigLIP'if packet['label']=='SigLIP'else'W04_OOD'if'W04_'in packet['label']else'W03W05_OOD'if'W03W05'in packet['label']else'DTD_W03'if'DTD'in packet['label']else'W01_W02'
                dataset=s.get('dataset','cifar10'if'W03W05'in exp else'dtd')
                condition=s.get('condition',s.get('structure','four_predictors'if exp=='W01_W02'else'T1'))
                if exp=='W03W05_OOD':condition=s['kind']+'_'+str(condition)
                c=context(p,experiment=exp,dataset=dataset,backbone='SigLIP-base224'if exp=='SigLIP'else'RN50',
                    shot=s.get('shot',''),training_seed=s.get('seed',''),method=s.get('method','LA'),
                    condition=condition,reference_report=doc['path'],reference_report_SHA256=doc['SHA256'])
                if s['kind']=='zero_shot':c.update(method='zero_shot',predictor='zero_shot',training_seed='',independent_unit='frozen_encoder_no_training_seed')
                if 'metrics'in v:
                    if any(k in v['metrics']for k in CORE):metrics(c,v['metrics'])
                    else:
                        for pred,m in v['metrics'].items():metrics(dict(c,predictor=pred),m)
                if 'OOD_metrics'in v:
                    for pred,m in v['OOD_metrics'].items():ood(dict(c,predictor=pred),m)
                if 'quality'in v:
                    metrics(c,v['quality']['ID']);ood(c,v['quality']['OOD'])
                if v.get('W02'):linear(c,v['W02'])
        for doc in d['explicit_documents']:
            identity=doc['identity'];v=doc['data'];c=context(p,experiment='new_OOD_original_baseline',dataset='cifar10',training_seed=identity['seed'],condition='original_lambda10000',
                reference_report=doc['path'],reference_report_SHA256=doc['SHA256'])
            for pred,m in v['metrics'].items():metrics(dict(c,predictor=pred),m)
            for pred,m in v['OOD_metrics'].items():ood(dict(c,predictor=pred),m)

def mc_and_ensemble():
    d,p=js('execution_tracking/hourly_status/20261031T0624Z/LA4_MC_complete.json')
    assert len(d['MC']['completed_reports'])==18
    assert len(d['MC']['latest']['value']['completed'])==18
    assert all(r['child']['exit_code']==0 and not r['child']['timed_out'] for r in d['MC']['latest']['value']['completed'])
    for r in d['MC']['completed_reports']:
        for flag in ('report_hash_ok','probabilities_hash_ok','RNG_artifact_hash_ok','control_receipt_matches_completed_status',
                     'source_current_py_match','source_config_checkpoint_bank_match','quality_curve_source_hash_ok'):
            assert r[flag] is True,(r['id'],flag)
        if 'saved_bridge_matches_receipt'in r:assert r['saved_bridge_matches_receipt'] is True
        v=r['report'];assert v['status']=='complete'
        c=context(p,experiment='OOD_MCprefix',dataset='cifar10',training_seed=r['seed'],MC_stream=r['MC_repeat'],method=r['method'],
            reference_report=r['path'],reference_report_SHA256=r['sha256'])
        for pred,m in v['metrics'].items():
            role,L=pred.rsplit('_L',1);role={'BA_released':'BA_logit_mean','BA_probability_mean':'BA_probability_mean','LA_linearized':'LA'}.get(role,role)
            metrics(dict(c,predictor=role,MC=int(L),condition='L'+L),m)
        for L,roles in v['OOD_metrics'].items():
            for role,m in roles.items():
                role=('BA_logit_mean'if r['method']=='BA'else'LA')if role=='primary'else role
                ood(dict(c,predictor=role,MC=int(L),condition='L'+L),m)
        for L,roles in v['prefix_errors']['test'].items():
            for role,m in roles.items():
                role=('BA_logit_mean'if r['method']=='BA'else'LA')if role=='primary'else'BA_probability_mean'
                for key,value in m.items():add(dict(c,predictor=role,MC=int(L),condition='L'+L),'MC_error/'+key,value)
    d,p=js('execution_tracking/hourly_status/20261031T0516Z/LA4_supplement.json')
    for r in d['ensemble_journal']['reports']:
        assert r['receipt_SHA_ok']and r['probabilities_SHA_ok']
        v=r['report'];assert v['status']=='reference_complete'and v['member_count']==3
        c=context(p,experiment='OOD_ensemble3',dataset='cifar10',method='CLAP',predictor='CLAP_ensemble3',training_seed=v['outer_repeat_id'],condition='ensemble3',
            reference_report=r['path'],reference_report_SHA256=r['sha256'],independent_unit='outer_training_seed_bundle_of_three_members')
        metrics(c,v['metrics']);ood(c,v['OOD_metrics'])
    zs=[r for r in d['followup_files']if r.get('path','').endswith('/zero_shot/reference/reference_report.json')]
    assert len(zs)==1;r=zs[0];assert r['hash_ok'];v=r['value']
    c=context(p,experiment='OOD_zero_shot',dataset='cifar10',method='zero_shot',predictor='zero_shot',condition='T1',training_seed='',
        reference_report=r['path'],reference_report_SHA256=r['sha256'],independent_unit='frozen_encoder_no_training_seed')
    metrics(c,v['metrics']);ood(c,v['OOD_metrics'])

def all_original_TS():
    d,p=js(O/'LA4_original27_TS_reports.stdout');assert len(d['reports'])==27
    bins=[]
    for r in d['reports']:
        v=r['data'];assert v['status']=='output_TS_complete'and v['test_OOD_used_to_fit_temperature']is False and v['extra_label_budget']==1000
        path=r['path'];seed=int(re.search(r'/seed([123])/',path).group(1));method=path.split('/formal_eval_',1)[0].rsplit('/',1)[1]
        method={'LPplusplus':'LP++','TipA_f':'TipA-f'}.get(method,method)
        c=context(p,experiment='OOD_nine_method_TS',dataset='cifar10',training_seed=seed,method=method,predictor=method,
            condition='heldout_output_TS',temperature_condition='heldout_IDreserve1000_output_TS',temperature='',reference_report=path,reference_report_SHA256=r['SHA256'])
        for pred,m in v['metrics'].items():
            metrics(dict(c,predictor=pred),m)
            for b in m.get('ece_bins',[]):
                bins.append(dict(method=method,predictor=pred,training_seed=seed,condition='heldout_output_TS',**b,source_path=p.as_posix(),source_SHA256=SOURCES[p.as_posix()],reference_report=path,reference_report_SHA256=r['SHA256']))
        for pred,m in v['OOD_metrics'].items():ood(dict(c,predictor=pred),m)
    if bins:write_rows(O/'original_TS_reliability_bins.csv',bins,list(dict.fromkeys(k for r in bins for k in r)))

def corruption():
    d,p=js('execution_tracking/takeover_20261103/W13_corruption_20261104/completed_results_20261105/result_summary.json')
    assert d['status']=='complete'and len(d['per_run'])==600
    for r in d['per_run']:
        condition=r['condition'];m=re.match(r'(.+?)[_:](\d+)$',condition)
        c=context(p,experiment='W13',dataset=r['dataset'],shot=r['shot'],training_seed=r['seed'],method=r['method'],
            predictor=r['view'],condition=condition,corruption=m.group(1)if m else condition,severity=int(m.group(2))if m else 0)
        metrics(c,r['metrics'])

def write_rows(path,rows,columns):
    with path.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)

def main():
    legacy();original_ood();new_packets();corruption();mc_and_ensemble();all_original_TS()
    # Duplicate raw reports/legacy export references are not repeated observations.
    keys=BASE[:18]+['metric'];unique={};duplicates=0
    for r in ROWS:
        key=tuple(str(r[k])for k in keys)
        if key in unique:
            if abs(unique[key]['value']-r['value'])>1e-10:
                raise AssertionError('Conflicting actual metric for '+str(key))
            duplicates+=1
        else:unique[key]=r
    rows=list(unique.values());write_rows(O/'quality_metrics_long.csv',rows,BASE)
    for experiment in sorted({r['experiment']for r in rows}):
        write_rows(O/(experiment+'_metrics_long.csv'),[r for r in rows if r['experiment']==experiment],BASE)
    if LINEAR:write_rows(O/'linearization_diagnostics_long.csv',LINEAR,BASE+['error_metric','error_mean','diagnostic_values_count','diagnostic_image_count','quantiles_json'])
    counts={x:sum(r['experiment']==x for r in rows)for x in sorted({r['experiment']for r in rows})}
    manifest={'schema':'ACTUAL_EXTENSION_QUALITY_LONG_EXTRACTION_V1','metric_rows':len(rows),
        'rows_by_experiment':counts,'exact_duplicate_rows_removed':duplicates,'sources':SOURCES,
        'scope_note':'Rows are metric observations, not independent training runs. Main classification is separate.',
        'undefined_scores_not_filled_zero':True,'pending_additional_extraction':[]if(O/'W11_cost_extraction_manifest.json').exists()else['W11costs'],
        'W11_cost_manifest':'W11_cost_extraction_manifest.json'}
    (O/'quality_extraction_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items()if k!='sources'}))

if __name__=='__main__':main()
