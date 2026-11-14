"""Deduplicate the frozen 534-condition W11 inventory; retain resource-NA honestly."""
from pathlib import Path
import csv,hashlib,json,re,collections
O=Path(__file__).resolve().parent;W=O.parents[2];T=W/'execution_tracking/takeover_20261103'
I=json.loads((T/'LA2_efficiency_exact_inventory_20261104/inventory.json').read_text(encoding='utf-8-sig'))
N=T/'W11_original_host_resume_20261105/same_input_resume_v3'
SRC={};CAND=[];FETCH=collections.defaultdict(dict)

def local(p):
    s=str(p)
    if 'execution_tracking'in s:return W/('execution_tracking'+s.split('execution_tracking',1)[1].replace('\\','/'))
    return Path(p)
def read(p):
    p=local(p);b=p.read_bytes();SRC[p.as_posix()]=hashlib.sha256(b).hexdigest();return json.loads(b.decode('utf-8-sig')),p
def norm(x):return str(x).replace('ViT-B/16','ViT-B16').replace('ViTB16','ViT-B16').replace('ViT16','ViT-B16')
def lookup(task,context,c):
    parent=task.get('parent_task_id',task.get('frozen_parent',context.get('original_parent_task_id')))
    kind=task.get('kind','');op={'feature_calls':'MC_cost'if task.get('mc_sensitivity')else'benchmark','image_tensor_calls':'benchmark',
        'full_test_session':'full_session_cost','fit_cost':'controlled_fit_cost','posterior_cost':'posterior_cost','scale_cost':'scale_cost'}.get(kind)
    if op is None:return[]
    candidates=[r for r in I['records']if r['operation']==op]
    if parent:candidates=[r for r in candidates if r['parent_task_id']==parent]
    else:
        method=task.get('method',task.get('predictor',c.get('method')))
        if method=='deterministic_same_LA_center':pass
        candidates=[r for r in candidates if not method or r['key'].get('method',method)==method]
        for k in('dataset','backbone','shot','seed'):
            if k in context:candidates=[r for r in candidates if norm(r['key'].get(k,context[k]))==norm(context[k])]
        if op=='controlled_fit_cost':candidates=[r for r in candidates if r['key'].get('repeat')==task.get('repeat')]
        if op=='MC_cost':candidates=[r for r in candidates if r['key'].get('L')==task.get('L')]
        if op=='posterior_cost':
            for k in('structure','repeat'):candidates=[r for r in candidates if r['key'].get(k)==task.get(k)]
        if op=='scale_cost':
            dims=task.get('dimensions',c.get('dimensions',{}));candidates=[r for r in candidates if dims.get(r['key']['axis'])==r['key']['value']]
    if op=='benchmark':candidates=[r for r in candidates if r['mode']==kind and r['batch']==task.get('batch',c.get('batch_size'))]
    return candidates

def ingest_document(d,p,label):
    text=(label+' '+p.as_posix()).lower();ctx={}
    if 'synthetic'in text or 'scale_'in text:pass
    else:
        ctx={'dataset':'sun397'if'sun'in text else'dtd'if'dtd'in text else'eurosat','backbone':'ViT-B16'if'vit'in text else'RN50','shot':16,'seed':1}
        sc=d.get('scope',{})
        if isinstance(sc,dict):
            ctx.update({k:sc[k]for k in('dataset','backbone','shot')if k in sc})
            if 'support_seed'in sc:ctx['seed']=sc['support_seed']
    def walk(x,path='',depth=0):
        if isinstance(x,dict):
            if isinstance(x.get('task'),dict):
                task=x['task'];kind=task.get('kind','')
                if kind in('feature_calls','image_tensor_calls','full_test_session','fit_cost','posterior_cost','scale_cost')and not task.get('diagnostic',False):
                    context=dict(ctx)
                    if 'original_parent_task_id'in x:context['original_parent_task_id']=x['original_parent_task_id']
                    center=task.get('center','');m=re.fullmatch(r'shot(\d+)_seed(\d+)',center)
                    if m:context.update(shot=int(m[1]),seed=int(m[2]))
                    c=x.get('cost_report',x.get('report',x.get('cost_summary',{})))
                    if not isinstance(c,dict):c={}
                    if 'native_report'in x:c=x['native_report']
                    if kind=='fit_cost'and'fit_compute_epoch_sum_s'in x and not c:
                        c=dict(fit_compute_epoch_sum_s=x['fit_compute_epoch_sum_s'],phases=x.get('native_phases',[]))
                    if 'native_fit_cost_receipt'in x:c=dict(x['native_fit_cost_receipt'],fit_compute_epoch_sum_s=x.get('fit_compute_epoch_sum_s'),phases=x.get('native_phases',[]))
                    if 'timing'in x:c=dict(x['timing'],phases=x.get('native_phases',[]),native_phase_peak_reserved_bytes=x.get('native_phase_peak_reserved_bytes'))
                    if not c and isinstance(x.get('receipt'),dict):c=x['receipt'].get('cost_report',{})
                    if c or 'cost_report_SHA'in x or 'cost_report_sha256'in x:
                        matches=lookup(task,context,c)
                        if len(matches)==1:
                            r=matches[0];candidate=dict(key=r['audit_condition_key'],context=context,task=task,cost=c,source=p.as_posix(),source_SHA256=SRC[p.as_posix()],json_pointer=path,
                                cost_report_SHA256=x.get('native_cost_report_sha256',x.get('cost_report_SHA256',x.get('cost_report_SHA',x.get('cost_report_sha256',c.get('sha256',''))))),raw_cost_SHA256=x.get('raw_cost_SHA256',x.get('raw_cost_SHA',x.get('raw_cost_sha256',c.get('raw_cost_sha256','')))))
                            CAND.append(candidate)
                            if not candidate['cost_report_SHA256']:
                                pins=[z for z in x.get('artifact_checks',[])if z.get('role')in('native_fit_cost_receipt','cost_report','native_posterior_cost_report')or z.get('path','').endswith('/cost_report.json')]
                                if len(pins)==1:
                                    z=pins[0];candidate['cost_report_SHA256']=z.get('actual_sha256',z.get('expected_sha256',''))
                            if c.get('path')and 'schema'not in c and c.get('sha256'):FETCH['LA2'][c['path']]=c['sha256']
                        elif len(matches)>1:raise AssertionError(('ambiguous',p,path,task,len(matches)))
            for k,v in x.items():walk(v,path+'/'+k,depth+1)
        elif isinstance(x,list):
            for j,v in enumerate(x):walk(v,path+'/'+str(j),depth+1)
    walk(d)

def flatten_numeric(x,prefix=''):
    for k,v in x.items():
        path=(prefix+'/'+str(k)).strip('/')
        if isinstance(v,(float,int))and not isinstance(v,bool):yield path,v
        elif isinstance(v,dict):yield from flatten_numeric(v,path)

def main():
    done=set()
    for e in I['existing_scope_evidence']:
        p=local(e['path'])
        if p in done:continue
        done.add(p);d,p=read(p);ingest_document(d,p,e.get('scope')or'')
    # Known additive B1 ten-cost overlays. Exact original parent IDs are included.
    for name in('LA2_current_ledger_assets_actual_20261104.stdout','LA2_remaining62_scheduler_candidate_v1/completed8_ledger_overlay_candidate.json'):
        p=T/name
        if p.exists():d,p=read(p);ingest_document(d,p,'SUN397 ViT')
    # The ten additive B1 reports retain exact original-parent IDs and SHA anchors.
    overlay,p=read(N/'remaining60_admission_audit.json')
    for r in overlay['existing474_accepted_costs_preserve']:
        e=r.get('exact_terminal_receipt_overlay')
        if e:
            cp=e['receipt'].rsplit('/',1)[0]+'/cost_report.json';FETCH['LA2'][cp]=e['cost_report_SHA256']
            CAND.append(dict(key=r['condition_key'],context=r['key'],task=e['task'],cost={'path':cp,'sha256':e['cost_report_SHA256']},
                source=p.as_posix(),source_SHA256=SRC[p.as_posix()],json_pointer='/existing474_accepted_costs_preserve/'+r['condition_key'],
                cost_report_SHA256=e['cost_report_SHA256'],raw_cost_SHA256=e['raw_cost_SHA256']))
    for host in('LA1','LA2','LA3'):
        d,p=read(N/(host+'_compact_completion.json'))
        assert d['verified_costs']==20 and d['verified_gates']==20 and d['probe_checks_passed']
        for x in d['closed_tasks']:
            if x['kind']!='image_tensor_calls':continue
            assert x['original_Popen_returncode']==0 and x['GPU_released']and x['verified']
            context={'dataset':'sun397'if host=='LA1'else'eurosat','backbone':'ViT-B16'if host=='LA3'else'RN50','shot':16,'seed':1}
            task={'kind':'image_tensor_calls','method':x['method'],'batch':x['batch']};matches=lookup(task,context,{})
            assert len(matches)==1
            cp=d['root']+'/results/'+x['id']+'/cost_report.json';h=x['artifacts']['cost_report.json']['SHA256_recorded'];FETCH[host][cp]=h
            CAND.append(dict(key=matches[0]['audit_condition_key'],context=context,task=task,cost=x['cost_summary'],source=p.as_posix(),source_SHA256=SRC[p.as_posix()],json_pointer='/closed_tasks/'+x['id'],cost_report_SHA256=h,
                raw_cost_SHA256=x['artifacts']['raw_cost.pt']['SHA256_recorded'],new_original_host_v3=True))
    # Fold actual small remote report capture if present; its expected SHA is validated by capture.
    for host in('LA1','LA2','LA3'):
        p=O/(host+'_W11_small_cost_reports.stdout')
        paths=[p]
        if host=='LA2':paths.append(O/'LA2_W11_extra_small_reports_v2.stdout')
        for p in paths:
          if p.exists():
            d,p=read(p)
            for x in d['reports']:
                assert x['SHA256']==x['expected_SHA256']
                if 'audit_condition_key'in x:
                    CAND.append(dict(key=x['audit_condition_key'],context={},task={},cost=x['data'],source=p.as_posix(),source_SHA256=SRC[p.as_posix()],json_pointer=x['path'],cost_report_SHA256=x['SHA256'],raw_cost_SHA256=x['data'].get('raw_cost_sha256','')))
                else:
                    for c in list(CAND):
                        if c['cost_report_SHA256']==x['SHA256']:
                            z=dict(c,cost=x['data'],source=p.as_posix(),source_SHA256=SRC[p.as_posix()],json_pointer=x['path']);CAND.append(z)
    grouped=collections.defaultdict(list)
    for c in CAND:grouped[c['key']].append(c)
    rows=[];measure=[];unmatched=[]
    def richness(c):
        x=c['cost'];return ('hardware'in x)*1000+('controlled_calls'in x)*500+len(list(flatten_numeric(x)))+('median_ms'in x)*100
    for r in I['records']:
        key=r['audit_condition_key'];cs=grouped[key];best=max(cs,key=richness)if cs else None
        row={k:r[k]for k in('audit_condition_key','parent_task_id','operation','mode','batch','MC','warmup','timed_calls','full_session_repeats')}
        row.update(r['key']);row.update(accepted_condition=True,accepted_count_unit='controlled_cost_condition_not_model',numeric_report_extracted=False,
            resource_NA=False,mean_or_median_not_training_seed_statistic=True)
        if best:
            c=best['cost'];h=c.get('hardware',{});exc=c.get('exclusive_receipt',{}).get('contents',{})
            row.update(source_path=best['source'],source_SHA256=best['source_SHA256'],source_json_pointer=best['json_pointer'],
                cost_report_SHA256=best['cost_report_SHA256'],raw_cost_SHA256=best['raw_cost_SHA256'],cost_schema=c.get('schema','snapshot_timing_summary'),
                execution_host=exc.get('machine','LA'+str({'sun397':1}.get(r['key'].get('dataset'),2)))if best.get('new_original_host_v3')else exc.get('machine','LA2'),
                GPU_UUID=h.get('GPU_UUID',exc.get('GPU_UUID','')).replace('GPU-',''),GPU_name=h.get('GPU_name',''),torch=h.get('torch',''),driver=exc.get('driver_version',''),
                cost_status=c.get('status','recorded_accepted_measurement'),full_report_available=bool('schema'in c))
            numeric=dict(flatten_numeric(c));row['numeric_report_extracted']=bool(any(k in c for k in('median_ms','median_seconds','controlled_calls','phases','fit_compute_epoch_sum_s')))
            status=str(c.get('status',''))+' '+str(c.get('resource_guard',{}).get('failure',''))
            row['resource_NA']=bool('resource' in status.lower()and any(t in status.lower()for t in('na','limit','exceed','fail')))
            for name in('median_ms','p95_ms','images_per_s','median_seconds','min_seconds','max_seconds','fit_compute_epoch_sum_s','sampling_ready_factor_bytes','native_phase_peak_reserved_bytes'):
                row[name]=c.get(name)
            calls=c.get('controlled_calls',{})
            for name in('median_ms','p95_ms','images_per_s'):
                if name not in c:row[name]=calls.get(name)
            phases=c.get('phases',c.get('setup_phases',[]))
            for name in('peak_allocated_bytes','peak_reserved_bytes','CPU_RSS_sampled_peak_bytes'):
                row[name]=max((x.get(name,0)for x in phases if isinstance(x,dict)),default=None)
            if phases:row['phase_wall_sum_s']=sum(x.get('wall_s')or 0 for x in phases if isinstance(x,dict))
            row['numeric_field_count']=len(numeric)
            for name,value in numeric.items():
                if any(t in name for t in('wall_s','median_ms','median_seconds','p95_ms','images_per_s','peak_','factor_bytes','storage_bytes','total_s','fit_compute_epoch_sum_s')):
                    measure.append(dict(audit_condition_key=key,parent_task_id=r['parent_task_id'],operation=r['operation'],metric=name,value=value,
                        unit='ms'if name.endswith('_ms')else'bytes'if'bytes'in name else'images_per_s'if name.endswith('images_per_s')else'seconds',
                        GPU_UUID=row['GPU_UUID'],execution_host=row['execution_host'],source_path=row['source_path'],source_SHA256=row['source_SHA256'],
                        cost_report_SHA256=row['cost_report_SHA256'],resource_NA=row['resource_NA']))
        else:unmatched.append(key)
        rows.append(row)
    def write(name,rs):
        fields=list(dict.fromkeys(k for r in rs for k in r))
        with (O/name).open('w',encoding='utf-8-sig',newline='')as f:
            q=csv.DictWriter(f,fieldnames=fields);q.writeheader();q.writerows(rs)
    write('W11_cost_conditions.csv',rows);write('W11_measurements_long.csv',measure)
    (O/'W11_cost_capture_requests.json').write_text(json.dumps(FETCH,indent=2)+'\n')
    report=dict(schema='W11_534_EXACT_COST_EXTRACTION_V1',accepted_cost_conditions=len(rows),unique_parent_tasks=len({r['parent_task_id']for r in rows}),
        matched_conditions=len(rows)-len(unmatched),numeric_summaries=sum(r['numeric_report_extracted']for r in rows),resource_NA=sum(r['resource_NA']for r in rows),
        unmatched=unmatched,operation_counts=dict(collections.Counter(r['operation']for r in rows)),small_report_fetch_counts={k:len(v)for k,v in FETCH.items()},sources=SRC,
        limitation='Accepted terminal accounting is distinct from successful numerical timing. Resource NA and unextracted reports are never zero-filled. No cross-GPU pooled speed comparison.')
    (O/'W11_cost_extraction_manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k not in('sources','unmatched')}));print('unmatched',unmatched[:12])

if __name__=='__main__':main()
