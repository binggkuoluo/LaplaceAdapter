"""Synthetic CPU integration acceptance; never loads a backbone or real data."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from .adapters.linear_methods import CrossModalAdapter,TaskResAdapter
from .benchmark import benchmark,probability_only
from .check_integration import _fixture
from .data import canonical_hash
from .registry import METHODS,method_profile
from .run_formal import _restore,evaluate_run,fit


def _same(a,b):
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(_same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return len(a)==len(b) and all(_same(x,y) for x,y in zip(a,b))
    return a==b


def check(output):
    torch.set_num_threads(4)
    out=Path(output); out.mkdir(parents=True,exist_ok=False); checks=[]
    def passed(name,**details): checks.append(dict(name=name,status='passed',**details))
    for m in METHODS:
        p=method_profile(m,'oxford_flowers',initialization_seed=1,text_seed=2)
        if m=='TaskRes_regular': assert p['constructor_options']['residual_scale']==1
    passed('profiles_preserve_solver_exceptions_and_Flowers_scale')
    g=torch.Generator().manual_seed(661)
    text=torch.randn(3,5,generator=g,dtype=torch.float64); x=torch.randn(4,5,generator=g,dtype=torch.float64)
    y=torch.arange(4)%3
    half=TaskResAdapter(text,4.,residual_scale=.5,dtype=torch.float64)
    full=TaskResAdapter(text,4.,residual_scale=1.,dtype=torch.float64)
    half.training_loss(x,y,epoch=0,total_epochs=300)['loss'].backward()
    full.training_loss(x,y,epoch=0,total_epochs=300)['loss'].backward()
    torch.testing.assert_close(full.text_feature_residuals.grad,2*half.text_feature_residuals.grad,atol=1e-12,rtol=0)
    passed('TaskRes_scale1_forward_and_gradient')
    pool=torch.randn(3,8,5,generator=g,dtype=torch.float64); base=pool.mean(1)
    cm=CrossModalAdapter(base,4.,text_pool_mode='individual_templates',text_seed=71,dtype=torch.float64).configure_text_pool(pool)
    loss=cm.training_loss(x,y,epoch=0,total_epochs=300)['loss']
    idx=cm.last_text_indices; tx=pool[idx[:,0],idx[:,1]]
    reference=F.cross_entropy(cm(torch.cat((x,tx))),torch.cat((y,idx[:,0])))
    torch.testing.assert_close(loss,reference,atol=1e-12,rtol=0)
    clone=CrossModalAdapter(base,4.,text_pool_mode='individual_templates',dtype=torch.float64).configure_text_pool(pool)
    clone.load_state_dict(cm.state_dict())
    torch.testing.assert_close(cm.training_loss(x,y,epoch=1,total_epochs=300)['loss'],
                               clone.training_loss(x,y,epoch=1,total_epochs=300)['loss'],atol=0,rtol=0)
    passed('CrossModal_8_templates_exact_loss_and_private_RNG_restore')
    bank=_fixture(); n,a,d=258,20,12
    labels=torch.arange(n)%3
    bank['manifest'].update(dataset='caltech101',shot=86,
        support=[dict(id='support/'+str(i),label=int(labels[i])) for i in range(n)])
    bank['manifest']['identity_hash']=canonical_hash({k:v for k,v in bank['manifest'].items() if k!='identity_hash'})
    bank['support_features']=torch.randn(n,a,d,generator=g); bank['support_labels']=labels
    bp=out/'synthetic_bank.pt'; torch.save(bank,bp)
    shared=set()
    for m in METHODS:
        folder=out/('nine_'+m.replace('+','plus'))
        r=fit(bp,folder,m,device='cpu',epochs=2,diagnostic=True)
        usage=r['training_usage']
        if m=='TipA': assert usage['updates']==0
        elif m=='LP++': assert usage['updates']==2 and usage['image_presentations']==n*a*2
        else:
            assert usage['updates']==4 and usage['image_presentations']==n*2
            shared.add(usage['actual_stream_sha256'])
        e=evaluate_run(folder,device='cpu',mc_samples=7,prediction_batch_size=3,test_limit=6,posterior_limit=6)
        assert e['status']=='evaluation_complete' and not e['formal_results']
        assert all('per_class' in v or 'class_diagnostics' in v for v in e['metrics'].values())
    assert len(shared)==1
    passed('nine_methods_fit_restore_evaluate_full_epoch_tail_and_shared_stream')
    for m,var in [('TipA-f','native_optimizer'),('TaskRes_regular','native_optimizer'),('LP++','fixed_view0'),('LA','flatbank_proxy')]:
        r=fit(bp,out/(m.replace('+','plus')+'_'+var),m,device='cpu',epochs=2,diagnostic=True,variant=var)
        expected=n*2 if var=='fixed_view0' else None
        if expected: assert r['training_usage']['image_presentations']==expected
    passed('native_Adam_AdamW_LPplusplus_fixed_view_and_reading_proxy')
    for m in ['BA','CrossModal','LP++']:
        direct=out/('resume_'+m.replace('+','plus')+'_direct')
        resumed=out/('resume_'+m.replace('+','plus')+'_resumed')
        fit(bp,direct,m,device='cpu',epochs=4,diagnostic=True)
        fit(bp,resumed,m,device='cpu',epochs=4,diagnostic=True,stop_after_epoch=2)
        fit(bp,resumed,m,device='cpu',epochs=4,diagnostic=True,resume=True)
        l=torch.load(direct/'final_fit.pt',weights_only=True)
        r=torch.load(resumed/'final_fit.pt',weights_only=True)
        for key in ['model','optimizer','scheduler','training_MC_state','native_solver','training_usage']:
            assert _same(l[key],r[key]),(m,key)
    passed('exact_resume_BA_MC_CrossModal_text_and_LPplusplus_accumulated_alpha_state')
    small=_fixture(); small['manifest']['dataset']='eurosat'
    small['manifest']['identity_hash']=canonical_hash({k:v for k,v in small['manifest'].items() if k!='identity_hash'})
    sp=out/'tiny_synthetic_bank.pt'; torch.save(small,sp)
    duration=out/'duration'
    r=fit(sp,duration,'LA',device='cpu',epochs=101,diagnostic=True)
    assert 'fit_epoch_0100.pt' in r['snapshot_sha256']
    restored=_restore(duration,'cpu',checkpoint_name='fit_epoch_0100.pt')
    assert restored[2]['next_epoch']==100
    passed('checkpoint100_identity_and_duration_restore')
    fit(sp,out/'LA_random_off', 'LA',device='cpu',epochs=2,diagnostic=True,variant='ablation',train_view_count=1,
        adapter_options={'training_l2_weight':0.,'initialization':'random_normmatched','initialization_seed':18})
    passed('LA_W04_and_W07_profile_driven_fit')
    # Single-output benchmark versus the same-draw V2-compatible LA math.
    _,cfg,_,bk,la,xx,yy,dev=_restore(duration,'cpu')
    la.build_posterior(xx.flatten(0,1)[:6],yy.repeat_interleave(20)[:6])
    noise=torch.randn(7,*la.prototypes.shape,generator=g)
    left=la.predict_proba(bk['test_features'],mc_samples=7,noise=noise)
    right=probability_only(la,bk['test_features'],mc_samples=7,generator=g,noise=noise)
    torch.testing.assert_close(left.double(),right,atol=2e-6,rtol=0)
    b=benchmark(la,bk['test_features'][:1],generator=g,mc_samples=7,warmup=1,repeats=2,
                diagnostic=True,metadata={'synthetic_fixture':True})
    assert len(b['raw_repeat_seconds'])==2 and not b['scientific_efficiency_result']
    passed('analytic_probability_only_benchmark_matches_same_draw_LA')
    real_tag={**small,'metadata':{**small['metadata'],'synthetic_fixture':False}}
    bad=out/'not_a_real_bank.pt'; torch.save(real_tag,bad)
    try: fit(bad,out/'must_not_start','LA',device='cpu',diagnostic=True,epochs=2)
    except PermissionError: pass
    else: raise AssertionError('Real-tagged data bypassed the execution gate')
    assert not (out/'must_not_start').exists()
    passed('real_data_execution_gate_rejects_before_output_or_fitting')
    result=dict(status='passed',scope='synthetic_CPU_engineering_not_scientific',checks=checks,
                count=len(checks),real_backbone_loaded=False,real_data_evaluated=False,GPU_or_SSH=False)
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True)
    check(parser.parse_args().output)
