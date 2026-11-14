"""Small CPU synthetic acceptance of reference and controlled cost bridges."""
import argparse
import copy
import json
from pathlib import Path

import torch

from .check_integration import _fixture
from .data import canonical_hash
from .curvature import tensor_sha256
from .training import fit
from .evaluation import evaluate_run,_ood_inputs
from .reference_driver import zero_shot,saved_ensemble
from .controlled_efficiency import run_head_cost,run_fit_cost,run_posterior_cost,run_scale_cost
from .corruption_evaluation import evaluate_corruptions
from .corruptions import PANEL


class DummyImageEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('weights',torch.randn(3,12,generator=torch.Generator().manual_seed(17)))
    def forward(self,pixels):
        return pixels.mean((2,3))@self.weights


def check(output):
    torch.set_num_threads(4)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    bank=_fixture();g=torch.Generator().manual_seed(30)
    cal=[{'id':'cal/%d'%i,'label':i%3} for i in range(6)]
    bank['manifest'].update(validation=cal,calibration=cal,unused_validation=[],
                            calibration_per_class=2,split_sha256='0'*64)
    bank['manifest']['identity_hash']=canonical_hash({k:v for k,v in bank['manifest'].items() if k!='identity_hash'})
    cal_features=torch.randn(6,12,generator=g)
    bank.update(calibration_features=cal_features.clone(),validation_features=cal_features.clone(),
                calibration_labels=torch.arange(6)%3,validation_labels=torch.arange(6)%3)
    bp=out/'synthetic_bank.pt';torch.save(bank,bp)
    ood={}
    for i,name in enumerate(['TinyImageNet_resize','LSUN_resize','SUN_historical_subset','DTD_full','Flowers_full','iNaturalist_historical_subset']):
        features=torch.randn(3+i,12,generator=g);ids=[name+'/'+str(j) for j in range(len(features))]
        ood[name]=dict(features=features,ids=ids,role='ood',feature_sha256=tensor_sha256(features),
                        ids_sha256=canonical_hash(ids),metadata={'synthetic_fixture':True},
                        provenance={'manifest_sha256':canonical_hash(ids)})
    checks=[]
    def passed(name):checks.append(dict(name=name,status='passed'))
    z=zero_shot(bp,out/'ZS',device='cpu',diagnostic=True,ood_banks=ood)
    assert z['status']=='reference_complete' and len(z['OOD_metrics'])>0
    passed('zero_shot_full_saved_synthetic_OOD_session')
    # Pure validation fixtures: no research model is created or evaluated.
    counts={'TinyImageNet_resize':10000,'LSUN_resize':10000,'SUN_historical_subset':10000,
            'DTD_full':5640,'Flowers_full':8189,'iNaturalist_historical_subset':10000}
    dsids={'DTD_full':'DTD','Flowers_full':'OxfordFlowers102'}
    formal_validation={}
    for name,count in counts.items():
        features=torch.ones(count,12);vids=[name+'/validation_fixture/'+str(i) for i in range(count)]
        originals=[dict(id=i,image_sha256=canonical_hash(i),image_identity_encoding='synthetic_validator_fixture') for i in vids]
        formal_validation[name]=dict(features=features,ids=vids,role='ood',dataset_id=dsids.get(name,name),
            feature_sha256=tensor_sha256(features),ids_sha256=canonical_hash(vids),metadata={'synthetic_fixture':False},
            provenance={'source_sha256':canonical_hash(name),'original_image_byte_identities':originals,
                        'original_image_byte_identities_sha256':canonical_hash(originals)})
    validation_bank=dict(text_prototypes=bank['text_prototypes'],metadata={'synthetic_fixture':False,'backbone_weights_sha256':'a'*64})
    for value in formal_validation.values():value['metadata']['backbone_weights_sha256']='a'*64
    valid,_=_ood_inputs(formal_validation,validation_bank,diagnostic=False)
    assert len(valid)==6
    bad=copy.deepcopy(formal_validation);bad['LSUN_resize']['dataset_id']='TinyImageNet_resize'
    try:_ood_inputs(bad,validation_bank,diagnostic=False)
    except ValueError:pass
    else:raise AssertionError('Swapped equal-size OOD identities accepted')
    bad=copy.deepcopy(formal_validation);bad['LSUN_resize']['provenance']['original_image_byte_identities']=[]
    try:_ood_inputs(bad,validation_bank,diagnostic=False)
    except ValueError:pass
    else:raise AssertionError('Missing original byte identity accepted')
    del formal_validation,bad,valid
    passed('formal_OOD_validator_pure_synthetic_count_source_name_and_original_SHA_guards')
    members=[]
    for i in range(3):
        folder=out/('member%d'%i)
        fit(bp,folder,'CLAP',device='cpu',diagnostic=True,epochs=2,
            batch_seed=21001+1000*i,augmentation_seed=21002+1000*i)
        evaluate_run(folder,device='cpu',mc_samples=3,include_calibration=True,ood_banks=ood)
        members.append(folder/'evaluation_mc3')
    e=saved_ensemble(members,out/'ensemble',outer_repeat_id=1)
    result=torch.load(out/'ensemble/probabilities.pt',weights_only=True)['session']['partitions']['test']['probabilities']
    expected=torch.stack([torch.load(p/'probabilities.pt',weights_only=True)['session']['partitions']['test']['probabilities'] for p in members]).mean(0)
    torch.testing.assert_close(result,expected,atol=0,rtol=0)
    assert e['member_count']==3 and e['members_are_not_outer_repetitions']
    passed('three_distinct_training_streams_ID_aligned_ensemble_and_all_member_costs')
    try:saved_ensemble([members[0]]*3,out/'must_not_start',outer_repeat_id=1)
    except ValueError:pass
    else:raise AssertionError('Duplicate members accepted')
    assert not (out/'must_not_start').exists()
    passed('duplicate_ensemble_member_rejection')
    for m in ['CLAP','BA','LA']:
        r=run_fit_cost(bp,out/('cost_fit_'+m),m,device='cpu',diagnostic=True,repeat_id=1,epochs=1)
        assert r['diagnostic_only'] and r['repeats_are_not_statistical_seeds']
    passed('controlled_fit_and_LA_posterior_cost_bridge')
    la=out/'cost_fit_LA'
    for st in ['diag','classblock','full','classblock_marginal_diag']:
        r=run_posterior_cost(la,out/('posterior_'+st),structure=st,repeat_id=1,device='cpu')
        assert r['status']=='cost_complete' and r['resource_guard']['deadline_is_cooperative_not_hard_process_timeout']
    passed('four_direct_structured_cost_conditions_with_guard')
    for mode in ['feature_calls','full_test_session','image_tensor_calls']:
        kw={}
        if mode=='image_tensor_calls':kw=dict(encoder=DummyImageEncoder(),image_tensor=torch.randn(1,3,224,224,generator=g))
        r=run_head_cost(la,out/('cost_'+mode),mode=mode,device='cpu',warmup=1,repeats=2,
                        session_repeats=3,mc_samples=3,**kw)
        assert r['diagnostic_only']
    passed('single_output_feature_dummy_image_and_three_full_session_costs')
    for m in ['CLAP','BA','LA','deterministic_same_LA_center']:
        r=run_scale_cost(out/('scale_'+m),method=m,dimensions=dict(N=6,C=3,d=4,L=3,A=20),
                         device='cpu',diagnostic=True,diagnostic_MC=3)
        assert r['status']=='cost_complete' and not r['scientific_quality_metrics_emitted']
    passed('four_synthetic_cost_only_models_no_quality_metrics')
    conditions={}
    ids=[r['id'] for r in bank['manifest']['test']]
    for kind,levels in PANEL.items():
        for level,params in levels.items():
            name=kind+'_'+str(level);features=torch.randn(*bank['test_features'].shape,generator=g)
            cond=dict(kind='corruption',corruption=kind,severity=level,parameters=params,
                      corruption_seed=20261030,pixel_position='after_deterministic_geometry_before_normalization')
            conditions[name]=dict(schema='LA_FEATURE_PARTITION_V1',partition_kind='corruption',
                condition=cond,features=features,ids=ids,labels=bank['test_labels'],role='id_test',
                feature_sha256=tensor_sha256(features),ids_sha256=canonical_hash(ids),
                provenance={'source_sha256':canonical_hash(name)},
                metadata={'synthetic_fixture':True,'partition_condition':cond},diagnostic_only=True)
    for m in ['CLAP','BA','LA']:
        r=evaluate_corruptions(out/('cost_fit_'+m),out/('damage_'+m),conditions,device='cpu',mc_samples=3)
        assert r['condition_count']==9 and r['all_conditions_same_initial_and_final_RNG']
    passed('three_models_clean_and_nine_corruptions_exact_ID_recipe_and_paired_RNG')
    report=dict(status='passed',scope='synthetic_CPU_engineering_not_scientific',checks=checks,
                count=len(checks),real_images_pretrained_weights_GPU_SSH_used=False)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'}))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    check(p.parse_args().output)
