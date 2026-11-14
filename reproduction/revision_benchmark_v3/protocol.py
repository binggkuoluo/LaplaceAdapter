"""One versioned implementation baseline; planning never launches a job."""
import copy
import hashlib
import json
from .portable_paths import records_root, asset_path
from pathlib import Path

ROOT=records_root(Path(__file__).resolve().parent.parent)


def load_protocol():
    source=ROOT/'execution_tracking/共同实验协议_候选V0.1_20261030.json'
    data=copy.deepcopy(json.loads(source.read_text(encoding='utf-8')))
    data.update(schema='LA_IMPLEMENTATION_BASELINE_V3',protocol_id='LA-FAIR-V3-IMPLEMENTATION-20261030',
                status='IMPLEMENTATION_AND_SYNTHETIC_CPU_CHECKS_AUTHORIZED_REAL_RUNS_HELD',
                source_protocol=str(source.relative_to(ROOT)),source_addendum='execution_tracking/面板选择依据与覆盖率补充建议_20261030.txt',
                new_training_authorized=False,new_inference_authorized=False,new_posterior_authorized=False,
                automatic_launch_authorized=False,implementation_complete=False)
    data['panels']['mechanism_boundary']={'datasets':['caltech101','eurosat','sun397'],'shots':[32],'seeds':[1,2,3],
                                        'backbones':['RN50'],'work_packages':['W01','W02']}
    data['panels']['structured_curvature_supplement']={'datasets':['dtd'],'shots':[1,16],'seeds':[1,2,3],
                                                     'backbones':['RN50'],'structures':['GGN_diag','GGN_classblock']}
    data['panels']['image_corruption']['datasets']=['eurosat','caltech101']
    data['statistics']['families']['coverage_AURC']=40
    data['statistics']['coverage_primary_thresholds']=[.8,.9,.99]
    data['statistics']['coverage_primary_metrics']=['sample_coverage','selected_true_class_coverage','predicted_class_diversity','AURC']
    data['metrics']['per_class_diagnostics_required']=True
    data['metrics']['risk_fixed_coverage']=[.2,.5,.8]
    data['panels']['structured_curvature']['FP64_top3_cap_bridge_separate_from_frozen_FP32']=True
    data['training']['CIFAR_shared_text_template']='a photo of a {}.'
    data['efficiency']['MC_independent_timing_panel']={'datasets':['eurosat','sun397'],'shots':[16],
        'backbones':['RN50','ViT-B/16'],'training_seed':1,'methods':['BA','LA'],'MC_grid':data['MC']['grid']}
    data['source_protocol_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    data['source_addendum_sha256']=hashlib.sha256((ROOT/data['source_addendum']).read_bytes()).hexdigest()
    data['engineering_authorization']={'user_request':'可以 你可以完成你提出的上述任务吗？还是需要我来确定什么？帮助什么？',
                                       'local_code_and_synthetic_CPU_checks':True,'real_image_encoder_loading':False,
                                       'historical_model_reevaluation':False,'GPU_or_SSH_execution':False}
    return data


def role_seeds(outer_seed, *, member=0, mc_repeat=0):
    if outer_seed not in (1,2,3) or member not in (0,1,2) or mc_repeat not in (0,1,2):
        raise ValueError('Outside the prespecified random-stream axes')
    offset=100*(outer_seed-1)
    return dict(batch_seed=21001+offset+1000*member,
                augmentation_seed=21002+offset+1000*member,
                mc_seed=21003+offset+10000*mc_repeat,
                initialization_seed=21004+offset,text_seed=21005+offset)
