"""Evaluate clean and nine fixed corruptions of one fitted, unchanged center."""
import argparse
import json
from pathlib import Path
import traceback

import torch

from .data import file_sha256,canonical_hash
from .corruptions import PANEL
from .feature_partitions import validate_partition
from .evaluation import _metrics
from .permissions import require_execution
from .profiling import PhaseRecorder
from .sessions import predict_session


def evaluate_corruptions(run_dir,output,conditions,*,device='cuda',mc_samples=1000,logical_batch=256):
    from .run_formal import _restore,_posterior,_rng
    root,cfg,_,bank,adapter,x,y,dev=_restore(run_dir,device)
    diagnostic=cfg['diagnostic_only']
    require_execution('OOD',diagnostic=diagnostic,metadata=bank['metadata'],device=dev)
    if cfg['method'] not in ('CLAP','BA','LA'):
        raise ValueError('Fixed corruption panel requires CLAP/BA/LA')
    if not diagnostic:
        if (bank['manifest']['dataset'] not in ('eurosat','caltech101') or bank['manifest']['shot'] not in (1,2)
                or mc_samples!=1000 or logical_batch!=256):
            raise ValueError('Use the prespecified RN50 1/2shot corruption protocol')
        if bank['metadata'].get('backbone_weights_sha256')!='afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762':
            raise ValueError('The current corruption panel binds RN50')
    expected={(kind,int(level)) for kind,levels in PANEL.items() for level in levels}
    actual=set();prepared={}
    ids=[r['id'] for r in bank['manifest']['test']];labels=bank['test_labels']
    for name,item in conditions.items():
        validate_partition(item)
        cond=item['condition'];key=(cond['corruption'],cond['severity'])
        if key not in expected or key in actual or item['partition_kind']!='corruption':
            raise ValueError('Duplicate or unplanned corruption condition')
        actual.add(key)
        if (item['role']!='id_test' or item['ids']!=ids or not torch.equal(item['labels'],labels)
                or item['features'].shape!=bank['test_features'].shape
                or cond['corruption_seed']!=20261030
                or cond['parameters']!=PANEL[key[0]][key[1]]
                or cond['pixel_position']!='after_deterministic_geometry_before_normalization'):
            raise ValueError('Corruption IDs/labels/dimensions/recipe do not match the fixed test panel')
        if not diagnostic and item.get('diagnostic_only'):
            raise ValueError('Diagnostic corruptions cannot enter a research run')
        for field in ('backbone_weights_sha256','backbone_weight_manifest_sha256','stored_features','feature_dtype','processor_source'):
            if field in bank['metadata'] and item['metadata'].get(field)!=bank['metadata'][field]:
                raise ValueError('Corruption encoder metadata differs from the source bank: '+field)
        if item['metadata'].get('partition_condition')!=cond:
            raise ValueError('Partition condition metadata disagrees with the payload')
        prepared[name]=item
    if actual!=expected:
        raise ValueError('The complete three-corruption by three-severity panel is required')
    target=Path(output).resolve();target.mkdir(parents=True,exist_ok=False)
    recorder=PhaseRecorder(dev)
    report=dict(schema='LA_V3_CORRUPTION_EVALUATION',status='running',method=cfg['method'],
        diagnostic_only=diagnostic,formal_results=not diagnostic,no_refitting=True,temperature=1.,
        MC=mc_samples,logical_batch=logical_batch,fit_checkpoint_sha256=file_sha256(root/'final_fit.pt'),
        bank_sha256=cfg['bank_sha256'],phases=recorder.records,metrics={})
    try:
        if cfg['method']=='LA':
            if not (root/'posterior_full.pt').exists():
                require_execution('posterior',diagnostic=diagnostic,metadata=bank['metadata'],device=dev)
            _posterior(root,cfg,bank,adapter,x,y,recorder,posterior_limit=None,batch_size=8)
        payloads={'clean':dict(features=bank['test_features'],ids=ids,labels=labels)}
        payloads.update(prepared);saved={};rng_hashes=set()
        for name,item in payloads.items():
            rng,_=_rng(cfg['MC_seed'],cfg['method'],'corruption_paired_prediction')
            with recorder.phase('head_prediction_'+name):
                session=predict_session(adapter,{'test':dict(features=item['features'],ids=ids,
                    labels=labels,role='id_test')},generator=rng,mc_samples=mc_samples,logical_batch=logical_batch)
            receipt=session['rng_receipt'];rng_hashes.add((receipt['initial_state_sha256'],receipt['final_state_sha256']))
            test=session['partitions']['test'];report['metrics'][name]=_metrics(test['probabilities'],labels,ids)
            saved[name]=dict(session=session,condition=item.get('condition',{'kind':'clean'}),
                source_provenance=item.get('provenance'),feature_sha256=item.get('feature_sha256'))
        if len(rng_hashes)!=1:
            raise RuntimeError('Paired corruption sessions consumed different private draws')
        torch.save(saved,target/'probabilities.pt')
        report.update(status='corruption_evaluation_complete',condition_count=len(prepared),
            probabilities_sha256=file_sha256(target/'probabilities.pt'),
            all_conditions_same_initial_and_final_RNG=True,
            initial_final_RNG_sha256=list(next(iter(rng_hashes))),
            damage_results_are_not_adversarial_attack_evidence=True)
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        raise
    finally:
        (target/'evaluation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,
                                                              allow_nan=False)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    p.add_argument('--output',required=True);p.add_argument('--condition-map',required=True)
    p.add_argument('--device',default='cuda');a=p.parse_args()
    paths=json.loads(Path(a.condition_map).read_text(encoding='utf-8'))
    conditions={k:torch.load(v,map_location='cpu',weights_only=True) for k,v in paths.items()}
    r=evaluate_corruptions(a.run,a.output,conditions,device=a.device)
    print(json.dumps({'status':r['status'],'diagnostic_only':r['diagnostic_only']}))


if __name__=='__main__':main()
