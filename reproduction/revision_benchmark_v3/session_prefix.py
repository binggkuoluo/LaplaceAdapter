"""Actual maximum-draw prefixes over complete ID/OOD/calibration sessions.

Every LA partition shares one actual global delta. Each BA logical batch draws
maximum-L once, then slices that tensor for all prefixes and both aggregations.
One artifact is one explicitly chosen MC stream, never three repetitions.
"""
import argparse
import json
from pathlib import Path
import traceback

import torch

from .curvature import tensor_sha256
from .predictors import make_noise,predict_prefixes,predict_ba_prefixes
from .sessions import (_reference,_partitions,_state_identity,_cpu,_join,_scores,_entropy,
                       SCORE_DEFINITIONS,evaluate_ood_session,SCHEMA as SESSION_SCHEMA)
from .data import canonical_hash,file_sha256
from .evaluation import _ood_inputs,_calibration_input,_metrics,_integer,_name
from .permissions import require_execution
from .profiling import PhaseRecorder


def _prefixes(values):
    values=list(values)
    if not values or any(isinstance(v,bool) or not isinstance(v,int) or v<1 for v in values) or len(set(values))!=len(values):
        raise ValueError('Prefixes must be unique positive integer counts')
    return sorted(values)


def _error(a,b):
    error=(a-b).abs();tv=error.sum(-1)*.5
    return {'mean_probability_TV_to_Lmax':float(tv.mean()),'p95_probability_TV_to_Lmax':float(torch.quantile(tv,.95)),
        'maximum_probability_TV_to_Lmax':float(tv.max()),'maximum_probability_absolute_error_to_Lmax':float(error.max()),
        'top1_disagreement_fraction_to_Lmax':float((a.argmax(-1)!=b.argmax(-1)).double().mean()),
        'reference_is_finite_maximum_L_not_exact_integral':True}


@torch.no_grad()
def predict_prefix_session(adapter,partitions,prefixes,*,generator,logical_batch=256,temperature=1.,draw_chunk_size=64):
    counts=_prefixes(prefixes);maximum=counts[-1]
    _integer(logical_batch,'logical_batch');_integer(draw_chunk_size,'draw_chunk_size')
    if not isinstance(generator,torch.Generator):raise ValueError('An explicit private generator is required')
    if adapter.method_id not in ('LA','BA'):raise ValueError('True stochastic session prefixes support LA and BA only')
    prepared=_partitions(partitions,_reference(adapter));initial=generator.get_state().clone()
    method=adapter.method_id
    rng={'initial_state':initial.cpu(),'initial_state_sha256':tensor_sha256(initial),
         'generator_device':str(generator.device),'maximum_MC':maximum,'batch_draws':[],'global_RNG_consumed':False}
    state_hash=_state_identity(adapter);delta=None
    if method=='LA':
        center=adapter.prototypes.detach()
        if adapter.ggn_cov is None or adapter.prototypes_map is None or not torch.equal(center,adapter.prototypes_map):
            raise ValueError('A previously built LA posterior at the unchanged center is required')
        cov=adapter.ggn_cov.to(center)
        if cov.shape!=center.shape or not torch.isfinite(cov).all() or (cov<0).any():raise ValueError('Invalid covariance')
        noise,receipt=make_noise(adapter,maximum,generator=generator)
        delta=(center[None]+noise.to(center)*cov.sqrt()[None])-center[None]
        rng.update(global_LA_draw=receipt,actual_delta_sha256=tensor_sha256(delta),
                   prefix_actual_delta_sha256={str(k):tensor_sha256(delta[:k]) for k in counts})
        del noise
    sessions={str(k):{'schema':SESSION_SCHEMA,'partitions':{},'rng_receipt':rng,'metadata':{
        'method_id':method,'adapter_state_sha256':state_hash,'partition_order':list(prepared),
        'logical_batch':logical_batch,'requested_MC':k,'maximum_actual_MC':maximum,'temperature':float(temperature),
        'energy_temperature':1.,'output_temperature_scaling':False,'score_definitions':dict(SCORE_DEFINITIONS),
        'aggregation':'probability_mean' if method=='LA' else 'official_logit_mean',
        'draw_scope':'one_actual_delta_shared_all_ID_OOD_calibration' if method=='LA' else 'BA_partition_local_logical_batch',
        'prefix_rule':'slice_actual_maximum_noise_or_delta_tensor_no_redraw_by_shape',
        'prefix_quality_cost_not_independent_L_timing':True,
        'MI_EH_variance_belong_to':'primary_probability_mean' if method=='LA' else 'controls.probability_mean_only'}} for k in counts}
    training=adapter.training;adapter.eval()
    try:
        for name,partition in prepared.items():
            rows={k:[] for k in counts};controls={k:[] for k in counts};receipts=[]
            for start in range(0,len(partition['features']),logical_batch):
                features=partition['features'][start:start+logical_batch]
                if method=='LA':
                    output=predict_prefixes(adapter,features,delta,counts,temperature=temperature,draw_chunk_size=draw_chunk_size)
                    for k in counts:rows[k].append(_cpu(output['prefixes'][k]))
                else:
                    noise,receipt=make_noise(adapter,maximum,generator=generator)
                    receipt.update(partition=name,logical_batch_start=start,logical_batch_count=len(features),
                        MC_draw_scope='one_BA_logical_batch_only',
                        prefix_noise_sha256={str(k):tensor_sha256(noise[:k]) for k in counts})
                    rng['batch_draws'].append(receipt)
                    output=predict_ba_prefixes(adapter,features,noise,counts,temperature=temperature,draw_chunk_size=draw_chunk_size)
                    for k in counts:
                        entry=output['prefixes'][k];stats=entry['statistics_of_probability_mean']
                        rows[k].append(_cpu({'probabilities':entry['probabilities'],'predictive_entropy':_entropy(entry['probabilities']),
                            'mean_raw_logits':stats['mean_raw_logits'],'energy_of_mean_logits':stats['energy_of_mean_logits'],'MC_samples':k}))
                        controls[k].append(_cpu(stats))
                    del noise
                receipts.append(output['metadata'])
            for k in counts:
                joined=_join(rows[k]);labels=partition['labels']
                if partition['role']!='ood' and ((labels<0).any() or (labels>=joined['probabilities'].shape[1]).any()):
                    raise ValueError('ID labels outside predictor class range')
                item={'ids':partition['ids'],'ids_sha256':canonical_hash(partition['ids']),'labels':labels,'role':partition['role'],
                    'probabilities':joined['probabilities'],'predictive_statistics':joined,
                    'scores':_scores(joined,posterior=method=='LA'),'controls':{},'predictor_batch_receipts':receipts}
                if controls[k]:
                    stats=_join(controls[k]);item['controls']['probability_mean']={'probabilities':stats['probabilities'],
                        'predictive_statistics':stats,'scores':_scores(stats,posterior=True),
                        'identity':'BA_probability_mean_same_actual_prefix_control_not_released_default'}
                sessions[str(k)]['partitions'][name]=item
    finally:adapter.train(training)
    final=generator.get_state().clone();rng.update(final_state=final.cpu(),final_state_sha256=tensor_sha256(final),
        RNG_unchanged=bool(torch.equal(initial,final)))
    errors={}
    for name in prepared:
        reference=sessions[str(maximum)]['partitions'][name];errors[name]={}
        for k in counts:
            item=sessions[str(k)]['partitions'][name]
            values={'primary':_error(item['probabilities'],reference['probabilities'])}
            if method=='BA':values['probability_mean']=_error(item['controls']['probability_mean']['probabilities'],reference['controls']['probability_mean']['probabilities'])
            errors[name][str(k)]=values
    return {'schema':'LA_V3_ACTUAL_SESSION_PREFIXES_V1','sessions':sessions,'rng_receipt':rng,
            'prefixes':counts,'maximum_MC':maximum,'prefix_errors':errors,
            'actual_draw_prefixes_not_same_seed_independent_shapes':True,'independent_MC_streams_in_artifact':1}


def run_prefix_session(run_dir,output_dir,*,device='cuda',prefixes=(1,5,10,20,50,100,200,500,1000),
                       mc_repeat=0,ood_banks,include_calibration=False,logical_batch=256,temperature=1.,
                       posterior_batch_size=8,draw_chunk_size=64):
    from .run_formal import _restore,_posterior,_rng,_sources
    from .protocol import load_protocol
    if isinstance(mc_repeat,bool) or mc_repeat not in (0,1,2):raise ValueError('Select one explicit MC repeat 0/1/2')
    counts=_prefixes(prefixes);_integer(posterior_batch_size,'posterior_batch_size')
    out,config,checkpoint,bank,adapter,x,y,dev=_restore(run_dir,device)
    require_execution('OOD',diagnostic=config['diagnostic_only'],metadata=bank['metadata'],device=dev)
    if config['method'] not in ('BA','LA'):raise ValueError('MC-prefix OOD sessions support BA/LA only')
    if not config['diagnostic_only']:
        protocol=load_protocol()
        if (bank['manifest'].get('training_regime')!='full_ID' or bank['manifest']['dataset']!='cifar10'
                or bank['metadata'].get('backbone_weights_sha256')!='afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762'
                or counts!=protocol['MC']['grid'] or logical_batch!=256 or temperature!=1.):
            raise ValueError('Formal OOD MC curves require fixed CIFAR full-ID/RN50/T1/grid/logical256 protocol')
    extra,provenance=_ood_inputs(ood_banks,bank,diagnostic=config['diagnostic_only'])
    if len(extra)!=6:raise ValueError('This OOD prefix scope requires all six sets, including diagnostic acceptance')
    parts={'test':{'features':bank['test_features'],'ids':[r['id'] for r in bank['manifest']['test']],
                   'labels':bank['test_labels'],'role':'id_test'},**extra}
    if include_calibration:parts['calibration']=_calibration_input(bank)
    target=Path(output_dir).resolve();target.mkdir(parents=True,exist_ok=False)
    recorder=PhaseRecorder(dev);seed=config['MC_seed']+10000*mc_repeat
    report={'schema':'LA_V3_OOD_MC_PREFIX_RUN_V1','status':'running','operation':'MC_prefix','method':config['method'],
        'scope':'synthetic_engineering_not_scientific' if config['diagnostic_only'] else 'authorized_mechanism_experiment',
        'scientific_results':not config['diagnostic_only'],'diagnostic_only':config['diagnostic_only'],
        'run_dir':str(out),'config_sha256':canonical_hash(config),'bank_sha256':config['bank_sha256'],
        'fit_checkpoint_sha256':file_sha256(out/'final_fit.pt'),'manifest_identity_hash':bank['manifest']['identity_hash'],
        'MC_repeat':mc_repeat,'MC_seed':seed,'MC_samples':counts[-1],'prefixes':counts,'temperature':temperature,
        'logical_batch':logical_batch,'source_hashes':_sources(),'OOD_feature_provenance':provenance,
        'phases':recorder.records,'metrics':{},'OOD_metrics':{},'independent_MC_streams_in_artifact':1,
        'three_MC_streams_require_three_explicit_tasks':True,'quality_curve_not_independent_L_efficiency':True}
    def save():
        (target/'evaluation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    try:
        if config['method']=='LA':
            if not (out/'posterior_full.pt').exists():require_execution('posterior',diagnostic=config['diagnostic_only'],metadata=bank['metadata'],device=dev)
            report['posterior']=_posterior(out,config,bank,adapter,x,y,recorder,batch_size=posterior_batch_size)
        center=adapter.prototypes if config['method']=='LA' else adapter.text_features_unnorm_mean
        report['identity']={'center_sha256':tensor_sha256(center)}
        with recorder.phase('feature_transfer'):
            for item in parts.values():item['features']=item['features'].to(dev)
        rng,derived=_rng(seed,config['method'],'prediction');report['derived_MC_seed']=derived
        with recorder.phase('all_prefixes_whole_ID_OOD_session_multioutput_collection'):
            result=predict_prefix_session(adapter,parts,counts,generator=rng,logical_batch=logical_batch,
                temperature=temperature,draw_chunk_size=draw_chunk_size)
        torch.save({'prefix_sessions':result,'class_names':bank['manifest']['classnames'],
                    'bank_sha256':config['bank_sha256'],'OOD_feature_provenance':provenance},target/'probabilities.pt')
        torch.save({'RNG_records':result['rng_receipt'],'actual_draws_saved':False,
                    'draws_recoverable_from_state_and_unchanged_adapter':True},target/'rng_and_draws.pt')
        with recorder.phase('saved_prefix_ID_and_per_set_OOD_metrics'):
            for k in counts:
                session=result['sessions'][str(k)];test=session['partitions']['test']
                key=('LA_linearized_L' if config['method']=='LA' else 'BA_released_L')+str(k)
                report['metrics'][key]=_metrics(test['probabilities'],test['labels'],test['ids'])
                report['OOD_metrics'][str(k)]={'primary':evaluate_ood_session(session,id_partition='test')}
                if config['method']=='BA':
                    control=test['controls']['probability_mean']
                    report['metrics']['BA_probability_mean_L'+str(k)]=_metrics(control['probabilities'],test['labels'],test['ids'])
                    report['OOD_metrics'][str(k)]['BA_probability_mean']=evaluate_ood_session(session,id_partition='test',aggregation='probability_mean')
        if tensor_sha256(center)!=report['identity']['center_sha256']:raise RuntimeError('Prediction changed the fitted center')
        report.update(status='complete',probabilities_sha256=file_sha256(target/'probabilities.pt'),
            RNG_artifact_sha256=file_sha256(target/'rng_and_draws.pt'),prefix_errors=result['prefix_errors'],
            initial_MC_state_sha256=result['rng_receipt']['initial_state_sha256'],
            final_MC_state_sha256=result['rng_receipt']['final_state_sha256'],full_test=True)
        save();return report
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc());save();raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--ood-feature-map',required=True)
    parser.add_argument('--device',default='cuda');parser.add_argument('--mc-repeat',type=int,choices=(0,1,2),required=True)
    parser.add_argument('--prefixes',nargs='+',type=int,default=[1,5,10,20,50,100,200,500,1000])
    parser.add_argument('--logical-batch',type=int,default=256);parser.add_argument('--draw-chunk-size',type=int,default=64)
    parser.add_argument('--include-calibration',action='store_true')
    args=parser.parse_args();mapping=json.loads(Path(args.ood_feature_map).read_text(encoding='utf-8'))
    banks={name:torch.load(path,map_location='cpu',weights_only=True) for name,path in mapping.items()}
    report=run_prefix_session(args.run,args.output,device=args.device,prefixes=args.prefixes,mc_repeat=args.mc_repeat,
        ood_banks=banks,include_calibration=args.include_calibration,logical_batch=args.logical_batch,draw_chunk_size=args.draw_chunk_size)
    print(json.dumps({key:report[key] for key in ('status','scientific_results','MC_repeat','prefixes')}))


if __name__=='__main__':main()
