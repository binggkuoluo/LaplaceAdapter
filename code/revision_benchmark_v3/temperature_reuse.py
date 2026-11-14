"""OFFLINE DRAFT: reuse temperature-independent raw computations, never live-patch.

Drop-in candidate for support_temperature.evaluate_grid only. Full T1/selected
sessions remain native predict_session outputs. No fit, data load or CLI launch.
"""
import math
import torch
from revision_benchmark_v3 import support_temperature as original
from revision_benchmark_v3.curvature import tensor_sha256,normalized_logits_and_jacobian_blocks
from revision_benchmark_v3.data import canonical_hash
from revision_benchmark_v3.metrics import evaluate
from revision_benchmark_v3.predictors import make_noise,_draw_logits
from revision_benchmark_v3.sessions import predict_session,_state_identity


def _need(ok,message):
    if not ok:raise ValueError(message)


def _row(probabilities,y,ids,temperature,signature):
    scores=evaluate(probabilities.double().cpu().numpy(),y.cpu().numpy(),sample_ids=list(ids),
                    bins=10,include_curve=False,include_per_class=False)
    row=dict(temperature=temperature,ece10_percent=scores['ece_percent'],nll=scores['nll'],
             aece10_percent=scores['aece_percent'],brier_sum_classes=scores['brier_sum_classes'],
             accuracy_percent=scores['accuracy_percent'],selection_count=len(ids),
             selection_role=original.ROLE,original_objective_weight=1.,
             draw_signature_sha256=canonical_hash(signature))
    _need(all(math.isfinite(float(row[k]))for k in ['ece10_percent','nll','aece10_percent',
                                                  'brier_sum_classes','accuracy_percent']),
          'Nonfinite support candidate metric; no selection fallback')
    return row


def _partition(features,labels,ids):
    return {'train_support_selection':dict(features=features,labels=labels,ids=list(ids),role=original.ROLE)}


def _native(adapter,features,y,ids,generator,initial,temperature,mc_samples,logical_batch,draw_chunk_size):
    generator.set_state(initial)
    return predict_session(adapter,_partition(features,y,ids),generator=generator,
        mc_samples=mc_samples,logical_batch=logical_batch,temperature=temperature,draw_chunk_size=draw_chunk_size)


def _validate_saved_ba(session,adapter,x,y,ids,initial,mc_samples,logical_batch,feature_provenance):
    """Caller must pin original selection receipt/session bytes before passing them."""
    meta=session['metadata'];item=session['partitions']['train_support_selection']
    _need(set(session['partitions'])=={'train_support_selection'} and item['role']==original.ROLE,
          'Only the original training-support session; never test/OOD logits')
    _need(item['ids']==list(ids)and torch.equal(item['labels'].cpu(),y.cpu()),'Saved ordered support IDs/labels differ')
    _need(meta['method_id']=='BA'and meta['temperature']==1. and meta['requested_MC']==mc_samples
          and meta['logical_batch']==logical_batch and meta['aggregation']=='official_logit_mean'
          and meta['adapter_state_sha256']==_state_identity(adapter),'Saved BA adapter/session contract differs')
    _need(torch.equal(session['rng_receipt']['initial_state'],initial.cpu()),'Saved support private RNG differs')
    _need(isinstance(feature_provenance,dict)and feature_provenance.get('receipt_and_session_raw_SHA_verified')is True
          and feature_provenance.get('selection_receipt_addon_feature_sha256')==tensor_sha256(x)
          and feature_provenance.get('selection_role')==original.ROLE,
          'Saved session requires verified receipt/addon raw-feature binding; IDs alone are insufficient')
    _need(item['predictive_statistics']['mean_raw_logits'].shape==(len(ids),adapter.text_features_unnorm_mean.shape[0]),
          'Saved BA mean logits shape differs')


@torch.no_grad()
def evaluate_grid(adapter,features,labels,ids,*,generator,grid=original.T_GRID,mc_samples=1000,
                  logical_batch=256,draw_chunk_size=64,diagnostic=False,
                  saved_T1_support_session=None,saved_T1_feature_provenance=None):
    """Candidate preserves original RNG, 34 temperatures, chunk reductions and output.

    BA: native T1 mean-raw-logits -> per-temperature original-dtype softmax.
    LA: one actual delta and raw [64,B,C] chunk -> 34 separate original softmax
    calls with float64 chunk-sum/add ordering. No [34,64,B,C] vectorization.
    Native full sessions at T1 and selected T are always retained.
    """
    grid=tuple(float(t)for t in grid)
    _need(diagnostic is True or (grid==original.T_GRID and mc_samples==1000 and logical_batch==256
                                and draw_chunk_size==64),'Formal fixed34/L1000/batch256/chunk64 required')
    _need(isinstance(diagnostic,bool)and isinstance(generator,torch.Generator),'Explicit private generator required')
    _need(str(generator.device)=='cpu','Original formal private MC generator is CPU; no GPU RNG substitution')
    _need(grid and len(set(grid))==len(grid)and 1. in grid
          and all(math.isfinite(t)and t>0 for t in grid),'Unique positive grid including T1 required')
    _need(all(isinstance(n,int)and not isinstance(n,bool)and n>0 for n in [mc_samples,logical_batch,draw_chunk_size]),
          'Positive MC/batch/chunk integers required')
    method=adapter.method_id
    if method not in ['BA','LA']:
        _need(saved_T1_support_session is None,'No saved BA session for another method')
        return original.evaluate_grid(adapter,features,labels,ids,generator=generator,grid=grid,
                mc_samples=mc_samples,logical_batch=logical_batch,draw_chunk_size=draw_chunk_size,diagnostic=diagnostic)
    x,y=torch.as_tensor(features),torch.as_tensor(labels)
    _need(x.ndim==2 and len(x)>0 and y.dtype==torch.int64 and y.shape==(len(x),)
          and len(ids)==len(x)and len(set(ids))==len(ids),'One feature/label/ID per original support image')
    _need(torch.isfinite(x).all()and(x.norm(dim=-1)>0).all(),'Finite nonzero support features required')
    before=_state_identity(adapter);initial=generator.get_state().clone();training=adapter.training
    rows=[];reference=None;T1=None;candidate_probabilities={}
    try:
        adapter.eval()
        if method=='BA':
            if saved_T1_support_session is None:
                T1=_native(adapter,x,y,ids,generator,initial,1.,mc_samples,logical_batch,draw_chunk_size)
            else:
                _validate_saved_ba(saved_T1_support_session,adapter,x,y,ids,initial,mc_samples,
                                   logical_batch,saved_T1_feature_provenance)
                T1=saved_T1_support_session
            reference=original._draw_signature(T1)
            mean=T1['partitions']['train_support_selection']['predictive_statistics']['mean_raw_logits']
            ref=adapter.text_features_unnorm_mean
            # The original BA snapshot casts its float64 mean back to native
            # logit dtype BEFORE division and native softmax; batch shape stays256.
            for temperature in grid:
                batches=[]
                for start in range(0,len(x),logical_batch):
                    logits=mean[start:start+logical_batch].to(device=ref.device,dtype=ref.dtype)
                    batches.append((logits/temperature).softmax(-1).cpu())
                probabilities=torch.cat(batches);candidate_probabilities[temperature]=probabilities
                rows.append(_row(probabilities,y,ids,temperature,reference))
        else:
            _need(saved_T1_support_session is None,'LA mean logits cannot recover temperature-dependent posterior probabilities')
            center=adapter.prototypes.detach()
            _need(adapter.ggn_cov is not None and adapter.prototypes_map is not None
                  and torch.equal(center,adapter.prototypes_map),'Original complete LA posterior/center required')
            covariance=adapter.ggn_cov.to(center)
            _need(covariance.shape==center.shape and torch.isfinite(covariance).all()
                  and(covariance>=0).all(),'Finite nonnegative original [C,d] covariance')
            generator.set_state(initial)
            epsilon,noise_receipt=make_noise(adapter,mc_samples,generator=generator)
            delta=(center[None]+epsilon.to(center)*covariance.sqrt()[None])-center[None]
            del epsilon
            reference=dict(initial_state_sha256=tensor_sha256(initial),
                final_state_sha256=tensor_sha256(generator.get_state()),actual_delta_sha256=tensor_sha256(delta),
                global_noise_sha256=noise_receipt['maximum_noise_sha256'],BA_batches=[])
            output=[[]for _ in grid]
            for batch_start in range(0,len(x),logical_batch):
                batch=torch.as_tensor(x[batch_start:batch_start+logical_batch],device=center.device,dtype=center.dtype)
                base,blocks=normalized_logits_and_jacobian_blocks(batch,center,adapter.logit_scale)
                sums=[None for _ in grid]
                for start in range(0,mc_samples,draw_chunk_size):
                    end=min(start+draw_chunk_size,mc_samples)
                    logits=_draw_logits(center,batch,delta[start:end],adapter.logit_scale,'linearized',base,blocks)
                    for index,temperature in enumerate(grid):
                        # Same per-T tensor shape, native division/softmax,
                        # float64 conversion, reduction and successive add_ as
                        # OnlinePredictiveStatistics.update at this original chunk.
                        chunk=(logits/temperature).softmax(-1).double().sum(0)
                        if sums[index]is None:sums[index]=chunk
                        else:sums[index].add_(chunk)
                    del logits
                for index in range(len(grid)):output[index].append((sums[index]/mc_samples).cpu())
                del sums,base,blocks
            del delta
            for temperature,batches in zip(grid,output):
                probabilities=torch.cat(batches);candidate_probabilities[temperature]=probabilities
                rows.append(_row(probabilities,y,ids,temperature,reference))
            del output
        chosen=original.choose_temperature(rows)
        # Saving remains complete and native. Replays use the SAME initial
        # private state; no retraining, posterior rebuild or temperature reselection.
        if T1 is None:T1=_native(adapter,x,y,ids,generator,initial,1.,mc_samples,logical_batch,draw_chunk_size)
        selected=_native(adapter,x,y,ids,generator,initial,chosen['temperature'],mc_samples,logical_batch,draw_chunk_size)
        for name,session,temperature in [('T1',T1,1.),('selected',selected,chosen['temperature'])]:
            _need(original._draw_signature(session)==reference,'Native retained '+name+' actual draw/RNG signature changed')
            actual=session['partitions']['train_support_selection']['probabilities']
            _need(torch.equal(actual.cpu(),candidate_probabilities[temperature]),
                  'Candidate/native retained '+name+' probability not bitwise identical; do not silently accept a changed selection')
        _need(_state_identity(adapter)==before,'Adapter state changed during candidate support search')
        return dict(schema=original.SELECTION_SCHEMA,status='selection_complete',objective=original.OBJECTIVE,
            selected_temperature=chosen['temperature'],selected_ece10_percent=chosen['ece10_percent'],
            selected_nll_diagnostic=chosen['nll'],grid_metrics=rows,grid=list(grid),grid_sha256=canonical_hash(list(grid)),
            boundary_hit=chosen['temperature']in(min(grid),max(grid)),tie_absolute_ece_percent=original.TIE_ABSOLUTE,
            tie_rule='absolute_ECE10_1e-12_then_nearest_T1_then_smaller_T',selection_role=original.ROLE,
            selection_count=len(ids),extra_labels_used=0,MC_samples=mc_samples,logical_batch=logical_batch,
            draw_chunk_size=draw_chunk_size,draw_signature=reference,same_actual_draws_across_all_temperatures=True,
            adapter_state_before_sha256=before,adapter_state_after_sha256=_state_identity(adapter),adapter_state_unchanged=True,
            selection_session_at_T1=T1,selected_session=selected,test_or_OOD_used_for_selection=False,
            output_temperature_scaling=False,temperature_reuse_engineering=dict(status='candidate_not_production_admitted',
              method=method,full_T1_and_selected_native_sessions_preserved=True,MC_or_grid_reduction=False,
              raw_logit_reuse_only=True,bitwise_retained_T1_selected_gate=True))
    finally:adapter.train(training)
