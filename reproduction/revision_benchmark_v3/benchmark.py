"""Single-output synchronized feature/image-tensor benchmarks, never auto-run."""
import math
import statistics
import time

import torch

from .curvature import normalized_logits_and_jacobian_blocks
from .permissions import require_execution
from .profiling import PhaseRecorder
from .predictors import make_noise


@torch.no_grad()
def probability_only(adapter, features, *, mc_samples, generator, noise=None, temperature=1.,draw_chunk_size=64):
    """V3 class-block analytic LA; no second aggregation/entropy/center output."""
    if not math.isfinite(temperature) or temperature<=0: raise ValueError('Invalid temperature')
    if adapter.method_id=='BA':
        logits=adapter._sample_logits(features,mc_samples,generator=generator,noise=noise)
        return (logits.mean(0)/temperature).softmax(-1)
    if adapter.method_id=='LA':
        if adapter.ggn_cov is None or adapter.prototypes_map is None: raise RuntimeError('Missing LA posterior')
        if not torch.equal(adapter.prototypes,adapter.prototypes_map): raise ValueError('Posterior center changed')
        if noise is None: noise,_=make_noise(adapter,mc_samples,generator=generator)
        if tuple(noise.shape)!=(mc_samples,*adapter.prototypes.shape): raise ValueError('Wrong noise shape')
        center=adapter.prototypes.detach()
        # Preserve finite-precision center+perturbation subtraction semantics.
        samples=center[None]+noise.to(center)*adapter.ggn_cov.sqrt()[None]
        delta=samples-center[None]
        base,blocks=normalized_logits_and_jacobian_blocks(features.to(center),center,adapter.logit_scale)
        total=torch.zeros_like(base,dtype=torch.float64)
        for start in range(0,mc_samples,draw_chunk_size):
            logits=base[None]+torch.einsum('bcd,kcd->kbc',blocks,delta[start:start+draw_chunk_size])
            total+=(logits/temperature).softmax(-1).double().sum(0)
        return total/mc_samples
    return (adapter(features)/temperature).softmax(-1)


def _sync(device):
    if torch.device(device).type=='cuda': torch.cuda.synchronize(device)


def benchmark(adapter, inputs, *, generator, mc_samples=1000,warmup=20,repeats=100,
              encoder=None, diagnostic=False,metadata=None):
    device=next(adapter.parameters(),next(adapter.buffers(),torch.empty(0))).device
    require_execution('predict',diagnostic=diagnostic,metadata=metadata,device=device)
    if min(warmup,repeats,mc_samples)<1 or inputs.shape[0]<1: raise ValueError('Positive budgets and input rows required')
    if (warmup,repeats)!=(20,100) and not diagnostic: raise ValueError('Changed benchmark repeats require a new explicit protocol')
    if encoder is not None: encoder.eval()
    adapter.eval(); inputs=inputs.to(device)
    recorder=PhaseRecorder(device); times=[]
    def call():
        with torch.no_grad():
            features=encoder(inputs) if encoder is not None else inputs
            return probability_only(adapter,features,mc_samples=mc_samples,generator=generator)
    for _ in range(warmup): call()
    _sync(device)
    rng_start=generator.get_state().clone()
    with recorder.phase('controlled_single_output_calls'):
        for _ in range(repeats):
            _sync(device); start=time.perf_counter(); p=call(); _sync(device)
            times.append(time.perf_counter()-start)
    if not torch.isfinite(p).all(): raise RuntimeError('Nonfinite benchmark output')
    ordered=sorted(times)
    return dict(schema='LA_V3_CONTROLLED_BENCHMARK',diagnostic_only=diagnostic,
                scientific_efficiency_result=not diagnostic,
                mode='preprocessed_image_tensor_to_probability' if encoder is not None else 'feature_to_probability',
                includes_file_decode_preprocess_H2D=False,includes_required_fresh_sampling=True,
                includes_multiple_aggregations_or_center_control=False,
                LA_implementation='V3_analytic_class_blocks_not_V2_dense_Jacobian',
                method=adapter.method_id,batch_size=len(inputs),MC=mc_samples,warmup=warmup,repeats=repeats,
                raw_repeat_seconds=times,median_ms=statistics.median(times)*1000,
                p95_ms=ordered[max(0,math.ceil(.95*len(ordered))-1)]*1000,
                images_per_s=len(inputs)*len(times)/sum(times),phases=recorder.records,
                rng_initial_state=rng_start,rng_final_state=generator.get_state().clone(),
                hardware=dict(device=str(device),GPU_UUID_available_only_on_real_preflight=True,
                              torch=str(torch.__version__),CUDA=torch.version.cuda,CPU_threads=torch.get_num_threads()))


def test_session(adapter,features,*,generator,logical_batch=256,mc_samples=1000):
    """One complete session. LA samples once globally, BA once per logical batch."""
    device=features.device; _sync(device); start=time.perf_counter()
    noise=None
    if adapter.method_id=='LA': noise,_=make_noise(adapter,mc_samples,generator=generator)
    result=[]
    for k in range(0,len(features),logical_batch):
        result.append(probability_only(adapter,features[k:k+logical_batch],mc_samples=mc_samples,
                                       generator=generator,noise=noise).cpu())
    _sync(device)
    return torch.cat(result),dict(wall_s=time.perf_counter()-start,all_session_preparation_included=True,
                                 logical_batch=logical_batch,MC=mc_samples)
