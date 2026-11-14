"""Same-actual-delta LA mechanisms and true MC-prefix online statistics.

No new fitting, temperature selection, dataset access, or automatic model load.
Analytical class Jacobians are a V3 implementation with distinct runtime from V2.
All stochastic predictions are probability averages unless explicitly named
logit_mean_probabilities. Energy definitions are retained separately.
"""
import math
import time
import torch

from .curvature import normalized_logits_and_jacobian_blocks, tensor_sha256


def _temperature(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Temperature must be positive finite")
    return value


def _synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _draw_tensor_token(value):
    """A private owner-scope token, never a global pointer-keyed hash cache."""
    return (id(value), value._version, tuple(value.shape), tuple(value.stride()),
            value.storage_offset(), value.dtype, value.device)


class _ImmutableDrawIdentity:
    """Retain one privately owned draw tensor and its just-computed digest.

    Only predict_session creates this proof immediately after its own exact
    tensor_sha256 call. The owned tensor is not exported or exposed to an
    external writer. Version/identity/shape checks guard every reuse. Direct
    .data writes are forbidden inside this private scope, not treated as a
    generally detectable tensor-mutation mechanism.
    """
    def __init__(self, value, digest, *, check_finite):
        if value._base is not None or not value.is_contiguous():
            raise ValueError('Owned contiguous draw tensor required')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Actual draw digest required')
        before = _draw_tensor_token(value)
        if check_finite and not torch.isfinite(value).all():
            raise ValueError('Nonfinite private draw tensor')
        if _draw_tensor_token(value) != before:
            raise RuntimeError('Draw tensor changed while binding owner scope')
        self._tensor, self._token, self.sha256 = value, before, digest
        self.finite_checked = bool(check_finite)

    def checked(self, value, *, finite=False):
        if value is not self._tensor or _draw_tensor_token(value) != self._token:
            raise RuntimeError('Immutable session draw identity changed')
        if finite and not self.finite_checked:
            raise RuntimeError('Draw finite validation was not performed')
        return self.sha256


def _inputs(adapter, features, delta, *, _draw_identity=None):
    center = (adapter.prototypes if hasattr(adapter, "prototypes") else
              adapter.text_features_unnorm_mean).detach()
    x = torch.as_tensor(features, device=center.device, dtype=center.dtype)
    delta = torch.as_tensor(delta, device=center.device, dtype=center.dtype)
    if x.ndim != 2 or x.shape[1] != center.shape[1] or not len(x):
        raise ValueError("features must be nonempty [B,d]")
    if delta.ndim != 3 or tuple(delta.shape[1:]) != tuple(center.shape) or not len(delta):
        raise ValueError("Actual delta must be finite [L,C,d]")
    if _draw_identity is None:
        if not torch.isfinite(delta).all():
            raise ValueError("Actual delta must be finite [L,C,d]")
    else:
        _draw_identity.checked(delta, finite=True)
    if not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
        raise ValueError("features must be finite and nonzero")
    return center, x, delta


@torch.no_grad()
def make_noise(adapter, mc_samples, *, generator, dtype=None, device=None):
    """Generate MAXIMUM-L once; use tensor slices for actual noise prefixes."""
    if isinstance(mc_samples, bool) or not isinstance(mc_samples, int) or mc_samples < 1:
        raise ValueError("mc_samples must be positive integer")
    if generator is None:
        raise ValueError("Use an explicit private generator; global RNG is not consumed")
    center = (adapter.prototypes if hasattr(adapter, "prototypes") else
              adapter.text_features_unnorm_mean).detach()
    draw_device = torch.device(device or generator.device)
    if draw_device != torch.device(generator.device):
        raise ValueError("Noise draw device must equal the private generator device")
    initial = generator.get_state().clone()
    noise = torch.randn((mc_samples, *center.shape), generator=generator, device=draw_device,
                        dtype=dtype or center.dtype)
    return noise, {"MC_initial_state": initial.cpu(), "MC_final_state": generator.get_state().clone().cpu(),
                   "MC_initial_state_sha256": tensor_sha256(initial),
                   "MC_final_state_sha256": tensor_sha256(generator.get_state()),
                   "maximum_noise_sha256": tensor_sha256(noise), "maximum_MC": mc_samples,
                   "prefix_rule": "slice_actual_maximum_noise_tensor_never_redraw_by_shape",
                   "MC_draw_scope": "caller_keeps_same_global_noise_and_delta_over_all_test_batches"}


class OnlinePredictiveStatistics:
    """Accumulate E[p], E[p²], E[H], mean logits and sample energy, not draws."""
    def __init__(self, *, temperature=1., energy_temperature=1.):
        self.temperature = _temperature(temperature)
        self.energy_temperature = _temperature(energy_temperature)
        self.count = 0
        self.logit_dtype = None
        self.probability_sum = self.square_sum = self.entropy_sum = None
        self.logit_sum = self.energy_sum = None

    @torch.no_grad()
    def update(self, raw_logits):
        if raw_logits.ndim != 3 or not len(raw_logits) or not torch.isfinite(raw_logits).all():
            raise ValueError("raw_logits must be finite [draws,B,C]")
        if self.logit_dtype is not None and self.logit_dtype != raw_logits.dtype:
            raise ValueError("Model logit dtype changed inside one draw accumulator")
        self.logit_dtype = raw_logits.dtype
        scaled = raw_logits / self.temperature
        probabilities = scaled.softmax(-1).double()
        entropy = -(probabilities * probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()).sum(-1)
        energy = -self.energy_temperature * torch.logsumexp(scaled.double()/self.energy_temperature, -1)
        values = [probabilities.sum(0), probabilities.square().sum(0), entropy.sum(0),
                  raw_logits.double().sum(0), energy.sum(0)]
        if not self.count:
            self.probability_sum, self.square_sum, self.entropy_sum, self.logit_sum, self.energy_sum = values
        else:
            if tuple(self.probability_sum.shape) != tuple(values[0].shape):
                raise ValueError("B/C changed inside an online draw accumulator")
            for name, value in zip(("probability_sum", "square_sum", "entropy_sum", "logit_sum", "energy_sum"), values):
                getattr(self, name).add_(value)
        self.count += len(raw_logits)

    @torch.no_grad()
    def snapshot(self):
        if not self.count:
            raise RuntimeError("No MC logits accumulated")
        p = self.probability_sum/self.count
        p2, eh = self.square_sum/self.count, self.entropy_sum/self.count
        h = -(p*p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)
        mean_logits = self.logit_sum/self.count
        variance_raw, mi_raw = p2-p.square(), h-eh
        return {"probabilities": p.clone(), "expected_entropy": eh.clone(), "predictive_entropy": h,
                "mutual_information": mi_raw.clamp_min(0), "mutual_information_raw": mi_raw,
                "probability_second_moment": p2.clone(), "probability_variance": variance_raw.clamp_min(0),
                "probability_variance_raw": variance_raw,
                "mean_raw_logits": mean_logits.clone(),
                "logit_mean_probabilities": (mean_logits.to(self.logit_dtype)/self.temperature).softmax(-1),
                "mean_sample_energy": (self.energy_sum/self.count).clone(),
                "energy_of_mean_logits": -self.energy_temperature*torch.logsumexp(
                    mean_logits/(self.temperature*self.energy_temperature), -1),
                "MC_samples": self.count, "temperature": self.temperature,
                "energy_temperature": self.energy_temperature,
                "energy_definition": "mean_draw[-energy_temperature*logsumexp((raw_logits/temperature)/energy_temperature)]",
                "negative_MI_roundoff_count": int((mi_raw < 0).sum()),
                "negative_variance_roundoff_count": int((variance_raw < 0).sum()),
                "per_MC_logits_stored": False, "accumulator_dtype": "torch.float64",
                "logit_mean_softmax_dtype": str(self.logit_dtype)}


def _draw_logits(center, features, delta, scale, mode, base, blocks):
    if mode == "linearized":
        return base[None] + torch.einsum("bcd,kcd->kbc", blocks, delta)
    if mode != "nonlinear":
        raise ValueError("mode must be nonlinear or linearized")
    weights = center[None] + delta
    norms = weights.norm(dim=-1, keepdim=True)
    if (norms == 0).any() or not torch.isfinite(norms).all():
        raise RuntimeError("A nonlinear posterior draw has a zero/nonfinite prototype")
    unit = weights / norms
    xhat = features/features.norm(dim=-1, keepdim=True)
    return torch.einsum("bd,kcd->kbc", xhat, unit) * scale


@torch.no_grad()
def predict_prefixes(adapter, features, delta, prefixes, *, mode="linearized", temperature=1.,
                     energy_temperature=1., draw_chunk_size=64, _draw_identity=None):
    """Statistics for TRUE prefixes of the exact supplied actual delta tensor."""
    if isinstance(draw_chunk_size, bool) or not isinstance(draw_chunk_size, int) or draw_chunk_size < 1:
        raise ValueError("draw_chunk_size must be positive integer")
    center, x, delta = _inputs(adapter, features, delta, _draw_identity=_draw_identity)
    requested = list(prefixes)
    if (not requested or any(isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(delta) for k in requested)
            or len(set(requested)) != len(requested)):
        raise ValueError("prefixes must be unique positive integer counts <= actual draw count")
    requested.sort()
    _synchronize(center.device)
    started = time.perf_counter()
    base, blocks = normalized_logits_and_jacobian_blocks(x, center, adapter.logit_scale)
    online = OnlinePredictiveStatistics(temperature=temperature, energy_temperature=energy_temperature)
    snapshots, start = {}, 0
    for limit in requested:
        while start < limit:
            end = min(start+draw_chunk_size, limit)
            logits = _draw_logits(center, x, delta[start:end], adapter.logit_scale, mode, base, blocks)
            online.update(logits)
            start = end
        snapshots[limit] = online.snapshot()
    _synchronize(center.device)
    delta_sha = tensor_sha256(delta) if _draw_identity is None else _draw_identity.checked(delta, finite=True)
    metadata = {"mode": mode, "maximum_actual_delta_sha256": delta_sha,
                "center_sha256": tensor_sha256(center), "prefixes": requested,
                "prefix_rule": "same_actual_delta_tensor_slice",
                "draw_chunk_size": draw_chunk_size, "quality_curve_cost_not_independent_L_timing": True,
                "wall_s_synchronized": time.perf_counter()-started,
                "jacobian_implementation": "V3_analytic_class_blocks_distinct_from_frozen_V2_cost",
                "temperature_position": "each_draw_logits_before_softmax_then_probability_average"}
    return {"prefixes": snapshots, "metadata": metadata}


@torch.no_grad()
def four_predictors(adapter, features, delta, *, temperature=1., energy_temperature=1., draw_chunk_size=64):
    """A/B share center; C/D share EXACT actual delta, not just RNG seeds."""
    center, x, delta = _inputs(adapter, features, delta)
    base, _ = normalized_logits_and_jacobian_blocks(x, center, adapter.logit_scale)
    online = OnlinePredictiveStatistics(temperature=temperature, energy_temperature=energy_temperature)
    online.update(base[None])
    deterministic = online.snapshot()
    c = predict_prefixes(adapter, x, delta, [len(delta)], mode="nonlinear", temperature=temperature,
                         energy_temperature=energy_temperature, draw_chunk_size=draw_chunk_size)
    d = predict_prefixes(adapter, x, delta, [len(delta)], mode="linearized", temperature=temperature,
                         energy_temperature=energy_temperature, draw_chunk_size=draw_chunk_size)
    return {"A_nonlinear_center": deterministic, "B_linearized_center": dict(deterministic),
            "C_nonlinear_posterior": c["prefixes"][len(delta)],
            "D_linearized_posterior": d["prefixes"][len(delta)],
            "metadata": {"actual_delta_sha256_shared_C_D": tensor_sha256(delta),
                         "center_sha256": tensor_sha256(center), "MC_samples": len(delta),
                         "A_B_same_center_not_separately_fitted": True,
                         "C_uses_same_Gaussian_as_D_not_exact_nonlinear_Hessian": True,
                         "C_timing": c["metadata"], "D_timing": d["metadata"]}}


@torch.no_grad()
def predict_from_posterior(adapter, features, posterior, epsilon, prefixes, *, mode="linearized",
                           temperature=1., energy_temperature=1., draw_chunk_size=64):
    """Identity-checked convenience API; no posterior rebuilt or refitted."""
    if tensor_sha256(adapter.prototypes) != tensor_sha256(posterior.center):
        raise ValueError("Posterior center differs from the active fitted prototypes")
    _synchronize(posterior.factor.device)
    started = time.perf_counter()
    delta = posterior.sample_delta(epsilon).to(adapter.prototypes)
    delta = (adapter.prototypes.detach()[None]+delta)-adapter.prototypes.detach()[None]
    _synchronize(posterior.factor.device)
    sampling_wall = time.perf_counter()-started
    result = predict_prefixes(adapter, features, delta, prefixes, mode=mode, temperature=temperature,
                              energy_temperature=energy_temperature, draw_chunk_size=draw_chunk_size)
    result["metadata"].update(sampling_wall_s_synchronized=sampling_wall,
        factor_convention=posterior.metadata["factor_convention"],
        posterior_metadata=dict(posterior.metadata), input_noise_sha256=tensor_sha256(epsilon),
        actual_delta_convention="center_plus_factor_draw_then_subtract_same_center_in_prediction_dtype")
    return result


@torch.no_grad()
def predict_ba_prefixes(adapter, features, noise, prefixes, *, temperature=1., energy_temperature=1.,
                        draw_chunk_size=64, _noise_identity=None):
    """BA released/probability-mean outputs from the SAME actual noise prefixes.

    EH/MI/E[p²] belong to probability-mean prediction, never to logit-mean
    entropy by substitution. Caller retains BA's per-test-batch draw scope.
    """
    center = adapter.text_features_unnorm_mean.detach()
    x = torch.as_tensor(features, device=center.device, dtype=center.dtype)
    original_noise = noise
    if _noise_identity is not None:
        _noise_identity.checked(original_noise)
        if noise.dtype != center.dtype or not noise.is_contiguous():
            raise ValueError('Identity reuse permits only unchanged-dtype contiguous device copy')
    noise = torch.as_tensor(noise, device=center.device, dtype=center.dtype)
    copied_noise_token = _draw_tensor_token(noise) if _noise_identity is not None else None
    if x.ndim != 2 or not len(x) or x.shape[1] != center.shape[1]:
        raise ValueError("BA features must be nonempty [B,d]")
    if noise.ndim != 3 or tuple(noise.shape[1:]) != tuple(center.shape) or not len(noise) or not torch.isfinite(noise).all():
        raise ValueError("BA actual noise must be finite [maximum_L,C,d]")
    requested = list(prefixes)
    if (not requested or any(isinstance(k,bool) or not isinstance(k,int) or not 1<=k<=len(noise) for k in requested)
            or len(set(requested)) != len(requested)):
        raise ValueError("BA prefixes must be unique positive counts <= maximum_L")
    if isinstance(draw_chunk_size,bool) or not isinstance(draw_chunk_size,int) or draw_chunk_size<1:
        raise ValueError("draw_chunk_size must be positive integer")
    requested.sort()
    online = OnlinePredictiveStatistics(temperature=temperature, energy_temperature=energy_temperature)
    snapshots,start = {},0
    _synchronize(center.device)
    started = time.perf_counter()
    for limit in requested:
        while start<limit:
            end=min(start+draw_chunk_size,limit)
            logits=adapter._sample_logits(x,end-start,noise=noise[start:end])
            online.update(logits)
            start=end
        stats=online.snapshot()
        snapshots[limit]={"probabilities":stats["logit_mean_probabilities"],
                          "probability_mean_probabilities":stats["probabilities"],
                          "statistics_of_probability_mean":stats,
                          "MC_samples":limit}
    _synchronize(center.device)
    if _noise_identity is None:
        noise_sha = tensor_sha256(noise)
    else:
        noise_sha = _noise_identity.checked(original_noise)
        if _draw_tensor_token(noise) != copied_noise_token:
            raise RuntimeError('Copied BA draw tensor changed during prediction')
    return {"prefixes":snapshots,"metadata":{
        "method":"BA","classification_default":"released_softmax_mean_logits",
        "probability_mean_and_released_share_actual_noise":True,
        "EH_MI_p2_interpretation":"posterior_probability_mean_not_released_logit_mean_entropy",
        "logit_mean_reduction":"float64_online_sum_cast_back_to_model_logit_dtype_before_softmax;not_bitwise_fp32_reduce_claim",
        "actual_noise_sha256":noise_sha,"prefixes":requested,
        "mean_sha256":tensor_sha256(center),
        "logstd_sha256":tensor_sha256(adapter.text_features_unnorm_logstd),
        "draw_scope":"caller_supplied_actual_noise_for_one_released_BA_test_batch",
        "wall_s_synchronized":time.perf_counter()-started,
        "quality_curve_cost_not_independent_L_timing":True}}


def _quantiles(value):
    x = value.detach().double().flatten().cpu()
    levels = [0., .5, .9, .95, .99, 1.]
    values = torch.quantile(x, torch.tensor(levels, dtype=x.dtype)).tolist()
    return {"mean": float(x.mean()), "quantiles": {str(q): v for q, v in zip(levels, values)}, "count": x.numel()}


@torch.no_grad()
def linearization_diagnostics(adapter, features, delta, *, temperature=1., draw_chunk_size=64,
                              return_per_observation=False):
    """W02 same-draw errors; retain scalar draw/image errors, not full logits."""
    temperature = _temperature(temperature)
    if isinstance(draw_chunk_size, bool) or not isinstance(draw_chunk_size, int) or draw_chunk_size < 1:
        raise ValueError("draw_chunk_size must be positive integer")
    center, x, delta = _inputs(adapter, features, delta)
    base, blocks = normalized_logits_and_jacobian_blocks(x, center, adapter.logit_scale)
    collected = {k: [] for k in ("raw_logit_rmse", "centered_logit_rmse", "centered_relative_logit_error", "probability_L1", "probability_TV", "KL_nonlinear_to_linearized", "JS_nonlinear_linearized", "top1_disagreement")}
    for start in range(0, len(delta), draw_chunk_size):
        draw = delta[start:start+draw_chunk_size]
        nonlinear = _draw_logits(center, x, draw, adapter.logit_scale, "nonlinear", base, blocks).double()
        linear = _draw_logits(center, x, draw, adapter.logit_scale, "linearized", base, blocks).double()
        error = linear-nonlinear
        centered_error = error-error.mean(-1, keepdim=True)
        centered_actual = nonlinear-nonlinear.mean(-1, keepdim=True)
        pn, pl = (nonlinear/temperature).softmax(-1), (linear/temperature).softmax(-1)
        tiny = torch.finfo(pn.dtype).tiny
        collected["raw_logit_rmse"].append(error.square().mean(-1).sqrt())
        collected["centered_logit_rmse"].append(centered_error.square().mean(-1).sqrt())
        collected["centered_relative_logit_error"].append(centered_error.norm(dim=-1)/(centered_actual.norm(dim=-1)+1e-8))
        probability_L1=(pn-pl).abs().sum(-1)
        collected["probability_L1"].append(probability_L1)
        collected["probability_TV"].append(probability_L1*.5)
        collected["KL_nonlinear_to_linearized"].append((pn*(pn.clamp_min(tiny).log()-pl.clamp_min(tiny).log())).sum(-1))
        midpoint=(pn+pl)*.5
        collected["JS_nonlinear_linearized"].append(.5*((pn*(pn.clamp_min(tiny).log()-midpoint.clamp_min(tiny).log())).sum(-1)+
                                                      (pl*(pl.clamp_min(tiny).log()-midpoint.clamp_min(tiny).log())).sum(-1)))
        collected["top1_disagreement"].append((pn.argmax(-1) != pl.argmax(-1)).double())
    values = {key: torch.cat(rows, 0) for key, rows in collected.items()}
    norms = center.norm(dim=-1)
    sampled = center[None]+delta
    sampled_norm = sampled.norm(dim=-1)
    if (sampled_norm == 0).any():
        raise RuntimeError("Zero prototype in locality diagnostic")
    cosine = (sampled*center[None]).sum(-1)/(sampled_norm*norms[None])
    angles = cosine.clamp(-1, 1).acos()*180/math.pi
    result = {"summary": {key: _quantiles(value) for key, value in values.items()},
              "relative_class_prototype_perturbation": _quantiles(delta.norm(dim=-1)/norms),
              "class_prototype_angle_degrees": _quantiles(angles),
              "center_sha256": tensor_sha256(center), "actual_delta_sha256": tensor_sha256(delta),
              "observations": len(x), "draws": len(delta), "temperature": temperature,
              "relative_logit_denominator_floor": 1e-8, "centered_logits_remove_softmax_common_translation": True,
              "probability_distance_definitions":{"L1":"sum_class_abs_difference","TV":"L1/2",
                  "JS":"0.5_KL(p_nonlinear||midpoint)+0.5_KL(p_linearized||midpoint)_natural_log"},
              "per_image_draw_mean": {key: value.mean(0).cpu() for key, value in values.items()},
              "no_test_dependent_radius_or_sample_selection": True}
    if return_per_observation:
        result["per_draw_per_image"] = {key: value.cpu() for key, value in values.items()}
    return result


@torch.no_grad()
def radius_diagnostics(adapter, features, delta, *, radii=(0., .25, .5, 1., 2.),
                       mc_limit=100, temperature=1., draw_chunk_size=64):
    radii = [float(r) for r in radii]
    if not radii or any(not math.isfinite(r) or r < 0 for r in radii) or len(set(radii)) != len(radii):
        raise ValueError("radii must be unique nonnegative finite scales")
    if isinstance(mc_limit, bool) or not isinstance(mc_limit, int) or mc_limit < 1:
        raise ValueError("mc_limit must be positive integer")
    draw = delta[:mc_limit]
    return {"radius_results": {str(r): linearization_diagnostics(adapter, features, draw*r,
                         temperature=temperature, draw_chunk_size=draw_chunk_size) for r in radii},
            "base_delta_sha256": tensor_sha256(draw), "draws": len(draw),
            "interpretation": "scaled_actual_draw_locality_probe_not_new_fitted_posterior",
            "radii_prespecified": radii}
