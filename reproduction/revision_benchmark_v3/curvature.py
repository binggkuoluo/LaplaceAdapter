"""Direct normalized-prototype softmax GGN and precision-factor posteriors.

V3 analytical Jacobians have a different implementation cost from frozen V2.
Each structure directly accumulates its required entries of the SAME mathematical
GGN; the diagonal builder never materializes the full matrix. No training,
dataset access, hyperparameter selection, or external model loading occurs here.
"""
from dataclasses import dataclass
import hashlib
import math
import time
import torch

from .profiling import PhaseRecorder


def tensor_sha256(value):
    x = value.detach().cpu().contiguous()
    h = hashlib.sha256((str(x.dtype) + repr(tuple(x.shape))).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def _positive(value, name, *, zero=False):
    value = float(value)
    if not math.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValueError(name + " must be finite and " + ("nonnegative" if zero else "positive"))
    return value


def normalized_logits_and_jacobian_blocks(features, center, logit_scale):
    """Return logits[B,C], dz_c/dw_c[B,C,d], without dense C-by-Cd J."""
    if center.ndim != 2 or features.ndim != 2 or features.shape[1] != center.shape[1]:
        raise ValueError("Expected features[B,d] and center[C,d]")
    x = features.to(center)
    if not torch.isfinite(x).all() or not torch.isfinite(center).all():
        raise ValueError("Nonfinite normalized-prototype input")
    xn, wn = x.norm(dim=-1, keepdim=True), center.norm(dim=-1, keepdim=True)
    if (xn == 0).any() or (wn == 0).any():
        raise ValueError("Cannot normalize a zero feature/prototype")
    s = torch.as_tensor(logit_scale, device=center.device, dtype=center.dtype)
    if s.numel() != 1 or not torch.isfinite(s).all() or s.item() <= 0:
        raise ValueError("logit_scale is an exponentiated positive scalar")
    xhat, unit = x / xn, center / wn
    dots = xhat @ unit.t()
    logits = dots * s
    blocks = (xhat[:, None, :] - dots[:, :, None] * unit[None, :, :]) * (s / wn)[None, :, :]
    return logits, blocks


def _diag_of(values, structure, classes, dimension):
    if structure == "diag":
        return values.reshape(classes, dimension)
    if structure == "classblock":
        return values.diagonal(dim1=-2, dim2=-1)
    return values.diag().reshape(classes, dimension)


def symmetrize_with_audit(values, structure):
    """Audit raw matrix asymmetry BEFORE (G+G.T)/2; never repair a large bug.

    Matrix/block Frobenius relative tolerance is fixed at 1e-10. Only a
    near-zero block (norm <=1e-10) uses absolute max-entry tolerance 1e-10.
    Class blocks are checked individually so a large block cannot mask a
    defective small block. This audit and averaging have a measured cost.
    """
    if structure=="diag":
        return values, {"symmetrization":"not_applicable_parameter_diagonal",
                        "raw_symmetry_max_abs_residual":0.,"raw_symmetry_relative_Frobenius_residual":0.}
    if structure not in ("classblock","full") or values.shape[-1]!=values.shape[-2]:
        raise ValueError("Symmetry audit requires square full/classblock matrices")
    if not torch.isfinite(values).all():
        raise RuntimeError("Nonfinite raw curvature/precision input before symmetry audit")
    difference=values-values.transpose(-1,-2)
    norm=torch.linalg.vector_norm(values.double(),dim=(-2,-1))
    difference_norm=torch.linalg.vector_norm(difference.double(),dim=(-2,-1))
    block_absolute=difference.abs().amax(dim=(-2,-1))
    relative=torch.where(norm>0,difference_norm/norm.clamp_min(torch.finfo(torch.float64).tiny),torch.zeros_like(norm))
    near_zero=norm<=1e-10
    violation=torch.where(near_zero,block_absolute>1e-10,relative>1e-10)
    audit={"symmetrization":"raw_audit_then_(G_plus_G_transpose)/2",
           "raw_symmetry_max_abs_residual":float(block_absolute.max()),
           "raw_symmetry_relative_Frobenius_residual":float(torch.linalg.vector_norm(difference.double())/
               torch.linalg.vector_norm(values.double()).clamp_min(torch.finfo(torch.float64).tiny)),
           "raw_symmetry_max_per_block_relative_Frobenius_residual":float(relative.max()),
           "symmetry_relative_rejection_tolerance":1e-10,"symmetry_near_zero_norm_boundary":1e-10,
           "symmetry_near_zero_absolute_rejection_tolerance":1e-10,
           "large_raw_asymmetry_rejected_before_averaging":True}
    if violation.any():
        raise RuntimeError("Raw curvature symmetry violation rejected before averaging: "+repr(audit))
    # Exact symmetry already satisfies the specified averaging; avoid a large
    # unnecessary copy. The pre-averaging residual is still recorded.
    return values if audit["raw_symmetry_max_abs_residual"]==0 else (values+values.transpose(-1,-2))*.5, audit


@dataclass
class CurvatureResult:
    structure: str
    values: torch.Tensor
    center: torch.Tensor
    metadata: dict
    phases: list

    @property
    def diagonal(self):
        return _diag_of(self.values, self.structure, *self.center.shape)

    def to_payload(self):
        return {"schema": "LA_V3_CURVATURE_V1", "structure": self.structure,
                "values": self.values.detach().cpu(), "center": self.center.detach().cpu(),
                "metadata": dict(self.metadata), "phases": list(self.phases)}

    @classmethod
    def from_payload(cls, payload):
        if payload.get("schema") != "LA_V3_CURVATURE_V1":
            raise ValueError("Unknown curvature payload")
        if payload["metadata"].get("center_sha256") != tensor_sha256(payload["center"]):
            raise ValueError("Curvature payload center fingerprint mismatch")
        return cls(payload["structure"], payload["values"], payload["center"],
                   dict(payload["metadata"]), list(payload["phases"]))


@torch.no_grad()
def build_curvature(adapter, features, *, structure="diag", topk=None,
                    clip_quantile=None, row_weights=None, chunk_size=16,
                    accumulation_dtype=None, accumulation_device=None,
                    max_full_parameters=16384, jacobian_dtype=None, resource_guard=None):
    """Sum J.T S J (or its exact principal blocks/diagonal) directly.

    topk uses S_II from ORIGINAL full softmax probabilities, with no top-k
    renormalization. clip_quantile is supported ONLY for parameter-diagonal G.
    row_weights implements explicit sum/per-original-average controls.
    """
    if structure not in ("diag", "classblock", "full"):
        raise ValueError("structure must be diag, classblock, or full")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if topk is not None and (isinstance(topk, bool) or not isinstance(topk, int) or topk < 1):
        raise ValueError("topk must be None or positive integer")
    if clip_quantile is not None:
        if structure != "diag" or isinstance(clip_quantile, bool) or not 0 < float(clip_quantile) <= 1:
            raise ValueError("Only diagonal G supports quantile cap in (0,1]")
    reference = adapter.prototypes.detach()
    if resource_guard is not None:
        resource_guard.checkpoint("GGN_before_input_staging")
    if reference.device.type == "cuda":
        torch.cuda.synchronize(reference.device)
    total_started = time.perf_counter()
    classes, dimension = reference.shape
    size = classes * dimension
    if structure == "full" and size > max_full_parameters:
        raise ValueError("Full GGN exceeds explicitly allowed parameter count")
    dtype = accumulation_dtype or reference.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("GGN accumulation supports explicit float32/float64")
    compute_dtype = jacobian_dtype or reference.dtype
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("Jacobian/base-probability compute dtype must be float32/float64")
    device = torch.device(accumulation_device or reference.device)
    recorder = PhaseRecorder(reference.device)
    with recorder.phase("T_G_input_staging_including_device_transfer"):
        center = reference.clone()
        compute_center = center.to(dtype=compute_dtype)
        x = torch.as_tensor(features, device=center.device, dtype=center.dtype)
        if x.ndim == 3:
            x = x.flatten(0, 1)
        if x.ndim != 2 or x.shape[1] != dimension or len(x) < 1:
            raise ValueError("features must be nonempty [M,d] or [N,A,d]")
        weights = (torch.ones(len(x), dtype=dtype, device=device) if row_weights is None else
                   torch.as_tensor(row_weights, dtype=dtype, device=device))
        if weights.shape != (len(x),) or not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("row_weights must be finite nonnegative [M] with positive sum")
    shape = (classes, dimension) if structure == "diag" else ((classes, dimension, dimension) if structure == "classblock" else (size, size))
    with recorder.phase("T_G_direct_" + structure):
        if resource_guard is not None:
            resource_guard.checkpoint("GGN_before_structure_allocation")
        result = torch.zeros(shape, dtype=dtype, device=device)
        for start in range(0, len(x), chunk_size):
            logits, g = normalized_logits_and_jacobian_blocks(x[start:start + chunk_size], compute_center, adapter.logit_scale)
            p = logits.softmax(-1)
            mask = torch.ones_like(p)
            if topk is not None and topk < classes:
                mask.zero_().scatter_(1, p.topk(topk, dim=1).indices, 1)
            # p is NOT renormalized after applying the selection mask.
            p, mask, g = p.to(device=device, dtype=dtype), mask.to(device=device, dtype=dtype), g.to(device=device, dtype=dtype)
            weight = weights[start:start + len(p)]
            diagonal_weight = p * (1 - p) * mask * weight[:, None]
            if structure == "diag":
                result.add_((diagonal_weight[:, :, None] * g.square()).sum(0))
            elif structure == "classblock":
                for c in range(classes):
                    gc = g[:, c, :]
                    result[c].add_(gc.t() @ (diagonal_weight[:, c, None] * gc))
            else:
                active = p * mask
                for c in range(classes):
                    cs = slice(c * dimension, (c + 1) * dimension)
                    for e in range(c + 1):
                        es = slice(e * dimension, (e + 1) * dimension)
                        wce = diagonal_weight[:, c] if c == e else -active[:, c] * active[:, e] * weight
                        block = g[:, c, :].t() @ (wce[:, None] * g[:, e, :])
                        result[cs, es].add_(block)
                        if c != e:
                            result[es, cs].add_(block.t())
                    if resource_guard is not None:
                        resource_guard.checkpoint("GGN_full_chunk_%d_class_%d"%(start,c))
            if resource_guard is not None:
                resource_guard.checkpoint("GGN_after_chunk_%d"%start)
    with recorder.phase("T_structure_raw_symmetry_audit_and_symmetrization"):
        if resource_guard is not None:
            resource_guard.checkpoint("GGN_before_symmetry_audit")
        result,symmetry_audit=symmetrize_with_audit(result,structure)
        if resource_guard is not None:
            resource_guard.checkpoint("GGN_after_symmetry_audit")
    raw_diag = _diag_of(result, structure, classes, dimension)
    trace_before = float(raw_diag.sum())
    threshold = None
    if clip_quantile is not None:
        with recorder.phase("T_diagonal_global_quantile_cap"):
            threshold_tensor = torch.quantile(result.flatten(), float(clip_quantile))
            threshold = float(threshold_tensor)
            result = result.clamp(max=threshold_tensor)
    if not torch.isfinite(result).all():
        raise RuntimeError("Nonfinite GGN accumulation")
    metadata = {
        "schema": "LA_V3_CURVATURE_METADATA_V1", "structure": structure,
        "target": "sum_weighted_normalized_prototype_softmax_GGN",
        "mathematical_base": "sum_i weight_i J_i^T (diag(p_i)-p_i p_i^T) J_i",
        "topk": topk, "topk_probabilities_renormalized": False,
        "clip_quantile": clip_quantile, "clip_threshold": threshold,
        "observations": len(x), "row_weight_sum": float(weights.sum()),
        "classes": classes, "dimension": dimension, "parameters": size,
        "accumulation_dtype": str(dtype), "accumulation_device": str(device),
        "jacobian_and_base_probability_compute_dtype": str(compute_dtype),
        "saved_fitted_center_dtype_unchanged": str(center.dtype),
        "jacobian_implementation": "analytic_class_blocks_V3_not_frozen_V2_dense_autograd_cost",
        "direct_structure_accumulation": True, "full_G_materialized": structure == "full",
        "center_sha256": tensor_sha256(center), "feature_sha256": tensor_sha256(x),
        "row_weights_sha256": tensor_sha256(weights),
        "trace_before_cap": trace_before, "trace": float(_diag_of(result, structure, classes, dimension).sum()),
        "stored_tensor_bytes": result.numel() * result.element_size(),
        "labels_used_in_curvature": False, "posterior_center_shifted": False,
        "timing_includes_compute_and_device_transfers_inside_accumulation": True,
        "timing_excludes_input_hashing_and_serialization": True,
        "symmetry_audit":symmetry_audit,
    }
    if reference.device.type == "cuda":
        torch.cuda.synchronize(reference.device)
    metadata["wall_s_total_including_staging_and_hashing_excluding_serialization"] = time.perf_counter()-total_started
    if resource_guard is not None:
        resource_guard.checkpoint("GGN_construction_complete")
    return CurvatureResult(structure, result.detach(), center, metadata, recorder.records)


@dataclass
class PrecisionPosterior:
    structure: str
    factor: torch.Tensor
    center: torch.Tensor
    metadata: dict
    phases: list

    def sample_delta(self, epsilon):
        """Same explicit epsilon; full/block delta=L_Q^{-T} epsilon."""
        classes, dimension = self.center.shape
        noise = torch.as_tensor(epsilon, device=self.factor.device, dtype=self.factor.dtype)
        if noise.ndim == 2 and noise.shape[1] == classes * dimension:
            noise = noise.reshape(-1, classes, dimension)
        if noise.ndim != 3 or tuple(noise.shape[1:]) != (classes, dimension) or not len(noise) or not torch.isfinite(noise).all():
            raise ValueError("epsilon must be finite [L,C,d] or [L,Cd]")
        if self.structure == "diag":
            delta = noise / self.factor
        elif self.structure in ("covariance_decorrelated", "covariance_diagonal"):
            delta = noise * self.factor
        elif self.structure == "classblock":
            rhs = noise.permute(1, 2, 0)
            delta = torch.linalg.solve_triangular(self.factor.transpose(-1, -2), rhs, upper=True).permute(2, 0, 1)
        else:
            rhs = noise.reshape(len(noise), -1).t()
            delta = torch.linalg.solve_triangular(self.factor.t(), rhs, upper=True).t().reshape_as(noise)
        return delta

    def covariance_action(self, rhs):
        """Apply covariance using solves. rhs is [P,K] or [P]."""
        c, d = self.center.shape
        rhs = torch.as_tensor(rhs, device=self.factor.device, dtype=self.factor.dtype)
        vector = rhs.ndim == 1
        if vector:
            rhs = rhs[:, None]
        if rhs.ndim != 2 or rhs.shape[0] != c*d:
            raise ValueError("rhs must be [P,K] or [P]")
        if self.structure in ("diag", "covariance_decorrelated", "covariance_diagonal"):
            variance = self.factor.flatten().reciprocal().square() if self.structure == "diag" else self.factor.flatten().square()
            out = variance[:, None] * rhs
        elif self.structure == "classblock":
            out = torch.cholesky_solve(rhs.reshape(c, d, -1), self.factor).reshape_as(rhs)
        else:
            out = torch.cholesky_solve(rhs, self.factor)
        return out[:, 0] if vector else out

    def marginal_variances(self, *, column_chunk=128, resource_guard=None):
        """Exact selected-column solves; never materialize a dense inverse."""
        if isinstance(column_chunk, bool) or not isinstance(column_chunk, int) or column_chunk < 1:
            raise ValueError("column_chunk must be positive")
        if self.structure == "diag":
            return self.factor.reciprocal().square()
        if self.structure in ("covariance_decorrelated", "covariance_diagonal"):
            return self.factor.square()
        c, d = self.center.shape
        # Block case solves within each d-by-d matrix, not the global P matrix.
        count, size = (c, d) if self.structure == "classblock" else (1, c*d)
        factors = self.factor if count > 1 or self.structure == "classblock" else self.factor[None]
        result = torch.empty((count, size), device=self.factor.device, dtype=self.factor.dtype)
        for start in range(0, size, column_chunk):
            if resource_guard is not None:
                resource_guard.checkpoint("marginals_before_columns_%d"%start)
            n = min(column_chunk, size-start)
            rhs = self.factor.new_zeros((count, size, n))
            local = torch.arange(n, device=self.factor.device)
            rhs[:, start+local, local] = 1
            solved = torch.cholesky_solve(rhs, factors)
            result[:, start:start+n] = solved[:, start+local, local]
            if resource_guard is not None:
                resource_guard.checkpoint("marginals_after_columns_%d"%start)
        return result.reshape(c, d)

    def to_payload(self):
        return {"schema": "LA_V3_PRECISION_POSTERIOR_V1", "structure": self.structure,
                "factor": self.factor.detach().cpu(), "center": self.center.detach().cpu(),
                "metadata": dict(self.metadata), "phases": list(self.phases)}

    @classmethod
    def from_payload(cls, payload):
        if payload.get("schema") != "LA_V3_PRECISION_POSTERIOR_V1":
            raise ValueError("Unknown posterior payload")
        if payload["metadata"].get("center_sha256") != tensor_sha256(payload["center"]):
            raise ValueError("Posterior payload center fingerprint mismatch")
        return cls(payload["structure"], payload["factor"], payload["center"],
                   dict(payload["metadata"]), list(payload["phases"]))


@torch.no_grad()
def posterior_from_curvature(curvature, *, prior_precision=10000., jitter=1e-6,
                             decorrelate=False, factor_dtype=None, marginal_column_chunk=128,
                             resource_guard=None):
    """Factor Q=G+lambda I, optionally retain only covariance marginals.

    decorrelate is a matched-marginal covariance CONTROL, not diagonal Laplace.
    Failures are explicit: there is no hidden jitter escalation or PSD repair.
    """
    prior = _positive(prior_precision, "prior_precision")
    jitter = _positive(jitter, "jitter", zero=True)
    dtype = factor_dtype or curvature.values.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("factor_dtype must be float32/float64")
    if curvature.values.device.type == "cuda":
        torch.cuda.synchronize(curvature.values.device)
    total_started = time.perf_counter()
    c, d = curvature.center.shape
    recorder = PhaseRecorder(curvature.values.device)
    if resource_guard is not None:
        resource_guard.checkpoint("precision_before_input_staging")
    with recorder.phase("T_precision_input_staging"):
        values = curvature.values.to(dtype=dtype)
    with recorder.phase("T_precision_input_raw_symmetry_audit_and_symmetrization"):
        if resource_guard is not None:
            resource_guard.checkpoint("precision_before_symmetry_audit")
        values,symmetry_audit=symmetrize_with_audit(values,curvature.structure)
        if resource_guard is not None:
            resource_guard.checkpoint("precision_after_symmetry_audit")
    with recorder.phase("T_precision_factor"):
        if resource_guard is not None:
            resource_guard.checkpoint("precision_before_allocation_and_factor")
        if curvature.structure == "diag":
            precision = values + prior + jitter
            if (precision <= 0).any():
                raise RuntimeError("Nonpositive diagonal precision")
            factor = precision.sqrt()
        else:
            size = d if curvature.structure == "classblock" else c*d
            precision = values + (prior+jitter)*torch.eye(size, device=values.device, dtype=dtype)
            factor = torch.linalg.cholesky(precision)
        if resource_guard is not None:
            resource_guard.checkpoint("precision_after_factor")
    diagonal = curvature.diagonal.to(dtype=dtype)
    metadata = {
        "schema": "LA_V3_POSTERIOR_METADATA_V1", "curvature_metadata": dict(curvature.metadata),
        "prior_precision": prior, "jitter": jitter, "factor_dtype": str(dtype),
        "center_sha256": tensor_sha256(curvature.center), "posterior_center_shifted": False,
        "factor_convention": "positive_diagonal_precision_sqrt" if curvature.structure == "diag" else "precision_lower_Cholesky_delta_solve_L_transpose",
        "sampling_covariance": "inverse_of_G_plus_prior_plus_jitter",
        "explicit_dense_inverse_constructed": False,
        "coordinate_precision_prior_share_min": float((prior/(diagonal+prior+jitter)).min()),
        "coordinate_precision_prior_share_max": float((prior/(diagonal+prior+jitter)).max()),
        "trace_G": float(diagonal.sum()), "parameters": c*d,
        "factor_storage_bytes": factor.numel()*factor.element_size(),
        "marginal_variance_changes_accompany_precision_structure_changes": True,
        "decorrelated_covariance_control": False,
        "precision_input_symmetry_audit":symmetry_audit,
    }
    posterior = PrecisionPosterior(curvature.structure, factor, curvature.center.clone(), metadata, recorder.records)
    if decorrelate:
        with recorder.phase("T_optional_marginals_or_densecov_no_inverse"):
            variance = posterior.marginal_variances(column_chunk=marginal_column_chunk,resource_guard=resource_guard)
            if not torch.isfinite(variance).all() or (variance <= 0).any():
                raise RuntimeError("Invalid marginal covariance from precision solves")
            factor = variance.sqrt()
        metadata = dict(metadata, factor_convention="diagonal_covariance_std_from_exact_source_marginals",
                        sampling_covariance="diag_of_source_covariance_not_inverse_diag_precision",
                        decorrelated_covariance_control=True, source_precision_structure=curvature.structure,
                        factor_storage_bytes=factor.numel()*factor.element_size())
        posterior = PrecisionPosterior("covariance_decorrelated", factor, curvature.center.clone(), metadata, recorder.records)
    if values.device.type == "cuda":
        torch.cuda.synchronize(values.device)
    posterior.metadata["wall_s_total_including_staging_and_hashing_excluding_serialization"] = time.perf_counter()-total_started
    if resource_guard is not None:
        resource_guard.checkpoint("posterior_factor_and_optional_marginals_complete")
    return posterior
