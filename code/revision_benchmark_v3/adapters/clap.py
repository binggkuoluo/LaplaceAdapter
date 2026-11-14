"""Feature-only CLAP, following official commit dbdf4095b3d824546474c725539b9f4efff3ca0e.

The official main CLAP configuration is INIT=ZS, CONSTRAINT=l2.  Text
prototypes remain unnormalized parameters; normalization happens only in the
classifier forward.  Class coefficients are estimated once from the zero-shot
predictions over the supplied augmented support bank.  This module deliberately
does not select checkpoints, temperatures, batches, or optimizer schedules.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CLAPAdapter(nn.Module):
    method_id = "CLAP"
    has_separate_posterior = False
    official_commit = "dbdf4095b3d824546474c725539b9f4efff3ca0e"
    constraint_profiles = frozenset(
        {"none"}
        | {metric + suffix for metric in ("l2", "cosine")
           for suffix in ("", "_balanced", "_corrected", "_constant")}
    )

    def __init__(self, text_prototypes: Tensor, logit_scale, **kwargs):
        super().__init__()
        constraint = kwargs.pop("constraint", None)
        profile = kwargs.pop("constraint_profile", None)
        if constraint is not None and profile is not None and constraint != profile:
            raise ValueError("constraint and constraint_profile disagree")
        self.constraint_profile = profile if profile is not None else constraint if constraint is not None else "l2"
        if self.constraint_profile not in self.constraint_profiles:
            raise ValueError("Unsupported fixed CLAP constraint profile: " + self.constraint_profile)
        initialization = kwargs.pop("initialization", None)
        init_alias = kwargs.pop("init", None)
        if initialization is not None and init_alias is not None and initialization != init_alias:
            raise ValueError("initialization and init disagree")
        initialization = initialization if initialization is not None else init_alias if init_alias is not None else "ZS"
        if initialization != "ZS":
            raise ValueError("CLAPAdapter implements the official ZS initialization only")
        dtype = kwargs.pop("dtype", torch.float32)
        device = kwargs.pop("device", None)
        self.support_chunk_size = int(kwargs.pop("support_chunk_size", 4096))
        if self.support_chunk_size < 1:
            raise ValueError("support_chunk_size must be positive")
        if kwargs:
            raise TypeError("Unknown CLAP arguments: " + ", ".join(sorted(kwargs)))
        base = torch.as_tensor(text_prototypes).detach().to(device=device, dtype=dtype).clone()
        if base.ndim != 2 or min(base.shape) < 1:
            raise ValueError("text_prototypes must have shape [C,d] with C,d positive")
        if not bool(torch.isfinite(base).all()) or bool((base.norm(dim=-1) == 0).any()):
            raise ValueError("text_prototypes must be finite and nonzero per class")
        scale = torch.as_tensor(logit_scale, device=base.device, dtype=base.dtype).detach().clone()
        if scale.numel() != 1 or not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
            raise ValueError("logit_scale is the positive, already exponentiated CLIP scale")
        self.initialization = "ZS"
        self.apply_constraint = self.constraint_profile
        self.register_buffer("base_text_features", base)
        self.register_buffer("logit_scale", scale.reshape(()))
        self.prototypes = nn.Parameter(base.clone())
        self.register_buffer("alpha_constraint", torch.zeros(base.shape[0], device=base.device, dtype=base.dtype))
        self.register_buffer("support_counts", torch.zeros(base.shape[0], device=base.device, dtype=torch.long))
        self.register_buffer("_support_initialized", torch.tensor(False, device=base.device))
        self._support_ready = False
        self.register_load_state_dict_post_hook(self._restore_support_ready)

    def _restore_support_ready(self, module, incompatible_keys):
        # Restore the Python guard once, rather than synchronizing a CUDA
        # boolean every time a regularized training loss is evaluated.
        self._support_ready = bool(self._support_initialized.item())

    def _features(self, features: Tensor, *, validate=False) -> Tensor:
        x = torch.as_tensor(features, device=self.prototypes.device, dtype=self.prototypes.dtype)
        if x.ndim != 2 or x.shape[1] != self.prototypes.shape[1]:
            raise ValueError("features must have shape [B,d]")
        # Finite/nonzero data are checked once by the shared bank gate and at
        # support initialization.  Avoid GPU scalar synchronizations in the
        # measured forward path, where the official code has none.
        if validate and (not bool(torch.isfinite(x).all()) or bool((x.norm(dim=-1) == 0).any())):
            raise ValueError("features must be finite and nonzero per sample")
        return x

    def _labels(self, labels: Tensor, n: int, *, validate=False) -> Tensor:
        y = torch.as_tensor(labels, device=self.prototypes.device)
        if y.ndim != 1 or y.shape[0] != n or y.dtype not in (torch.int32, torch.int64):
            raise ValueError("labels must be an integer vector with one value per sample")
        y = y.long()
        if n == 0 or (validate and bool(((y < 0) | (y >= self.prototypes.shape[0])).any())):
            raise ValueError("labels must be nonempty and lie in [0,C)")
        return y

    def _logits(self, x: Tensor, prototypes: Tensor) -> Tensor:
        return (x / x.norm(dim=-1, keepdim=True)) @ (prototypes / prototypes.norm(dim=-1, keepdim=True)).t() * self.logit_scale

    def forward(self, features: Tensor) -> Tensor:
        return self._logits(self._features(features), self.prototypes)

    @torch.no_grad()
    def initialize_support(self, features: Tensor, labels: Tensor):
        """Initialize fixed alpha once from raw [20N,d] support features.

        The official code applies softmax and the one-hot class accumulation on
        CPU.  Chunking bounds memory without changing the class-wise estimator;
        more than one chunk can change floating-point reduction order slightly.
        """
        if self._support_ready:
            raise RuntimeError("Support alpha is fixed: initialize_support may be called only once")
        x = self._features(features, validate=True)
        y = self._labels(labels, x.shape[0], validate=True)
        c = self.prototypes.shape[0]
        y_cpu = y.detach().cpu()
        counts = torch.bincount(y_cpu, minlength=c)
        if bool((counts == 0).any()):
            raise ValueError("All target classes must be represented in the support bank")
        if self.constraint_profile == "none":
            alpha = torch.zeros(c, dtype=self.prototypes.dtype)
        elif "balanced" in self.constraint_profile:
            alpha = torch.ones(c, dtype=self.prototypes.dtype)
        else:
            totals = torch.zeros(c, dtype=self.prototypes.dtype)
            for start in range(0, x.shape[0], self.support_chunk_size):
                end = start + self.support_chunk_size
                logits = self._logits(x[start:end], self.base_text_features).cpu()
                one_hot = F.one_hot(y_cpu[start:end], num_classes=c).to(logits.dtype)
                totals += torch.diag(torch.softmax(logits, -1).t() @ one_hot)
            alpha = totals / counts
            if "corrected" in self.constraint_profile:
                alpha *= c / alpha.sum().item()
            if "constant" in self.constraint_profile:
                alpha = torch.ones_like(alpha) * alpha.mean().item()
        self.alpha_constraint.copy_(alpha.to(self.alpha_constraint))
        self.support_counts.copy_(counts.to(self.support_counts.device))
        self._support_initialized.fill_(True)
        self._support_ready = True
        return self

    def zero_shot_constraint(self) -> Tensor:
        if self.constraint_profile == "none":
            return self.prototypes.sum() * 0.0
        if not self._support_ready:
            raise RuntimeError("Call initialize_support before constrained training")
        if self.constraint_profile.startswith("l2"):
            dissimilarity = (self.prototypes - self.base_text_features).pow(2).sum(-1)
        else:
            dissimilarity = 1 - F.cosine_similarity(self.prototypes, self.base_text_features)
        return torch.mean(self.alpha_constraint * dissimilarity)

    def training_loss(self, features: Tensor, labels: Tensor, *, epoch, total_epochs,
                      mc_samples=None, generator=None, noise=None) -> dict[str, Tensor]:
        # Epoch and MC arguments are shared-interface metadata, not CLAP inputs.
        logits = self(features)
        y = self._labels(labels, logits.shape[0])
        ce = F.cross_entropy(logits, y)
        regularizer = self.zero_shot_constraint()
        return {"loss": ce + regularizer, "ce": ce, "regularizer": regularizer}

    def deterministic_proba(self, features: Tensor) -> Tensor:
        return self(features).softmax(-1)

    def predict_proba(self, features: Tensor, *, mc_samples=1000, generator=None, noise=None) -> Tensor:
        # Deterministic: no MC draw or generator state is consumed.
        return self.deterministic_proba(features)
