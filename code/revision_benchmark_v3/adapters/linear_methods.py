"""Explicit LP, regular TaskRes, and frozen-encoder CrossModal profiles.

These are shared-input benchmark variants, not reconstructions of unpublished
BayesAdapter baseline configurations.  Raw text means enter the API; the heads
apply their own official initialization and normalization rules.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _inputs(text_prototypes, logit_scale, kwargs):
    dtype = kwargs.pop("dtype", torch.float32)
    device = kwargs.pop("device", None)
    base = torch.as_tensor(text_prototypes).detach().to(device=device, dtype=dtype).clone()
    if base.ndim != 2 or min(base.shape) < 1:
        raise ValueError("text_prototypes must be nonempty [C,d]")
    if not torch.isfinite(base).all() or (base.norm(dim=-1) == 0).any():
        raise ValueError("text prototypes must be finite and nonzero")
    scale = torch.as_tensor(logit_scale, device=base.device, dtype=base.dtype).detach().clone()
    if scale.numel() != 1 or not torch.isfinite(scale).all() or scale.item() <= 0:
        raise ValueError("logit_scale must be positive and already exponentiated")
    return base, scale.reshape(())


def _remaining(kwargs):
    if kwargs:
        raise TypeError("Unknown method options: " + ", ".join(sorted(kwargs)))


class _FeatureHead(nn.Module):
    has_separate_posterior = False

    def _features(self, features):
        if features.ndim != 2 or features.shape[1] != self.base_text_features.shape[1]:
            raise ValueError("features must be [B,d]")
        return features.to(self.base_text_features)

    def initialize_support(self, features, labels):
        if features.ndim != 2 or features.shape[1] != self.base_text_features.shape[1]:
            raise ValueError("initialize_support expects flattened [N*A,d]")
        if labels.ndim != 1 or len(labels) != len(features):
            raise ValueError("support labels must align with flattened features")
        # These profiles do not estimate a prior or hyperparameter from images.
        return self

    def initialize_bank(self, features, labels):
        if features.ndim != 3 or labels.ndim != 1 or len(features) != len(labels):
            raise ValueError("initialize_bank expects [N,A,d] and [N]")
        n, a, d = features.shape
        return self.initialize_support(features.reshape(n*a, d), labels.repeat_interleave(a))

    def training_loss(self, features, labels, *, epoch, total_epochs,
                      mc_samples=None, generator=None, noise=None):
        logits = self(features)
        labels = labels.to(device=logits.device, dtype=torch.long)
        ce = F.cross_entropy(logits, labels)
        return {"loss": ce, "ce": ce, "regularizer": ce * 0.0}

    def deterministic_proba(self, features):
        return self(features).softmax(-1)

    def predict_proba(self, features, *, mc_samples=1000, generator=None, noise=None):
        return self.deterministic_proba(features)


class LPAdapter(_FeatureHead):
    """CLAP's RANDOM/none cosine head, explicitly labelled LP_cosine_random."""
    method_id = "LP"
    variant_label = "LP_cosine_random"
    official_commit = "dbdf4095b3d824546474c725539b9f4efff3ca0e"

    def __init__(self, text_prototypes, logit_scale, **kwargs):
        super().__init__()
        init_seed = kwargs.pop("initialization_seed", None)
        base, scale = _inputs(text_prototypes, logit_scale, kwargs)
        _remaining(kwargs)
        self.register_buffer("base_text_features", base)
        self.register_buffer("logit_scale", scale)
        # The official RANDOM initializer draws on CPU before model.to(device).
        weight = torch.empty(base.shape, dtype=base.dtype, device="cpu")
        if init_seed is None:
            nn.init.kaiming_normal_(weight)
        else:
            rng = torch.Generator(device="cpu").manual_seed(int(init_seed))
            # Older supported PyTorch releases do not expose the initializer's
            # generator keyword.  Swap only the CPU state in a restoring scope;
            # this preserves both global CPU and all CUDA random streams.
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(rng.get_state())
                nn.init.kaiming_normal_(weight)
        self.prototypes = nn.Parameter(weight.to(base))
        self.initialization_seed = None if init_seed is None else int(init_seed)

    def forward(self, features):
        x = self._features(features)
        w = self.prototypes
        return (x / x.norm(dim=-1, keepdim=True)) @ (w / w.norm(dim=-1, keepdim=True)).t() * self.logit_scale


class TaskResAdapter(_FeatureHead):
    """Regular TaskRes with an explicit, source-bound residual scale."""
    method_id = "TaskRes_regular"
    variant_label = "TaskRes_regular_common_SGD"
    official_commit = "5195359661d6bef661090c33b81aacfc7d7cc181"

    def __init__(self, text_prototypes, logit_scale, **kwargs):
        super().__init__()
        residual_scale = float(kwargs.pop("residual_scale", 0.5))
        if not __import__('math').isfinite(residual_scale) or residual_scale <= 0:
            raise ValueError("residual_scale must be finite and positive")
        base, scale = _inputs(text_prototypes, logit_scale, kwargs)
        _remaining(kwargs)
        self.register_buffer("base_text_features", base)
        self.register_buffer("logit_scale", scale)
        self.register_buffer("residual_scale", torch.tensor(residual_scale, device=base.device, dtype=base.dtype))
        self.text_feature_residuals = nn.Parameter(torch.zeros_like(base))

    @property
    def prototypes(self):
        return self.base_text_features + self.residual_scale * self.text_feature_residuals

    def forward(self, features):
        x = self._features(features)
        w = self.prototypes
        # Preserve multiplication order in the official TaskRes CustomCLIP.
        return self.logit_scale * (x / x.norm(dim=-1, keepdim=True)) @ (w / w.norm(dim=-1, keepdim=True)).t()


class CrossModalAdapter(_FeatureHead):
    """Official linear/zeroshot head, with explicit equal-size modality batches.

    The benchmark shares B image rows and adds B text rows sampled uniformly
    with replacement from C raw class-text means. This retains equal image/text
    CE weighting while keeping the shared image stream intact. It is labelled
    separately from the original shuffled text-loader/validation-sweep recipe.
    """
    method_id = "CrossModal"
    variant_label = "CrossModal_linear_ZS_equal_modal_common_SGD"
    official_commit = "c0eccb7baa9ab30ba14629c56eb6ce86e53f1016"

    def __init__(self, text_prototypes, logit_scale, **kwargs):
        super().__init__()
        self.text_seed = int(kwargs.pop("text_seed", 20261029))
        self.text_pool_mode = kwargs.pop("text_pool_mode", "class_mean")
        if self.text_pool_mode not in ("class_mean", "individual_templates"):
            raise ValueError("Unknown CrossModal text pool mode")
        base, scale = _inputs(text_prototypes, logit_scale, kwargs)
        _remaining(kwargs)
        self.register_buffer("base_text_features", base)
        self.register_buffer("logit_scale", scale)
        self.register_buffer("text_labels", torch.arange(base.shape[0], device=base.device, dtype=torch.long))
        self.register_buffer("text_template_features", base.unsqueeze(1).clone())
        # The official zero-shot builder accumulates/normalizes a CPU weight
        # matrix before moving the completed linear head to the GPU.
        self.prototypes = nn.Parameter(F.normalize(base.detach().cpu(), dim=1).to(base))
        self.text_generator = torch.Generator(device="cpu").manual_seed(self.text_seed)
        self.text_presentations = 0
        self.last_training_usage = None
        self.last_text_indices = None

    def configure_text_pool(self, template_features):
        pool = torch.as_tensor(template_features, device=self.base_text_features.device,
                               dtype=self.base_text_features.dtype).detach().clone()
        c, d = self.base_text_features.shape
        if pool.ndim != 3 or pool.shape[0] != c or pool.shape[2] != d or pool.shape[1] < 1:
            raise ValueError("Text template pool must be [C,T,d]")
        if not torch.isfinite(pool).all() or (pool.norm(dim=-1) == 0).any():
            raise ValueError("Text template pool must be finite and nonzero")
        if not torch.allclose(pool.mean(1), self.base_text_features, atol=3e-5, rtol=2e-4):
            raise ValueError("Template means differ from shared raw text prototypes")
        self.text_template_features = pool
        return self

    def get_extra_state(self):
        return {"text_seed": self.text_seed, "text_generator_state": self.text_generator.get_state(),
                "text_presentations": self.text_presentations,
                "text_pool_mode": self.text_pool_mode,
                "profile": self.variant_label}

    def set_extra_state(self, state):
        if state.get("profile") != self.variant_label:
            raise ValueError("CrossModal text RNG state belongs to another profile")
        self.text_seed = int(state["text_seed"])
        self.text_generator.set_state(state["text_generator_state"].cpu())
        self.text_presentations = int(state["text_presentations"])
        if state.get("text_pool_mode", "class_mean") != self.text_pool_mode:
            raise ValueError("CrossModal checkpoint uses a different text pool")

    def forward(self, features):
        x = self._features(features)
        # Official LogitHead normalizes inputs only. Linear weights are unit
        # length initially, but are NOT renormalized after gradient updates.
        return F.linear(F.normalize(x, dim=1), self.prototypes, bias=None) * self.logit_scale

    def training_loss(self, features, labels, *, epoch, total_epochs,
                      mc_samples=None, generator=None, noise=None):
        x = self._features(features)
        labels = labels.to(device=x.device, dtype=torch.long)
        b = x.shape[0]
        indices = torch.randint(self.base_text_features.shape[0], (b,), generator=self.text_generator, device="cpu")
        template_indices = (torch.randint(self.text_template_features.shape[1], (b,),
                                         generator=self.text_generator, device="cpu")
                            if self.text_pool_mode == "individual_templates" and self.text_template_features.shape[1] > 1
                            else torch.zeros(b, dtype=torch.long))
        self.last_text_indices = torch.stack((indices, template_indices), dim=1)
        selected = indices.to(device=x.device)
        text = (self.text_template_features[selected, template_indices.to(x.device)]
                if self.text_pool_mode == "individual_templates" else self.base_text_features[selected])
        text_labels = self.text_labels[selected]
        # Equal-size concatenation matches the official train() CE core and
        # gives weight 1/2 to each modality, including a short final image batch.
        ce = F.cross_entropy(self(torch.cat((x, text), dim=0)), torch.cat((labels, text_labels), dim=0))
        self.text_presentations += b
        self.last_training_usage = {"image_rows": b, "text_rows": b, "total_rows": 2*b,
                                    "image_loss_weight": 0.5, "text_loss_weight": 0.5,
                                    "text_sampling": "uniform_class_then_template_with_replacement" if self.text_pool_mode == "individual_templates" else "uniform_class_mean_with_replacement",
                                    "templates_per_class": self.text_template_features.shape[1],
                                    "text_seed": self.text_seed}
        return {"loss": ce, "ce": ce, "regularizer": ce * 0.0}
