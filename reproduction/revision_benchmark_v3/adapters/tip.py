"""Tip-Adapter and Tip-Adapter-F with fixed official initialization coefficients.

Algorithm source: Tip-Adapter commit d0e2d6f8c5feb8b6ce937b757810761f7155d4d5.
The shared bank contains raw float32 [original, augmentation, dimension]
features. Official utils.py averages RAW view embeddings, then normalizes each
original's mean; normalizing every view first would be a different algorithm.
Training and checkpoint selection are controlled by the shared runner. TipA-f
with the shared SGD/300 recipe is explicitly a matched_SGD variant.
"""
import torch
from torch import nn
from torch.nn import functional as F


OFFICIAL_COMMIT = "d0e2d6f8c5feb8b6ce937b757810761f7155d4d5"
OFFICIAL_ALPHA = {"caltech101": 3.0, "dtd": 2.0, "eurosat": 2.0,
                  "fgvc_aircraft": 5.0, "food101": 1.17, "imagenet": 1.17,
                  "oxford_flowers": 10.0, "oxford_pets": 1.17,
                  "stanford_cars": 3.0, "sun397": 1.17, "ucf101": 3.0}
ALIASES = {"fgvc": "fgvc_aircraft", "food-101": "food101",
           "caltech-101": "caltech101", "flowers102": "oxford_flowers"}


class TipAAdapter(nn.Module):
    method_id = "TipA"
    has_separate_posterior = False
    training_free = True
    official_commit = OFFICIAL_COMMIT

    def __init__(self, text_prototypes, logit_scale, **cfg):
        super().__init__()
        dataset = cfg.pop("dataset", None)
        if dataset is not None:
            dataset = ALIASES.get(str(dataset).lower(), str(dataset).lower())
        alpha = cfg.pop("alpha", cfg.pop("init_alpha", None))
        beta = cfg.pop("beta", cfg.pop("init_beta", 1.0))
        if alpha is None:
            if dataset not in OFFICIAL_ALPHA:
                raise ValueError("Tip adapter requires a supported dataset or explicit fixed alpha")
            alpha = OFFICIAL_ALPHA[dataset]
        dtype, device = cfg.pop("dtype", torch.float32), cfg.pop("device", None)
        self.n_originals = cfg.pop("n_originals", None)
        self.augmentations = cfg.pop("augmentations", None)
        if cfg:
            raise TypeError("unknown Tip options: %s" % sorted(cfg))
        text = torch.as_tensor(text_prototypes).detach().to(device=device, dtype=dtype).clone()
        if text.ndim != 2 or min(text.shape) < 1 or not bool(torch.isfinite(text).all()):
            raise ValueError("text_prototypes must be a finite floating [C,d] tensor")
        if bool((text.norm(dim=-1) == 0).any()):
            raise ValueError("text prototypes must be nonzero")
        scale = torch.as_tensor(logit_scale, device=text.device, dtype=text.dtype).detach().clone()
        coefficients = torch.tensor([alpha, beta], device=text.device, dtype=text.dtype)
        if scale.numel() != 1 or not bool(torch.isfinite(scale).all()) or scale.item() <= 0:
            raise ValueError("logit_scale must be a positive already exponentiated scalar")
        if not bool(torch.isfinite(coefficients).all()) or (coefficients < 0).any():
            raise ValueError("alpha and beta must be finite and nonnegative")
        self.dataset = dataset
        self.num_classes, self.clip_latent_dim = text.shape
        self.register_buffer("base_text_features", text)
        self.register_buffer("logit_scale", scale.reshape(()))
        self.register_buffer("alpha", coefficients[0].clone())
        self.register_buffer("beta", coefficients[1].clone())
        self.register_buffer("cache_keys", None)       # [d, original_support_count]
        self.register_buffer("cache_values", None)     # [original_support_count, C]
        self.register_buffer("cache_initialized", torch.tensor(False, device=text.device))
        if not self.training_free:
            self.register_parameter("cache_weights", None)  # official linear weight [N,d]
        self._cache_ready = False
        self.register_load_state_dict_post_hook(self._restore_ready)

    def _restore_ready(self, module, incompatible_keys):
        self._cache_ready = bool(self.cache_initialized.item())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for name in ("cache_keys", "cache_values"):
            key = prefix + name
            if key in state_dict and self._buffers[name] is None:
                self._buffers[name] = torch.empty_like(state_dict[key], device=self.logit_scale.device)
        key = prefix + "cache_weights"
        if not self.training_free and key in state_dict and self.cache_weights is None:
            self.cache_weights = nn.Parameter(torch.empty_like(state_dict[key], device=self.logit_scale.device))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    @torch.no_grad()
    def initialize_bank(self, support_features, support_labels=None):
        if self._cache_ready:
            raise RuntimeError("cache may only be initialized once")
        if isinstance(support_features, dict):
            if support_labels is not None:
                raise ValueError("do not supply labels twice")
            support_labels = support_features["support_labels"]
            support_features = support_features["support_features"]
        bank = torch.as_tensor(support_features, device=self.logit_scale.device,
                               dtype=self.base_text_features.dtype)
        labels = torch.as_tensor(support_labels, device=bank.device, dtype=torch.long)
        if bank.ndim != 3 or bank.shape[-1] != self.clip_latent_dim or min(bank.shape[:2]) < 1:
            raise ValueError("initialize_bank expects [N_originals,A,d]")
        if labels.shape != (bank.shape[0],) or (labels < 0).any() or (labels >= self.num_classes).any():
            raise ValueError("one valid original-image label is required per support item")
        if not bool(torch.isfinite(bank).all()) or bool((bank.norm(dim=-1) == 0).any()):
            raise ValueError("raw cache features must be finite and nonzero")
        # Source stacks complete original-image feature rows across augmentations
        # as [A,N,d], then mean(0); reproduce its reduction order.
        means = bank.permute(1, 0, 2).contiguous().mean(dim=0)
        if bool((means.norm(dim=-1) == 0).any()):
            raise ValueError("mean raw cache features have zero norm")
        means = means / means.norm(dim=-1, keepdim=True)
        self.cache_keys = means.permute(1, 0).detach().clone()
        self.cache_values = F.one_hot(labels, num_classes=self.num_classes).to(bank.dtype)
        if not self.training_free:
            self.cache_weights = nn.Parameter(self.cache_keys.t().clone())
        self.n_originals, self.augmentations = bank.shape[:2]
        self.cache_initialized.fill_(True)
        self._cache_ready = True
        return self

    def initialize_support(self, features, labels, *, n_originals=None, augmentations=None):
        """Flat conversion is original-major; dimensions must be explicit."""
        if features.ndim == 3:
            return self.initialize_bank(features, labels)
        n = self.n_originals if n_originals is None else n_originals
        a = self.augmentations if augmentations is None else augmentations
        if n is None or a is None or int(n) < 1 or int(a) < 1:
            raise ValueError("flat cache initialization requires n_originals and augmentations")
        n, a = int(n), int(a)
        if tuple(features.shape) != (n * a, self.clip_latent_dim):
            raise ValueError("flat cache shape disagrees with original and augmentation counts")
        if len(labels) == n * a:
            expanded = labels.reshape(n, a)
            if not torch.equal(expanded, expanded[:, :1].expand_as(expanded)):
                raise ValueError("flat labels are not original-major repeated augmentation labels")
            labels = expanded[:, 0]
        elif len(labels) != n:
            raise ValueError("labels must identify originals or their repeated augmentation rows")
        return self.initialize_bank(features.reshape(n, a, self.clip_latent_dim), labels)

    def _normalized_features(self, features):
        x = torch.as_tensor(features, device=self.logit_scale.device, dtype=self.base_text_features.dtype)
        if x.ndim != 2 or x.shape[1] != self.clip_latent_dim:
            raise ValueError("features must have shape [B,d]")
        return x / x.norm(dim=-1, keepdim=True)

    def _normalized_logits(self, images):
        if not self._cache_ready:
            raise RuntimeError("initialize_bank must precede prediction or training")
        text_weights = (self.base_text_features /
                        self.base_text_features.norm(dim=-1, keepdim=True)).t()
        affinity = images @ self.cache_keys if self.training_free else F.linear(images, self.cache_weights)
        cache_logits = ((-1) * (self.beta - self.beta * affinity)).exp() @ self.cache_values
        clip_logits = self.logit_scale * images @ text_weights
        return clip_logits + cache_logits * self.alpha

    def forward(self, features):
        return self._normalized_logits(self._normalized_features(features))

    def deterministic_proba(self, features):
        return self.forward(features).softmax(-1)

    def predict_proba(self, features, *, mc_samples=1000, generator=None, noise=None):
        return self.deterministic_proba(features)

    def training_loss(self, features, labels, *, epoch, total_epochs,
                      mc_samples=None, generator=None, noise=None):
        raise RuntimeError("TipA is training-free; training_loss is not applicable")


class TipAFAdapter(TipAAdapter):
    method_id = "TipA-f"
    training_free = False

    def training_loss(self, features, labels, *, epoch, total_epochs,
                      mc_samples=None, generator=None, noise=None):
        if total_epochs <= 0 or epoch < 0:
            raise ValueError("epoch must be nonnegative and total_epochs positive")
        logits = self.forward(features)
        labels = torch.as_tensor(labels, device=logits.device, dtype=torch.long)
        ce = F.cross_entropy(logits, labels)
        return {"loss": ce, "ce": ce, "regularizer": ce.new_zeros(())}
