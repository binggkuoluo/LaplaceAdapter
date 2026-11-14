"""LA core extracted from the frozen active EuroSAT trainer.

The training center and posterior precision are independent choices.  This
module defaults preserve the original L2 training loss, clipped top-3 diagonal
GGN, unshifted center, and linearized probability-averaged prediction. V3 adds
explicit L2/init/prior/top-k/cap ablation options; old defaults stay unchanged.
No dataset, image encoder, checkpoint selection, or temperature search lives
here. ``logit_scale`` is already exponentiated. Prediction temperature is 1.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.functional import jacobian


class LAAdapter(nn.Module):
    method_id = "LA"
    has_separate_posterior = True

    def __init__(self, text_prototypes, logit_scale, **kwargs):
        super().__init__()
        prototypes = torch.as_tensor(text_prototypes).detach().clone()
        if prototypes.ndim != 2 or not prototypes.is_floating_point():
            raise ValueError("text_prototypes must be floating [classes, dimension]")
        if min(prototypes.shape) < 1 or not torch.isfinite(prototypes).all():
            raise ValueError("text_prototypes must be nonempty and finite")
        if (prototypes.norm(dim=-1) == 0).any():
            raise ValueError("zero text prototypes cannot be normalized")
        scale = torch.as_tensor(logit_scale, dtype=prototypes.dtype,
                                device=prototypes.device).detach().clone()
        if scale.numel() != 1 or not torch.isfinite(scale).all() or scale.item() <= 0:
            raise ValueError("logit_scale is an already exponentiated positive scalar")
        # V3 ablation options are explicit. Their defaults retain the V2 path.
        prior_precision = float(kwargs.pop("prior_precision", 10000.0))
        jitter = float(kwargs.pop("jitter", 1e-6))
        training_l2_weight = float(kwargs.pop("training_l2_weight", 1.0))
        initialization = kwargs.pop("initialization", "text")
        initialization_seed = kwargs.pop("initialization_seed", 21004)
        clip_quantile = kwargs.pop("clip_quantile", .95)
        topk = kwargs.pop("topk", 3)
        if kwargs:
            raise TypeError("unknown LA options: %s" % sorted(kwargs))
        if not math.isfinite(prior_precision) or prior_precision <= 0:
            raise ValueError("prior_precision must be positive finite")
        if not math.isfinite(jitter) or jitter < 0:
            raise ValueError("jitter must be finite and nonnegative")
        if not math.isfinite(training_l2_weight) or training_l2_weight < 0:
            raise ValueError("training_l2_weight must be finite and nonnegative")
        if initialization not in ("text", "ZS", "random_normmatched"):
            raise ValueError("initialization must be text/ZS or random_normmatched")
        if topk is not None and (isinstance(topk, bool) or not isinstance(topk, int) or topk < 1):
            raise ValueError("topk must be None or a positive integer")
        if clip_quantile is not None and (isinstance(clip_quantile, bool) or not 0 < float(clip_quantile) <= 1):
            raise ValueError("clip_quantile must be None or in (0,1]")
        self.num_classes, self.clip_latent_dim = prototypes.shape
        self.prior_precision, self.jitter = prior_precision, jitter
        self.training_l2_weight = training_l2_weight
        self.initialization = "text" if initialization == "ZS" else initialization
        self.initialization_seed = int(initialization_seed)
        self.clip_quantile, self.topk = clip_quantile, topk
        self.register_buffer("logit_scale", scale.reshape(()))
        self.register_buffer("base_text_features", prototypes.clone())
        initial = prototypes.clone()
        if self.initialization == "random_normmatched":
            rng = torch.Generator(device="cpu").manual_seed(self.initialization_seed)
            direction = torch.randn(prototypes.shape, generator=rng, dtype=prototypes.dtype)
            direction = direction / direction.norm(dim=-1, keepdim=True)
            initial = direction.to(prototypes) * prototypes.norm(dim=-1, keepdim=True)
        self.prototypes = nn.Parameter(initial)
        self.register_buffer("alpha_constraint", torch.zeros(self.num_classes,
                              dtype=prototypes.dtype, device=prototypes.device))
        self.register_buffer("support_initialized", torch.tensor(False,
                              device=prototypes.device))
        self._support_ready = False
        self.register_load_state_dict_post_hook(self._restore_support_ready)
        self.register_buffer("ggn_diag", None)
        self.register_buffer("ggn_diag_clipped", None)
        self.register_buffer("ggn_clip_threshold", None)
        self.register_buffer("gradient_diag_sum", None)
        self.register_buffer("ggn_cov", None)
        self.register_buffer("prototypes_map", None)

    def _restore_support_ready(self, module, incompatible_keys):
        self._support_ready = bool(self.support_initialized.item())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # None buffers are omitted by an unbuilt instance's state_dict. Allocate
        # only buffers present in a saved posterior before PyTorch validates keys.
        dynamic = ("ggn_diag", "ggn_diag_clipped", "ggn_clip_threshold",
                   "gradient_diag_sum", "ggn_cov", "prototypes_map")
        for name in dynamic:
            key = prefix + name
            if key in state_dict and self._buffers[name] is None:
                saved = state_dict[key]
                expected_shape = () if name == "ggn_clip_threshold" else tuple(self.prototypes.shape)
                if tuple(saved.shape) != expected_shape:
                    error_msgs.append("%s shape %s does not match %s" % (
                        key, tuple(saved.shape), expected_shape))
                    continue
                self._buffers[name] = torch.empty_like(saved, device=self.prototypes.device)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def _features(self, features, *, validate=False):
        if features.ndim != 2 or features.shape[1] != self.clip_latent_dim:
            raise ValueError("features must have shape [batch, feature_dimension]")
        features = features.to(self.prototypes)
        if validate and (not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any()):
            raise ValueError("features must be finite with nonzero row norms")
        return features

    def _labels(self, labels, count, *, validate=False):
        labels = labels.to(device=self.prototypes.device, dtype=torch.long)
        if labels.ndim != 1 or len(labels) != count:
            raise ValueError("labels must have one entry per feature")
        if count == 0 or (validate and (labels.min() < 0 or labels.max() >= self.num_classes)):
            raise ValueError("labels must be nonempty and within the class space")
        return labels

    def _logits_with_proto(self, features, prototypes):
        # Keep the source multiplication and normalization order exactly.
        images = features / features.norm(dim=-1, keepdim=True)
        text = prototypes / prototypes.norm(dim=-1, keepdim=True)
        return images @ text.t() * self.logit_scale

    def forward(self, features):
        return self._logits_with_proto(self._features(features), self.prototypes)

    @torch.no_grad()
    def initialize_support(self, features, labels):
        """Initialize alpha once using the complete shared augmented bank.

        For class c this is the mean zero-shot probability of the true class
        over rows with label c. It is not confidence averaged by predicted class.
        """
        if self._support_ready:
            raise RuntimeError("support-dependent alpha may only be initialized once")
        features = self._features(features, validate=True)
        labels = self._labels(labels, len(features), validate=True)
        one_hot = F.one_hot(labels, num_classes=self.num_classes)
        counts = one_hot.sum(0)
        if (counts == 0).any():
            raise ValueError("every target class must occur in the support bank")
        logits = self._logits_with_proto(features, self.base_text_features)
        performance = torch.diag(logits.softmax(-1).t() @ one_hot.to(logits.dtype)) / counts
        self.alpha_constraint.copy_(performance.to(self.alpha_constraint))
        self.support_initialized.fill_(True)
        self._support_ready = True
        return self.alpha_constraint.detach().clone()

    def training_loss(self, features, labels, *, epoch, total_epochs,
                      mc_samples=None, generator=None, noise=None):
        """Deterministic center loss; MC arguments do not affect training."""
        if not self._support_ready:
            raise RuntimeError("initialize_support must precede training")
        if total_epochs <= 0 or epoch < 0:
            raise ValueError("total_epochs must be positive and epoch nonnegative")
        # Shared banks are validated at initialization; avoid extra CUDA scalar
        # synchronizations in the measured training path.
        features = self._features(features)
        labels = self._labels(labels, len(features))
        ce = F.cross_entropy(self._logits_with_proto(features, self.prototypes), labels)
        squared_distance = (self.prototypes - self.base_text_features.clone()).pow(2).sum(-1)
        regularizer = torch.mean(self.alpha_constraint * squared_distance)
        if self.training_l2_weight != 1.0:
            regularizer = regularizer * self.training_l2_weight
        return {"loss": ce + regularizer, "ce": ce, "regularizer": regularizer}

    def deterministic_proba(self, features):
        return self.forward(features).softmax(dim=-1)

    def build_posterior(self, features, labels, *, batch_size=8):
        """Sum source top-3 diagonal GGN over all supplied augmented rows.

        CPU float32 accumulation and global 95th-percentile clipping match
        the active implementation. No /N or augmentation normalization occurs.
        The clipped residual-gradient sum is retained for evidence but never
        shifts the posterior center.
        """
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        features = self._features(features, validate=True)
        labels = self._labels(labels, len(features), validate=True)
        classes, dimension = self.prototypes.shape
        size = classes * dimension
        raw = torch.zeros(size, dtype=torch.float32, device="cpu")
        gradient_sum = torch.zeros_like(raw)
        for start in range(0, len(features), batch_size):
            xb, yb = features[start:start + batch_size], labels[start:start + batch_size]
            with torch.no_grad():
                probs = self._logits_with_proto(xb, self.prototypes).softmax(1)
                prob_diag = probs * (1 - probs)
            for index in range(len(xb)):
                xi = xb[index:index + 1]
                topk = torch.topk(probs[index], k=min(self.topk or classes, classes)).indices
                with torch.enable_grad():
                    def selected_logits(proto):
                        return self._logits_with_proto(xi, proto).squeeze(0)[topk]
                    jac = jacobian(selected_logits, self.prototypes,
                                   create_graph=False, vectorize=False, strict=False)
                jac = jac.reshape(len(topk), -1).t()
                weighted = jac * prob_diag[index][topk].unsqueeze(0)
                raw.add_(torch.sum(weighted * jac, dim=1).float().cpu())
                target = F.one_hot(yb[index], num_classes=classes).float()
                residual = probs[index] - target
                grad = jac @ residual[topk].unsqueeze(-1)
                norm = grad.norm()
                if norm > 20:
                    grad = grad / (norm + 1e-6) * 20.0
                gradient_sum.add_(grad.view(-1).float().cpu())
        raw = raw.to(self.prototypes.device)
        threshold = torch.quantile(raw, float(self.clip_quantile)) if self.clip_quantile is not None else raw.max()
        clipped = raw.clamp(max=threshold)
        # Reciprocal(float32 1e-4) is exactly 10000 in the reference fixture.
        cov = 1 / (clipped + self.prior_precision + self.jitter)
        self.ggn_diag = raw.view(classes, dimension).detach()
        self.ggn_diag_clipped = clipped.view(classes, dimension).detach()
        self.ggn_clip_threshold = threshold.detach()
        self.gradient_diag_sum = gradient_sum.to(self.prototypes.device).view(classes, dimension)
        self.ggn_cov = cov.view(classes, dimension).detach()
        self.prototypes_map = self.prototypes.detach().clone()
        return {"ggn_diag": self.ggn_diag, "ggn_diag_clipped": self.ggn_diag_clipped,
                "ggn_cov": self.ggn_cov, "posterior_center": self.prototypes_map,
                "clip_threshold": self.ggn_clip_threshold}

    def predict_proba(self, features, *, mc_samples=1000, generator=None, noise=None):
        if self.ggn_cov is None or self.prototypes_map is None:
            raise RuntimeError("build_posterior must precede posterior prediction")
        if not torch.equal(self.prototypes.detach(), self.prototypes_map):
            raise RuntimeError("training center changed after posterior construction")
        if not isinstance(mc_samples, int) or mc_samples < 1:
            raise ValueError("mc_samples must be a positive integer")
        features = self._features(features)
        shape = (mc_samples, self.num_classes, self.clip_latent_dim)
        if noise is None:
            draw_device = generator.device if generator is not None else self.prototypes.device
            noise = torch.randn(shape, generator=generator, device=draw_device,
                                dtype=self.prototypes.dtype)
        elif tuple(noise.shape) != shape:
            raise ValueError("noise must be [mc_samples, classes, feature_dimension]")
        noise = noise.to(self.prototypes)
        if not torch.isfinite(noise).all():
            raise ValueError("noise must be finite standard-normal draws")
        center = self.prototypes.detach().flatten()
        samples = self.prototypes_map.flatten().unsqueeze(0) + (
            noise.reshape(mc_samples, -1) * self.ggn_cov.flatten().sqrt().unsqueeze(0))
        delta = samples - center.unsqueeze(0)
        outputs = []
        for index in range(len(features)):
            xi = features[index:index + 1]
            with torch.no_grad():
                base = self._logits_with_proto(xi, self.prototypes)
            with torch.enable_grad():
                def all_logits(proto):
                    return self._logits_with_proto(xi, proto)
                jac = jacobian(all_logits, self.prototypes, create_graph=False,
                               vectorize=False, strict=False).squeeze(0)
            jac = jac.reshape(self.num_classes, -1)
            correction = torch.matmul(jac, delta.t())
            logits_samples = base.unsqueeze(2) + correction
            probability = logits_samples.softmax(dim=1).mean(dim=2)
            if not torch.isfinite(probability).all():
                raise RuntimeError("nonfinite LA posterior probability")
            outputs.append(probability.detach())
        if not outputs:
            return features.new_empty((0, self.num_classes))
        return torch.cat(outputs, dim=0)
