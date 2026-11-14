"""BayesAdapter core, preserving official commit 92430b36 behavior.

``epoch`` is zero based. Prediction intentionally averages logits before
softmax, matching the released implementation rather than probability averaging.
"""
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class BAAdapter(nn.Module):
    method_id = "BA"
    has_separate_posterior = False

    def __init__(self, text_prototypes, logit_scale, **kwargs):
        super().__init__()
        prototypes = torch.as_tensor(text_prototypes).detach().clone()
        if prototypes.ndim != 2 or not prototypes.is_floating_point():
            raise ValueError("text_prototypes must be a floating [classes, dimension] tensor")
        if min(prototypes.shape) < 1:
            raise ValueError("text_prototypes must have nonempty dimensions")
        scale = torch.as_tensor(logit_scale, device=prototypes.device,
                                dtype=prototypes.dtype).detach().clone()
        if scale.numel() != 1 or not torch.isfinite(scale).all() or scale.item() <= 0:
            raise ValueError("logit_scale must be an already exponentiated positive scalar")
        self.num_classes, self.clip_latent_dim = prototypes.shape
        self.register_buffer("prior_mean", prototypes.clone())
        # The official initializer computes log(100) on CPU before moving it.
        initial_logstd = (-torch.log(torch.tensor(100.0)) *
                          torch.ones(self.num_classes)).to(prototypes)
        self.register_buffer("prior_logstd", initial_logstd.clone())
        self.register_buffer("logit_scale", scale.reshape(()))
        self.text_features_unnorm_mean = nn.Parameter(prototypes.clone())
        self.text_features_unnorm_logstd = nn.Parameter(initial_logstd.clone())

    def initialize_support(self, features, labels):
        """BA initialization uses text prototypes and does not consume support here."""
        return None

    def _features(self, features):
        if features.ndim != 2 or features.shape[1] != self.clip_latent_dim:
            raise ValueError("features must have shape [batch, feature_dimension]")
        return features.to(self.text_features_unnorm_mean)

    def _sample_logits(self, features, mc_samples, generator=None, noise=None):
        if not isinstance(mc_samples, int) or mc_samples < 1:
            raise ValueError("mc_samples must be a positive integer")
        shape = (mc_samples, self.num_classes, self.clip_latent_dim)
        if noise is None:
            # Official sampling uses torch.randn on CPU, then transfers to GPU.
            # An explicitly supplied generator selects its own device.
            draw_device = generator.device if generator is not None else torch.device("cpu")
            noise = torch.randn(shape, generator=generator, device=draw_device,
                                dtype=self.text_features_unnorm_mean.dtype)
        elif tuple(noise.shape) != shape:
            raise ValueError("noise must have shape [mc_samples, classes, feature_dimension]")
        noise = noise.to(self.text_features_unnorm_mean)
        std = torch.exp(self.text_features_unnorm_logstd)[:, None]
        samples = noise * std + self.text_features_unnorm_mean
        features = self._features(features)
        image_features = features / features.norm(dim=1, keepdim=True)
        text_features = samples / samples.norm(dim=-1, keepdim=True)
        # Retain the official multiplication order for float32 equivalence.
        return self.logit_scale * image_features @ text_features.permute(0, 2, 1)

    def training_loss(self, features, labels, *, epoch, total_epochs,
                      mc_samples=None, generator=None, noise=None):
        if total_epochs <= 0 or epoch < 0:
            raise ValueError("total_epochs must be positive and epoch nonnegative")
        samples = 3 if mc_samples is None else mc_samples
        logits = self._sample_logits(features, samples, generator=generator, noise=noise)
        labels = labels.to(device=logits.device, dtype=torch.long)
        ce = F.cross_entropy(logits.permute(1, 2, 0),
                             labels.unsqueeze(1).repeat(1, samples),
                             reduction="none").mean()
        kl_trace = self.clip_latent_dim * (
            self.text_features_unnorm_logstd.exp().pow(2) /
            self.prior_logstd.exp().pow(2)).sum()
        kl_diff_sq = torch.sum((self.text_features_unnorm_mean - self.prior_mean).pow(2) /
                               self.prior_logstd.exp().pow(2)[:, None])
        kl_logdet = self.clip_latent_dim * (
            self.prior_logstd.exp().pow(2).log() -
            self.text_features_unnorm_logstd.exp().pow(2).log()).sum()
        kl_weight = (epoch / total_epochs) / (1000 * self.num_classes * self.clip_latent_dim)
        regularizer = kl_weight * (kl_trace + kl_diff_sq + kl_logdet)
        return {"loss": ce + regularizer, "ce": ce, "regularizer": regularizer}

    def deterministic_proba(self, features):
        features = self._features(features)
        images = features / features.norm(dim=1, keepdim=True)
        means = self.text_features_unnorm_mean
        means = means / means.norm(dim=-1, keepdim=True)
        logits = self.logit_scale * images @ means.t()
        return logits.softmax(dim=1)

    def predictive_statistics(self, features, *, mc_samples=1000, generator=None, noise=None,
                              temperature=1.0):
        """Both aggregations and entropy scores from exactly the same draws.

        ``logit_mean`` preserves the released code. ``probability_mean`` is
        the Monte Carlo posterior-predictive averaging described in the paper.
        Neither changes fitting or requires an additional training run.
        """
        logits = self._sample_logits(features, mc_samples,
                                     generator=generator, noise=noise)
        if not __import__('math').isfinite(float(temperature)) or temperature <= 0:
            raise ValueError('temperature must be positive and finite')
        scaled_logits = logits / temperature
        probabilities = scaled_logits.softmax(dim=-1)
        mean_probability = probabilities.mean(dim=0)
        tiny = torch.finfo(probabilities.dtype).tiny
        expected_entropy = -(probabilities * probabilities.clamp_min(tiny).log()).sum(-1).mean(0)
        entropy = -(mean_probability * mean_probability.clamp_min(tiny).log()).sum(-1)
        return {"logit_mean": scaled_logits.mean(dim=0).softmax(dim=1),
                "probability_mean": mean_probability,
                "mean_probability_squared": probabilities.square().mean(0),
                "total_probability_variance": (probabilities.square().mean(0)-mean_probability.square()).sum(-1),
                "raw_mean_logits": logits.mean(0),
                "raw_energy_ID_high": logits.logsumexp(-1).mean(0),
                "expected_entropy": expected_entropy,
                "predictive_entropy": entropy,
                "mutual_information": entropy - expected_entropy}

    def predict_proba(self, features, *, mc_samples=1000, generator=None, noise=None,
                      aggregation="logit_mean"):
        if aggregation not in ("logit_mean", "probability_mean"):
            raise ValueError("BA aggregation must be logit_mean or probability_mean")
        logits = self._sample_logits(features, mc_samples,
                                     generator=generator, noise=noise)
        return (logits.mean(dim=0).softmax(dim=1) if aggregation == "logit_mean"
                else logits.softmax(dim=-1).mean(dim=0))
