"""Feature-only LP++ native solver from official commit f81054f995b060f8348d20e7306e15889b70c786.

Matched input recipe: expand every original/view row, then L2-normalize each
row. The full-batch CE therefore uses N*A observations. The source's alpha
gradient accumulation (including across its ten-epoch updates) is deliberate.
"""
import copy

import numpy as np
from scipy.linalg import eigh
import torch
from torch import nn
from torch.nn import functional as F


def _cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return copy.deepcopy(value)


CALTECH101_AT_MOST32_ORIGINAL_CLASS_COUNTS = (32, 32, 32, 28, 32, 21, 21, 24, 27, 23, 16, 32, 32, 22, 32, 32, 25, 22, 32, 24, 30, 31, 32, 24, 32, 32, 32, 25, 26, 28, 32, 26, 32, 32, 32, 32, 26, 32, 32, 32, 32, 22, 17, 17, 26, 32, 32, 21, 27, 32, 32, 16, 32, 32, 32, 30, 32, 32, 20, 32, 22, 20, 32, 16, 32, 28, 18, 20, 24, 19, 22, 26, 17, 28, 32, 30, 24, 20, 32, 20, 32, 28, 18, 32, 22, 32, 30, 32, 18, 32, 24, 32, 32, 32, 18, 30, 17, 28, 20, 30)


class LPPlusPlusAdapter(nn.Module):
    method_id = "LP++"
    has_separate_posterior = False
    uses_native_solver = True
    official_commit = "f81054f995b060f8348d20e7306e15889b70c786"
    profile_id = "LPPLUSPLUS_MATCHED_FULL_AUGMENTED_BANK_FP32_V1"

    def __init__(self, text_prototypes, logit_scale, **cfg):
        super().__init__()
        self.initialization_seed = int(cfg.pop("initialization_seed", cfg.pop("seed", 1)))
        reduction = cfg.pop("input_reduction", "full_augmented_bank_per_view_L2")
        gradient_policy = cfg.pop("alpha_gradient_policy", "official_accumulate_without_reset")
        if reduction != "full_augmented_bank_per_view_L2":
            raise ValueError("This profile requires the complete expanded augmentation bank")
        if gradient_policy != "official_accumulate_without_reset":
            raise ValueError("This profile preserves official alpha.grad accumulation")
        self.input_count_policy = cfg.pop("input_count_policy", "balanced_original_counts_v1")
        if self.input_count_policy not in ("balanced_original_counts_v1",
                                           "Caltech101_at_most32_exact_original_counts_v1",
                                           "Flowers102_at_most32_exact_original_counts_v1"):
            raise ValueError("Unknown LP++ input_count_policy")
        if cfg:
            raise TypeError("Unknown LP++ options: " + ", ".join(sorted(cfg)))
        base = torch.as_tensor(text_prototypes).detach().clone()
        if base.ndim != 2 or base.dtype != torch.float32 or min(base.shape) < 1:
            raise ValueError("text_prototypes must be nonempty float32 [C,d]")
        if not torch.isfinite(base).all() or (base.norm(dim=-1) == 0).any():
            raise ValueError("Text prototypes must be finite and nonzero")
        scale = torch.as_tensor(logit_scale, device=base.device, dtype=base.dtype).detach().clone()
        if scale.numel() != 1 or not torch.isfinite(scale).all() or scale.item() <= 0:
            raise ValueError("logit_scale must be an already exponentiated positive scalar")
        self.num_classes, self.clip_latent_dim = base.shape
        self.register_buffer("base_text_features", base)
        self.register_buffer("clip_logit_scale_metadata_only", scale.reshape(()))
        self.register_buffer("text_weights", (base / base.norm(dim=-1, keepdim=True)).t().contiguous())
        self.register_buffer("lr_alpha", torch.tensor(0.0, device=base.device))
        self.register_buffer("original_class_counts", torch.zeros(self.num_classes, dtype=torch.long,
                                                                   device=base.device))
        self.register_buffer("_bank_initialized", torch.tensor(False, device=base.device))
        # Match nn.Linear's default weight/bias initialization on CPU, but isolate
        # its random stream from shared augmentation and batch plans.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.initialization_seed)
            classifier = nn.Linear(self.clip_latent_dim, self.num_classes, bias=True)
        self.classifier = classifier.to(base)
        self.alpha_vec = nn.Parameter(torch.zeros(1, self.num_classes, device=base.device))
        self.register_buffer("_train_features", None, persistent=False)
        self.register_buffer("_train_labels", None, persistent=False)
        self._optimizer = None
        self.lr_w = None
        self.epochs_completed = 0
        self.input_info = None
        self.last_step_info = None

    def _features(self, features):
        x = torch.as_tensor(features, device=self.base_text_features.device, dtype=torch.float32)
        if x.ndim != 2 or x.shape[1] != self.clip_latent_dim or not len(x):
            raise ValueError("features must be nonempty [B,d]")
        if not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
            raise ValueError("features must be finite and nonzero")
        return x / x.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def initialize_bank(self, features, labels):
        if bool(self._bank_initialized):
            raise RuntimeError("LP++ bank initialization may only occur once")
        raw = torch.as_tensor(features, device=self.base_text_features.device, dtype=torch.float32)
        if raw.ndim != 3 or raw.shape[2] != self.clip_latent_dim or min(raw.shape) < 1:
            raise ValueError("initialize_bank needs raw [original, augmentation, dimension]")
        original_n, views, dimension = raw.shape
        y = torch.as_tensor(labels, device=raw.device)
        if y.ndim != 1 or y.shape[0] != original_n or y.dtype != torch.int64:
            raise ValueError("labels must be int64 [original]")
        if y.min() < 0 or y.max() >= self.num_classes:
            raise ValueError("labels outside the class space")
        counts = torch.bincount(y, minlength=self.num_classes)
        if (counts == 0).any():
            raise ValueError("The matched LP++ profile requires balanced original shot counts")
        if self.input_count_policy == "balanced_original_counts_v1":
            if not torch.equal(counts, counts[0].expand_as(counts)):
                raise ValueError("The matched LP++ profile requires balanced original shot counts")
        elif self.input_count_policy == 'Flowers102_at_most32_exact_original_counts_v1':
            from ..flowers_exact_input import FLOWERS_AT_MOST32_COUNTS
            expected=torch.tensor(FLOWERS_AT_MOST32_COUNTS,dtype=counts.dtype,device=counts.device)
            if (self.num_classes!=102 or original_n!=2908 or views!=20
                    or counts.shape!=expected.shape or not torch.equal(counts,expected)):
                raise ValueError('Flowers102 policy requires exact 102-class/2908-original/20-view counts')
        else:
            # This is an explicit, dataset-specific input-domain extension only.
            # The frozen support labels/counts are still checked against the bank.
            expected = torch.tensor(CALTECH101_AT_MOST32_ORIGINAL_CLASS_COUNTS,
                                    dtype=counts.dtype, device=counts.device)
            if (self.num_classes != 100 or original_n != 2710 or views != 20
                    or counts.shape != expected.shape or not torch.equal(counts, expected)):
                raise ValueError("Caltech101 at-most32 policy requires its exact frozen100-class/2710-original/20-view count vector")
        x = self._features(raw.reshape(original_n * views, dimension)).detach()
        expanded_y = y.repeat_interleave(views)
        original_shot = int(counts[0])
        effective_shot = original_shot * views
        # Official get_one_hot allocates float16. Its 0/1 values are kept but
        # represented in float32 for the common FP32 bmm input contract.
        one_hot = F.one_hot(expanded_y, num_classes=self.num_classes).to(x.dtype).unsqueeze(0)
        # The official 'centroids' are SUMS, not means (division is commented out).
        centroids = one_hot.transpose(1, 2).bmm(x.unsqueeze(0))[0]
        self.classifier.weight.copy_(centroids)
        gram = (x.t() @ x).cpu().numpy()
        eigenvalues, _ = eigh(gram)
        largest = max(eigenvalues)
        if not np.isfinite(largest) or largest <= 0:
            raise ValueError("Feature Gram matrix must have a positive finite leading eigenvalue")
        self.lr_w = float((4 * x.shape[0]) / largest)
        ft_t = x @ self.text_weights
        max_sum = max(torch.sum(torch.pow(ft_t, 2), dim=0))
        if not torch.isfinite(max_sum) or max_sum <= 0:
            raise ValueError("Text-feature step-size denominator must be positive")
        self.lr_alpha.copy_(x.shape[0] / (max_sum * 4))
        class_text_centroids = (one_hot * ft_t.unsqueeze(0) /
                                one_hot.sum(-2, keepdim=True)).sum(1)[0]
        alpha_tilde = class_text_centroids.double() * effective_shot
        alpha_init = (250 / effective_shot * alpha_tilde).mean()
        self.alpha_vec.copy_(alpha_init * torch.ones_like(self.alpha_vec))
        self.alpha_vec.grad = None
        self._train_features, self._train_labels = x, expanded_y
        self.original_class_counts.copy_(counts)
        self.input_info = {"input_reduction": "full_augmented_bank_per_view_L2",
                           "original_images": original_n, "augmentation_views": views,
                           "observations_per_native_epoch": len(x),
                           "original_shot": original_shot, "effective_shot": effective_shot,
                           "classes_explicit": self.num_classes, "dimension": dimension,
                           "centroid_initialization": "sum_per_class_not_mean",
                           "one_hot_mask_dtype": "float32_compatibility_from_official_float16"}
        if self.input_count_policy in ('Caltech101_at_most32_exact_original_counts_v1','Flowers102_at_most32_exact_original_counts_v1'):
            # The scalar shots cancels algebraically in the unchanged original
            # alpha expression. It is a formula reference, not each class's count.
            self.input_info.update(input_count_policy=self.input_count_policy,
                original_shot=None, effective_shot=None, requested_shot=32,
                actual_original_class_counts=[int(value) for value in counts.cpu().tolist()],
                actual_augmented_class_counts=[int(value)*views for value in counts.cpu().tolist()],
                alpha_formula_reference_original_shot=original_shot,
                alpha_formula_reference_effective_shot=effective_shot,
                input_domain_extension_not_historical_balanced_reproduction=True)
        self._optimizer = torch.optim.SGD(self.classifier.parameters(), self.lr_w, momentum=0.9)
        self.epochs_completed = 0
        self._bank_initialized.fill_(True)
        return self

    def initialize_support(self, features, labels):
        if features.ndim != 3:
            raise ValueError("LP++ needs initialize_bank([N,A,d], labels); do not pass a flat bank")
        return self.initialize_bank(features, labels)

    @property
    def optimizer(self):
        """Classifier-only native SGD; alpha uses the separate official update."""
        return self._optimizer

    def _logits_normalized(self, normalized_features):
        vision_logits = self.classifier(normalized_features)
        text_logits = normalized_features @ self.text_weights
        # No CLIP logit_scale multiplier appears in the official LP++ solver.
        ones = torch.ones(len(normalized_features), 1, device=normalized_features.device,
                          dtype=normalized_features.dtype)
        return vision_logits + ones @ self.alpha_vec * text_logits

    def forward(self, features):
        if not bool(self._bank_initialized):
            raise RuntimeError("initialize_bank must precede LP++ prediction")
        return self._logits_normalized(self._features(features))

    def native_step(self, *, epoch, total_epochs):
        if self._optimizer is None or self._train_features is None:
            raise RuntimeError("initialize_bank must precede native_step")
        if not isinstance(epoch, int) or epoch != self.epochs_completed:
            raise ValueError("epoch must be the next zero-based native solver epoch")
        if total_epochs < 1 or epoch >= total_epochs:
            raise ValueError("Invalid total_epochs/epoch")
        if epoch > 0 and self.alpha_vec.grad is None:
            raise RuntimeError("Official cumulative alpha gradient was cleared outside native_step")
        self.classifier.train()
        logits = self._logits_normalized(self._train_features)
        loss = F.cross_entropy(logits, self._train_labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite LP++ native loss")
        # Intentionally only clears classifier gradients, as the original code.
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
        alpha_updated = (epoch + 1) % 10 == 0
        if alpha_updated:
            with torch.no_grad():
                self.alpha_vec.sub_(self.lr_alpha * self.alpha_vec.grad)
        self.epochs_completed += 1
        self.classifier.eval()
        self.last_step_info = {"epoch_zero_based": epoch, "alpha_updated": alpha_updated,
                               "alpha_grad_is_cumulative_and_not_reset": True,
                               "observations": len(self._train_features), "lr_w": self.lr_w,
                               "lr_alpha": float(self.lr_alpha)}
        detached = loss.detach()
        return {"loss": detached, "ce": detached, "regularizer": detached.new_zeros(()),
                "image_rows": len(self._train_features),
                "original_images": self.input_info["original_images"],
                "alpha_updated": alpha_updated}

    def training_loss(self, *args, **kwargs):
        raise RuntimeError("LP++ owns its solver: call native_step; do not apply the common SGD")

    def deterministic_proba(self, features):
        return self(features).softmax(dim=-1)

    def predict_proba(self, features, *, mc_samples=1000, generator=None, noise=None):
        return self.deterministic_proba(features)

    def get_solver_state(self):
        if self._optimizer is None:
            raise RuntimeError("LP++ solver is not initialized")
        return {"schema": "LPPLUSPLUS_NATIVE_SOLVER_V1", "profile_id": self.profile_id,
                "optimizer": _cpu_state(self._optimizer.state_dict()),
                "alpha_grad": None if self.alpha_vec.grad is None else _cpu_state(self.alpha_vec.grad),
                "epochs_completed": self.epochs_completed, "lr_w": self.lr_w,
                "lr_alpha": _cpu_state(self.lr_alpha), "input_info": dict(self.input_info),
                "initialization_seed": self.initialization_seed}

    def load_solver_state(self, state):
        if self._optimizer is None or self._train_features is None:
            raise RuntimeError("Initialize the identical bank, then load model and solver state")
        if state["schema"] != "LPPLUSPLUS_NATIVE_SOLVER_V1" or state["profile_id"] != self.profile_id:
            raise ValueError("LP++ solver profile mismatch")
        if state["input_info"] != self.input_info:
            raise ValueError("LP++ solver state has incompatible bank dimensions/counts")
        self._optimizer.load_state_dict(state["optimizer"])
        self.lr_w = float(state["lr_w"])
        self.lr_alpha.copy_(state["lr_alpha"].to(self.lr_alpha))
        gradient = state["alpha_grad"]
        self.alpha_vec.grad = None if gradient is None else gradient.to(self.alpha_vec).detach().clone()
        self.epochs_completed = int(state["epochs_completed"])
        if self.epochs_completed > 0 and self.alpha_vec.grad is None:
            raise ValueError("Checkpoint lacks the official accumulated alpha gradient")
        return self
