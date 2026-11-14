import os
import time
import os.path as osp
import datetime
import copy
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import numpy as np
import sys
import pandas as pd

sys.path.insert(0, "/root/autodl-tmp/Dasslpytorch")

from dassl.engine import TRAINER_REGISTRY, SimpleTrainer
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint, AverageMeter, MetricMeter
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from datasets.imagenet_templates import IMAGENET_TEMPLATES, IMAGENET_TEMPLATES_SELECT

# ==================== OOD Dataset Import (Only Used in OOD Mode) ====================
from datasets.cifar10 import Cifar10
from datasets.dtdood import Dtdood
from datasets.imagenet_ood import Imagenetood
from datasets.iNaturallist import iNaturalistood
from datasets.Isun import Isunood
from datasets.oxflowersood import Oxflowersood
from datasets.sunood import Sunood

import math

# ==================== Global GPU Optimization Configuration ====================
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.allow_tf32 = True

# ==================== Debug Mode Configuration ====================
DEBUG_MODE = False
DEBUG_TRAIN_BATCHES = 1
DEBUG_TRAIN_SAMPLES = 200
DEBUG_TEST_SAMPLES = 20
DEBUG_N_SAMPLES = 10

_tokenizer = _Tokenizer()


def print_gpu_memory(note=""):
    """GPU memory monitoring"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024 ** 2
        reserved = torch.cuda.memory_reserved() / 1024 ** 2
        max_allocated = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"[GPU MEM {note}] - Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB | Max Allocated: {max_allocated:.2f} MB")
    else:
        print(f"[GPU MEM {note}] - CUDA not available")


def get_temperature(shot, seed, default_T=1.0):
    """Get the corresponding temperature parameter based on shot and seed"""
    T_mapping = {
        (1, 1): 1, (1, 2): 0.95, (1, 3): 0.95,
        (2, 1): 0.95, (2, 2): 0.95, (2, 3): 0.95,
        (4, 1): 0.95, (4, 2): 0.95, (4, 3): 0.95,
        (8, 1): 0.95, (8, 2): 0.95, (8, 3): 0.95,
        (16, 1): 0.95, (16, 2): 0.95, (16, 3): 0.95,
        (32, 1): 0.95, (32, 2): 0.95, (32, 3): 0.95
    }
    return T_mapping.get((shot, seed), default_T)


CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "{} texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}.",
    "Cifar10": "a photo of a {}.",
}


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())
    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


def _get_base_text_features(cfg, classnames, clip_model, text_encoder, pretrained_projection=None):
    device = next(text_encoder.parameters()).device
    if clip_model.dtype == torch.float16:
        text_encoder = text_encoder.cuda()

        if pretrained_projection is not None:
            pretrained_text_projection = torch.load(pretrained_projection)
            state_dict = text_encoder.state_dict()
            state_dict['text_projection'] = pretrained_text_projection['state_dict']['weight'].t()
            text_encoder.load_state_dict(state_dict)
            print(">> Pretrained text encoder loaded!")

    dataset = cfg.DATASET.NAME

    if dataset == "ImageNet":
        TEMPLATES = IMAGENET_TEMPLATES_SELECT
    else:
        TEMPLATES = []
    TEMPLATES += [CUSTOM_TEMPLATES[dataset]]

    with torch.no_grad():
        text_embeddings = []
        for text in classnames:
            tokens = clip.tokenize([template.format(text) for template in TEMPLATES])
            embeddings = clip_model.token_embedding(tokens).type(clip_model.dtype)
            prototype = text_encoder(embeddings.cuda(), tokens.cuda())
            text_embeddings.append(prototype)

    text_embeddings = torch.stack(text_embeddings)
    text_embeddings_avg = text_embeddings.mean(1)

    return text_embeddings_avg, text_embeddings


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.image_encoder = clip_model.visual
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        text_encoder = TextEncoder(clip_model)

        if cfg.TRAINER.BayesADAPTER.ENHANCED_BASE == "none":
            print(">> Use regular base!")
            base_text_features, text_embeddings_all = _get_base_text_features(cfg, classnames, clip_model, text_encoder)
        else:
            print(">> Use enhanced base!")
            base_text_features, text_embeddings_all = _get_base_text_features(
                cfg, classnames, clip_model, text_encoder, cfg.TRAINER.TaskRes.ENHANCED_BASE)

        self.text_embeddings_all = text_embeddings_all
        self.adapter = AdapterMethod(cfg, clip_model, base_text_features)
        self.to(clip_model.visual.conv1.weight.device)

    def forward(self, image, return_features=False):
        try:
            image_features = self.image_encoder(image.type(self.dtype))
        except:
            image_features = self.image_encoder(image.float())

        if "TR" in self.adapter.initialization:
            logits = self.forward_task_residual(image_features)
        elif "ClipA" in self.adapter.initialization:
            logits = self.forward_clipadapter(image_features)
        elif "TipA" in self.adapter.initialization:
            logits = self.forward_tipadapter(image_features)
        else:
            logits = self.forward_bays(image_features)

        if return_features:
            return logits, image_features
        else:
            return logits

    def forward_features(self, features):
        if "TR" in self.adapter.initialization:
            logits = self.forward_task_residual(features)
        elif "ClipA" in self.adapter.initialization:
            logits = self.forward_clipadapter(features)
        elif "TipA" in self.adapter.initialization:
            logits = self.forward_tipadapter(features)
        else:
            logits = self.forward_bays(features)
        return logits

    def forward_lp(self, features):
        prototypes = self.adapter()
        image_features_norm = features / features.norm(dim=-1, keepdim=True)
        prototypes_norm = prototypes / prototypes.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp()
        logits = image_features_norm @ prototypes_norm.t() * logit_scale
        return logits

    def forward_bays(self, features):
        prototypes = self.adapter(n_samples=3)
        image_features_norm = features / features.norm(dim=-1, keepdim=True)
        prototypes_norm = (prototypes / prototypes.norm(dim=-1, keepdim=True)).to(image_features_norm.device)
        logit_scale = self.logit_scale.exp().to(image_features_norm.device)
        all_logits = torch.einsum('bd,scd->bsc', image_features_norm, prototypes_norm) * logit_scale
        logits_mean = all_logits.mean(dim=1)
        return logits_mean

    def forward_task_residual(self, features):
        prototypes = self.adapter()
        prototypes = self.adapter.base_text_features + self.adapter.alpha * prototypes
        image_features_norm = features / features.norm(dim=-1, keepdim=True)
        prototypes_norm = prototypes / prototypes.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp()
        logits = image_features_norm @ prototypes_norm.t() * logit_scale
        return logits

    def forward_clipadapter(self, features):
        prototypes = self.adapter()
        x = self.adapter.mlp(features)
        features = self.adapter.ratio * x + (1 - self.adapter.ratio) * features
        image_features_norm = features / features.norm(dim=-1, keepdim=True)
        prototypes_norm = prototypes / prototypes.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp()
        logits = image_features_norm @ prototypes_norm.t() * logit_scale
        return logits

    def forward_tipadapter(self, features):
        prototypes = self.adapter()
        image_features_norm = features / features.norm(dim=-1, keepdim=True)
        prototypes_norm = prototypes / prototypes.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp()
        logits = image_features_norm @ prototypes_norm.t() * logit_scale

        if self.adapter.cache_keys is not None:
            cache_keys = self.adapter.cache_keys / self.adapter.cache_keys.norm(dim=-1, keepdim=True)
            affinity = features @ cache_keys.t().cuda().to(torch.float)
            cache_logits = torch.exp(((-1) * (self.adapter.beta - self.adapter.beta * affinity))) @ self.adapter.cache_values.cuda().to(torch.float)
            logits += self.adapter.alpha * cache_logits
        return logits


class AdapterMethod(nn.Module):
    def __init__(self, cfg, clip_model, base_text_features):
        super().__init__()
        self.device = clip_model.dtype
        self.logit_scale = clip_model.logit_scale
        self.initialization = cfg.TRAINER.BayesADAPTER.INIT
        self.apply_constraint = cfg.TRAINER.BayesADAPTER.CONSTRAINT
        self.distance = cfg.TRAINER.BayesADAPTER.CONSTRAINT if hasattr(cfg.TRAINER.BayesADAPTER, 'CONSTRAINT') else "KL"
        self.register_buffer("base_text_features", base_text_features)
        self.alpha_constraint = torch.zeros((base_text_features.shape[0])).to(self.device)
        self.base_text_features = base_text_features
        
        # ========== Read hyperparameters from cfg, support configuration override ==========
        self.augmentations = cfg.TRAINER.BayesADAPTER.get('AUGMENTATIONS', True)
        self.epochs_augmentation = cfg.TRAINER.BayesADAPTER.get('EPOCHS_AUGMENTATION', 20)
        if DEBUG_MODE:
            self.epochs_augmentation = 1
            
        self.kl_weight = cfg.TRAINER.BayesADAPTER.get('KL_WEIGHT_INIT', 0.0)
        self.anneal_start_epoch = cfg.TRAINER.BayesADAPTER.get('ANNEAL_START_EPOCH', 20)
        self.total_epochs = cfg.TRAINER.BayesADAPTER.get('TOTAL_EPOCHS', 300)
        self.anneal_rate = 1.0 / (self.total_epochs - self.anneal_start_epoch) if self.total_epochs > self.anneal_start_epoch else 0.0
        self.n_samples = cfg.TRAINER.BayesADAPTER.get('N_SAMPLES', DEBUG_N_SAMPLES if DEBUG_MODE else 50)
        
        # 贝叶斯特定参数
        self.prior_sigma_init = cfg.TRAINER.BayesADAPTER.get('PRIOR_SIGMA_INIT', 0.01)
        self.posterior_sigma_init = cfg.TRAINER.BayesADAPTER.get('POSTERIOR_SIGMA_INIT', 0.01)
        
        print(f"[BayesADAPTER Config] epochs_augmentation={self.epochs_augmentation}, "
              f"kl_weight_init={self.kl_weight}, anneal_start={self.anneal_start_epoch}, "
              f"total_epochs={self.total_epochs}, n_samples={self.n_samples}")

        if self.initialization == "RANDOM":
            print("Using RANDOM initialization in Linear Probing", end="\n")
            self.prototypes = nn.Parameter(torch.nn.init.kaiming_normal_(torch.empty(base_text_features.shape)))
        elif "ZS" in self.initialization:
            print("Using Zero-Shot initialization in Linear Probing", end="\n")
            self.prototypes = nn.Parameter(base_text_features.clone())
        elif "TR" in self.initialization:
            print("Using Task_residual approach for Linear Probing", end="\n")
            self.init_TR(alpha=cfg.TRAINER.BayesADAPTER.get('TR_ALPHA', 0.5))
        elif "ClipA" in self.initialization:
            self.init_clipA(ratio=cfg.TRAINER.BayesADAPTER.get('CLIPA_RATIO', 0.2))
        elif "TipA" in self.initialization:
            self.init_tipA(beta=cfg.TRAINER.BayesADAPTER.get('TIP_BETA', 1.0),
                          alpha=cfg.TRAINER.BayesADAPTER.get('TIP_ALPHA', 1.0))
        elif "CrossModal" in self.initialization:
            print("Using CrossModal for Linear Probing", end="\n")
            self.init_MultiModal()
        elif "GAUSSIAN_PER_CLASS" in self.initialization:
            print("Using per-class Gaussian initialization")
            self.init_gaussian_per_class()
        else:
            print("Initialization for Linear Probing not implemented")
            assert False

        if self.apply_constraint != "none":
            print("Applying constraint to the logistic regression weights: " + str(self.distance))

    def init_gaussian_per_class(self):
        # Variational distribution initialization
        n_classes, feat_dim = self.base_text_features.shape
        self.variational_mu = nn.Parameter(self.base_text_features.clone())
        self.variational_log_sigma = nn.Parameter(
            torch.full((n_classes, feat_dim), math.log(self.posterior_sigma_init))
        )
        # Prior parameters (fixed)
        self.register_buffer("prior_mu", self.base_text_features.clone().to('cuda:0'))
        self.register_buffer("prior_sigma", 
            torch.full((n_classes, feat_dim), self.prior_sigma_init).to('cuda:0'))
    def kl_divergence(self):
        posterior_sigma = torch.exp(self.variational_log_sigma) + 1e-8
        prior_sigma = self.prior_sigma.to(self.variational_mu.device) + 1e-8
        prior_mu = self.prior_mu.to(self.variational_mu.device)
        kl_per_dim = (
            (posterior_sigma ** 2 + (self.variational_mu - prior_mu) ** 2) / (2 * prior_sigma ** 2)
            - 0.5
            - torch.log(posterior_sigma) + torch.log(prior_sigma)
        )
        kl = kl_per_dim.sum()
        return torch.clamp(kl, max=1e4)

    def init_MultiModal(self):
        print("Using Zero-Shot initialization in Linear Probing", end="\n")
        self.prototypes = nn.Parameter(self.base_text_features.clone())

    def init_TR(self, alpha=0.5):
        print("Using TaskRes-Adapter", end="\n")
        self.alpha = alpha
        self.grid_search_param = {"lr": [1e-1, 1e-2, 1e-3],
                                  "alpha": list(np.arange(0.2, 1.2, 0.2))}
        self.prototypes = nn.Parameter(torch.zeros_like(self.base_text_features.clone()))

    def init_clipA(self, ratio=0.2):
        print("Using CLIP-Adapter", end="\n")
        self.grid_search_param = {"lr": [1e-1, 1e-2, 1e-3],
                                  "ratio": list(np.arange(0.2, 1, 0.2))}
        self.ratio = ratio
        self.prototypes = nn.Parameter(self.base_text_features.clone())
        self.prototypes.requires_grad = False
        self.mlp = nn.Sequential(
            nn.Linear(self.base_text_features.shape[-1], self.base_text_features.shape[-1] // 4, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(self.base_text_features.shape[-1] // 4, self.base_text_features.shape[-1], bias=False),
            nn.ReLU(inplace=True)
        ).to(self.device)

    def init_tipA(self, beta=1, alpha=1):
        if "-f-" in self.initialization:
            self.grid_search_param = {"lr": [1e-1, 1e-2],
                                      "alpha": list(np.arange(1, 50, 50/10)),
                                      "beta": list(np.arange(1, 28, 28/10))}
        else:
            self.grid_search_param = {"alpha": list(np.arange(1, 50, 50/20)),
                                      "beta": list(np.arange(1, 28, 28/20))}
        print("Using Tip-Adapter")
        self.beta = beta
        self.alpha = alpha
        self.prototypes = nn.Parameter(self.base_text_features.clone())
        self.prototypes.requires_grad = False
        self.cache_keys = None
        self.cache_values = None

    def init_tipadapter(self, features_train, labels_train):
        self.cache_keys = nn.Parameter(features_train.clone(), device=self.device)
        self.cache_keys.requires_grad = True
        self.cache_values = nn.Parameter(torch.nn.functional.one_hot(labels_train).clone().to(torch.float32).to(self.device))
        self.cache_values.requires_grad = False

    def zero_shot_constraint(self):
        if "l2" in self.apply_constraint:
            disimilitude = (self.prototypes - self.base_text_features.clone()).pow(2).sum(-1)
        elif "cosine" in self.apply_constraint:
            disimilitude = (1 - torch.nn.functional.cosine_similarity(self.prototypes, self.base_text_features.clone()))
        else:
            print("Dissimilitude metric for constraint not implemented")
            assert False
        return torch.mean(self.alpha_constraint * disimilitude)

    def init_lagrangian_multipliers(self, labels_ds, logits_ds):
        if "balanced" in self.apply_constraint:
            performance = torch.ones(logits_ds.shape[-1]).to(torch.float)
        else:
            with torch.no_grad():
                labels_one_hot = torch.nn.functional.one_hot(labels_ds)
                performance = torch.diag(torch.softmax(logits_ds, -1).t() @ labels_one_hot.to(torch.float32)) / \
                              labels_one_hot.sum(0)
                if "corrected" in self.apply_constraint:
                    performance *= (logits_ds.shape[-1] / torch.sum(performance).item())
                if "constant" in self.apply_constraint:
                    performance = torch.ones(logits_ds.shape[-1]).to(torch.float) * torch.mean(performance).item()
        self.alpha_constraint = torch.clone(performance).to(self.device)
        self.penalty_parameter = torch.zeros_like(self.alpha_constraint).to(self.device)

    def outer_step(self):
        def phr(h, lambd, rho):
            x = lambd + rho * h
            y_sup = 1 / (2 * rho) * (x ** 2 - lambd ** 2)
            y_inf = - 1 / (2 * rho) * (lambd ** 2)
            grad_y_sup = x
            grad_y_inf = torch.zeros_like(h)
            sup = x >= 0
            return (torch.where(sup, y_sup, y_inf), torch.where(sup, grad_y_sup, grad_y_inf))

        print("Outer step on Augmented Lagrangian Multiplier")
        disimilitude = (self.prototypes - self.base_text_features.clone()).pow(2).sum(-1)
        phr_value, phr_grad = phr(disimilitude, self.alpha_constraint, self.penalty_parameter)
        self.alpha_constraint = phr_grad.detach().clone()
        self.penalty_parameter = disimilitude.detach().clone()
        print("New lagrangian multipliers:")
        print(self.alpha_constraint[0:5].detach().cpu().numpy())

    def forward(self, n_samples=1):
        if "GAUSSIAN_PER_CLASS" in self.initialization:
            epsilon = torch.randn(
                (n_samples, *self.variational_log_sigma.shape),
                device=self.variational_mu.device
            )
            sigma = torch.exp(self.variational_log_sigma)
            return self.variational_mu.unsqueeze(0) + epsilon * sigma.unsqueeze(0)
        else:
            return self.prototypes.unsqueeze(0).expand(n_samples, -1, -1)


def _compute_adaptive_ece(confidences, predictions, labels, n_bins=10,
                           save_csv_path=None, T=1.0,
                           confidence_thresholds=(0.8, 0.85, 0.9, 0.95, 0.99),
                           strict_above=True):
    """Compute ECE and AECE metrics"""
    confidences = confidences.detach().cpu().numpy() if hasattr(confidences, "detach") else np.asarray(confidences)
    predictions = predictions.detach().cpu().numpy() if hasattr(predictions, "detach") else np.asarray(predictions)
    labels = labels.detach().cpu().numpy() if hasattr(labels, "detach") else np.asarray(labels)

    confidences = np.asarray(confidences).astype(np.float64)
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)

    total_samples = len(confidences)
    if total_samples == 0:
        raise ValueError("Empty inputs")

    try:
        num_classes = int(labels.max()) + 1
    except Exception:
        num_classes = len(np.unique(labels))

    overall_acc = float(np.mean(predictions == labels))
    overall_conf = float(np.mean(confidences))
    overall_conf_min = float(np.min(confidences))
    overall_conf_max = float(np.max(confidences))

    # AECE
    sorted_indices = np.argsort(confidences)
    conf_sorted = confidences[sorted_indices]
    pred_sorted = predictions[sorted_indices]
    label_sorted = labels[sorted_indices]

    total = len(conf_sorted)
    bin_size = total // n_bins if n_bins > 0 else total
    aece_conf_stats = []

    for i in range(n_bins):
        start = i * bin_size
        end = total if i == n_bins - 1 else (i + 1) * bin_size
        if end <= start:
            continue
        bin_conf = conf_sorted[start:end]
        bin_pred = pred_sorted[start:end]
        bin_label = label_sorted[start:end]
        acc = float(np.mean(bin_pred == bin_label))
        conf = float(np.mean(bin_conf))
        gap = abs(acc - conf)
        aece_conf_stats.append([i+1, len(bin_conf), float(bin_conf.min()), float(bin_conf.max()), acc, conf, gap])

    aece = float(np.mean([x[-1] for x in aece_conf_stats])) if aece_conf_stats else 0.0

    # ECE
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    ece_conf_stats = []

    for i in range(n_bins):
        low, high = float(bin_edges[i]), float(bin_edges[i+1])
        in_bin = (confidences >= low) & (confidences < high)
        if i == n_bins - 1:
            in_bin = (confidences >= low) & (confidences <= high)
        if not np.any(in_bin):
            continue
        bin_conf = confidences[in_bin]
        bin_pred = predictions[in_bin]
        bin_label = labels[in_bin]
        acc = float(np.mean(bin_pred == bin_label))
        conf = float(np.mean(bin_conf))
        gap = abs(acc - conf)
        ece += gap * (len(bin_conf) / total_samples)
        ece_conf_stats.append([i+1, int(len(bin_conf)), low, high, float(bin_conf.min()), float(bin_conf.max()), acc, conf, gap])

    if save_csv_path is not None:
        aece_conf_df = pd.DataFrame(aece_conf_stats, columns=["Bin", "Count", "Conf Min", "Conf Max", "Acc", "Conf", "|Gap|"])
        aece_conf_df["T"] = T
        aece_conf_df.to_csv(save_csv_path.replace(".csv", "_aece_conf.csv"), index=False)

        ece_conf_df = pd.DataFrame(ece_conf_stats, columns=["Bin", "Count", "Low", "High", "Conf Min", "Conf Max", "Acc", "Conf", "|Gap|"])
        ece_conf_df["T"] = T
        ece_conf_df.to_csv(save_csv_path.replace(".csv", "_ece_conf.csv"), index=False)

        rows = []
        for tau in confidence_thresholds:
            tau = float(tau)
            sel = confidences > tau if strict_above else confidences >= tau
            n_sel = int(sel.sum())
            if n_sel == 0:
                rows.append({"threshold": tau, "n_selected": 0, "subset_acc": np.nan, "reliable": False,
                             "sample_cov_pct": 0.0, "n_classes_covered": 0, "class_cov_pct": np.nan})
                continue
            subset_acc = float(np.mean(predictions[sel] == labels[sel]))
            reliable = (subset_acc >= tau)
            if not reliable:
                rows.append({"threshold": tau, "n_selected": n_sel, "subset_acc": subset_acc, "reliable": False,
                             "sample_cov_pct": np.nan, "n_classes_covered": np.nan, "class_cov_pct": np.nan})
                continue
            sample_cov_pct = (n_sel / total_samples) * 100.0
            n_classes_covered = int(len(np.unique(labels[sel])))
            class_cov_pct = (n_classes_covered / num_classes) * 100.0 if num_classes > 0 else 0.0
            rows.append({"threshold": tau, "n_selected": n_sel, "subset_acc": subset_acc, "reliable": True,
                         "sample_cov_pct": sample_cov_pct, "n_classes_covered": n_classes_covered, "class_cov_pct": class_cov_pct})

        table23_df = pd.DataFrame(rows)
        table23_df["num_classes"] = num_classes
        table23_df["total_samples"] = total_samples
        table23_df["T"] = float(T)
        table23_df.to_csv(save_csv_path.replace(".csv", "_table2_table3.csv"), index=False)
        print(f"[Saved calibration CSVs | T={T}]")

    return ece, aece, overall_acc


class TrainerXCostume(SimpleTrainer):
    """A base trainer using labeled data only."""

    def run_epoch(self):
        self.set_model_mode("eval")

        losses = MetricMeter()
        batch_time = AverageMeter()
        data_time = AverageMeter()

        if DEBUG_MODE:
            self.num_batches = DEBUG_TRAIN_BATCHES
            print(f"\nDebug mode: Training only {DEBUG_TRAIN_BATCHES} batches")
        else:
            self.num_batches = len(self.train_loader_x)
        
        self.batch_size = self.train_loader_x.batch_size

        features = self.features_train.clone().cpu().numpy()
        labels = self.labels_train.clone()

        if "CrossModal" in self.model.adapter.initialization:
            idx = np.random.choice(list(np.arange(0, features.shape[0])), features.shape[0] // 2)
            features = features[idx, :]
            labels = labels[idx]

        idx = np.random.rand(features.shape[0]).argsort(axis=0)
        features = features[idx, :]
        labels = labels[idx]

        end = time.time()
        for self.batch_idx in range(self.num_batches):
            batch_init = self.batch_idx * self.batch_size
            batch_end = (self.batch_idx + 1) * self.batch_size

            data_time.update(time.time() - end)
            loss_summary = self.forward_backward(features[batch_init:batch_end],
                                                 labels[batch_init:batch_end])
            batch_time.update(time.time() - end)
            losses.update(loss_summary)

            meet_freq = (self.batch_idx + 1) % self.cfg.TRAIN.PRINT_FREQ == 0
            only_few_batches = self.num_batches < self.cfg.TRAIN.PRINT_FREQ
            if meet_freq or only_few_batches:
                nb_remain = 0
                nb_remain += self.num_batches - self.batch_idx - 1
                nb_remain += (self.max_epoch - self.epoch - 1) * self.num_batches
                eta_seconds = batch_time.avg * nb_remain
                eta = str(datetime.timedelta(seconds=int(eta_seconds)))

                info = []
                info += [f"epoch [{self.epoch + 1}/{self.max_epoch}]"]
                info += [f"batch [{self.batch_idx + 1}/{self.num_batches}]"]
                info += [f"{losses}"]
                info += [f"eta {eta}"]
                print(" ".join(info))

            n_iter = self.epoch * self.num_batches + self.batch_idx
            for name, meter in losses.meters.items():
                self.write_scalar("train/" + name, meter.avg, n_iter)
            self.write_scalar("train/lr", self.get_current_lr(), n_iter)

            end = time.time()

            if DEBUG_MODE and self.batch_idx + 1 >= DEBUG_TRAIN_BATCHES:
                print(
                    f"\nDebug mode: Completed {DEBUG_TRAIN_BATCHES} training batches, prematurely terminating training loop")
                break
                
        return loss_summary


@TRAINER_REGISTRY.register()
class BayesADAPTER(TrainerXCostume):
    """General Adapter with OOD testing support"""
    
    def check_cfg(self, cfg):
        assert cfg.TRAINER.BayesADAPTER.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.BayesADAPTER.PREC == "fp32" or cfg.TRAINER.BayesADAPTER.PREC == "amp":
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")
        for name, param in self.model.named_parameters():
            if "adapter" not in name:
                param.requires_grad_(False)
            else:
                print(name)

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.adapter, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.model = self.model.float()
        
        self.optim = build_optimizer(self.model.adapter, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("adapter", self.model.adapter, self.optim, self.sched)

        print("Optimizer parameters:", self.optim.param_groups[0].keys())
        self.scaler = GradScaler() if cfg.TRAINER.BayesADAPTER.PREC == "amp" else None

    def train(self):
        if DEBUG_MODE:
            self.model.adapter.apply_constraint = "none"
            print("Debug mode: Constraints disabled")
            
        self.best_acc = 0.0
        self.best_model_state = None
        self.set_model_mode("eval")

        # 特征保存目录
        feat_save_dir = osp.join(self.cfg.OUTPUT_DIR, "cached_features")
        os.makedirs(feat_save_dir, exist_ok=True)
        feat_filename = f"features_{self.cfg.DATASET.NAME}_shot{self.cfg.SHOT}_seed{self.cfg.SEED}.pt"
        feat_save_path = osp.join(feat_save_dir, feat_filename)

        if DEBUG_MODE or not osp.exists(feat_save_path):
            print(f"\nFeature file does not exist / debug mode, starting feature extraction: {feat_save_path}")

            print("\n=== Extracting test set features ===")
            self.labels_test, output_test, self.features_test = self.extract_features(partition="test")
            print(f"Test set sample count: {len(self.features_test)}")
            print("Zero-Shot accuracy on test: " +
                  str(round(compute_accuracy(output_test.cuda(), self.labels_test.cuda())[0].item(), 2)))

            print("\n=== Extracting training set features ===")
            self.labels_train, self.logits_zs, self.features_train = self.extract_features(
                partition="train", reps=self.model.adapter.epochs_augmentation,
                transforms=self.model.adapter.augmentations)
            print(f"Training set sample count: {len(self.features_train)}")

            if DEBUG_MODE:
                print(f"\nDebug mode: Truncating data size")
                if len(self.features_train) > DEBUG_TRAIN_SAMPLES:
                    self.features_train = self.features_train[:DEBUG_TRAIN_SAMPLES]
                    self.labels_train = self.labels_train[:DEBUG_TRAIN_SAMPLES]
                    print(f"Training set truncated to: {len(self.features_train)} samples")

                if len(self.features_test) > DEBUG_TEST_SAMPLES:
                    self.features_test = self.features_test[:DEBUG_TEST_SAMPLES]
                    self.labels_test = self.labels_test[:DEBUG_TEST_SAMPLES]
                    print(f"Test set truncated to: {len(self.features_test)} samples")

            if "CrossModal" in self.model.adapter.initialization:
                print("Preparing cross-modal dataset... resampling text prompts")
                zs_prototypes = self.model.text_embeddings_all.cpu().numpy()
                zs_labels = np.repeat(np.expand_dims(np.arange(0, zs_prototypes.shape[0]), (0)), zs_prototypes.shape[1], 0)
                zs_prototypes = np.reshape(np.transpose(zs_prototypes, (2, 1, 0)),
                                           (zs_prototypes.shape[-1],
                                            zs_prototypes.shape[0] * zs_prototypes.shape[1])).transpose()
                zs_labels = np.transpose(zs_labels, (1, 0)).flatten()
                idx = np.random.choice(list(np.arange(0, len(zs_labels))), self.features_train.shape[0])
                zs_labels = zs_labels[idx]
                zs_prototypes = zs_prototypes[idx, :]
                self.features_train = torch.cat([self.features_train, torch.tensor(zs_prototypes).to(self.device)], dim=0)
                self.labels_train = torch.cat([self.labels_train, torch.tensor(zs_labels).to(self.device)])

            if not DEBUG_MODE:
                feat_data = {
                    "labels_test": self.labels_test.cpu(),
                    "output_test": output_test.cpu(),
                    "features_test": self.features_test.cpu(),
                    "labels_train": self.labels_train.cpu(),
                    "logits_zs": self.logits_zs.cpu(),
                    "features_train": self.features_train.cpu(),
                    "seed": self.cfg.SEED,
                    "shot": self.cfg.SHOT,
                    "dataset": self.cfg.DATASET.NAME
                }
                torch.save(feat_data, feat_save_path)
                print(f"\nFeatures saved to: {feat_save_path}")
        else:
            print(f"\nFound cached feature file, loading directly: {feat_save_path}")
            feat_data = torch.load(feat_save_path, map_location="cpu")
            assert feat_data["seed"] == self.cfg.SEED
            assert feat_data["shot"] == self.cfg.SHOT
            assert feat_data["dataset"] == self.cfg.DATASET.NAME

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            self.labels_test = feat_data["labels_test"].to(device, non_blocking=True)
            output_test = feat_data["output_test"].to(device, non_blocking=True)
            self.features_test = feat_data["features_test"].to(device, non_blocking=True)
            self.labels_train = feat_data["labels_train"].to(device, non_blocking=True)
            self.logits_zs = feat_data["logits_zs"].to(device, non_blocking=True)
            self.features_train = feat_data["features_train"].to(device, non_blocking=True)

            print(f"Feature loading complete (GPU) | Test set: {len(self.features_test)} | Training set: {len(self.features_train)}")
            print("Zero-Shot accuracy on test: " +
                  str(round(compute_accuracy(output_test, self.labels_test)[0].item(), 2)))

        # Init alphas in constraint formulation
        if self.model.adapter.apply_constraint != "none" and self.model.adapter.apply_constraint != 'KL':
            print("Getting initial lagrangian multipliers for constraint formulation", end="\n")
            self.model.adapter.device = self.device
            self.model.adapter.init_lagrangian_multipliers(self.labels_train, self.logits_zs)

            print("Lagrangian multipliers: ")
            print(list(torch.round(self.model.adapter.alpha_constraint.detach(), decimals=3).cpu().numpy()))

        # In the case of tip-adapter, register cache features
        if "TipA" in self.model.adapter.initialization:
            self.model.adapter.init_tipadapter(self.features_train, self.labels_train)
            self.optim = build_optimizer(self.model.adapter, self.cfg.OPTIM)
            self.sched = build_lr_scheduler(self.optim, self.cfg.OPTIM)
            self.register_model("adapter_tipa-f-", self.model.adapter, self.optim, self.sched)

            if "-f-" not in self.model.adapter.initialization:
                self.max_epoch = 1

        summary_grid = []
        if "grid_search" in self.model.adapter.initialization:
            from sklearn.model_selection import ParameterGrid
            import pandas as pd

            best_acc = 0.0
            best_setting = []
            grid = ParameterGrid(self.model.adapter.grid_search_param)
            for params in grid:
                print("Iteration grid hyperparameters search: ")
                print(params)
                self.reset_hyperparams(params)

                self.before_train()
                for self.epoch in range(self.start_epoch, self.max_epoch):
                    self.before_epoch()
                    loss_summary = self.run_epoch()

                    if loss_summary["acc_test"] > best_acc:
                        best_acc = loss_summary["acc_test"]
                        best_setting = params

                    self.epoch = -1
                    self.after_epoch()

                params["acc_test"] = loss_summary["acc_test"]
                summary_grid.append(params)

                print("Current configuration: ")
                print(params)
                print("A on test:")
                print(loss_summary["acc_test"])

            print("Best configuration: ")
            print(best_setting)
            print("Best accuracy on test:")
            print(best_acc)
            df = pd.DataFrame(summary_grid)
            df.to_csv(self.cfg.OUTPUT_DIR + "/grid_search.csv")
        else:
            self.before_train()
            
            max_epochs = 1 if DEBUG_MODE else self.max_epoch
            
            for self.epoch in range(self.start_epoch, max_epochs):
                self.before_epoch()
                self.run_epoch()

                if "adaptative" in self.model.adapter.apply_constraint and self.model.adapter.apply_constraint != 'KL':
                    self.model.adapter.outer_step()
                
                if self.epoch >= self.model.adapter.anneal_start_epoch:
                    self.model.adapter.kl_weight += self.model.adapter.anneal_rate
                    self.model.adapter.kl_weight = min(self.model.adapter.kl_weight, 1.0)
                print(f"Current KL weight: {self.model.adapter.kl_weight:.4f}")
                
                if hasattr(self, 'best_acc') and self.best_acc < self.current_acc:
                    self.best_acc = self.current_acc
                    self.best_model_state = copy.deepcopy(self.model.adapter.state_dict())
                
                self.after_epoch()
                
                if DEBUG_MODE:
                    print(f"\nDebug mode: Completed 1 epoch of training, proceeding to testing phase early")
                    break

        self.after_train()

    def test_all_datasets(self, feature_train, label_train, feature_test, label_test):
        """Test all datasets: ID + OOD, save confidence files for calculate_ood.py usage"""
        print("\n" + "=" * 80)
        print("Starting comprehensive testing (ID + OOD datasets) - Saving confidence files")
        print("=" * 80)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        T = get_temperature(self.cfg.SHOT, self.cfg.SEED, default_T=1.0)
        print(f"Using temperature parameter T = {T}")

        # Define datasets to test - control OOD enablement via config
        ood_enabled = getattr(self.cfg.TRAINER.BayesADAPTER, 'OOD_TEST', False)

        datasets_to_test = {
            "cifar10": {"type": "id"},  # Note: using lowercase to match filenames in calculate_ood.py
        }

        if ood_enabled:
            datasets_to_test.update({
                "Imagenetood": {"type": "ood", "dataset_class": Imagenetood},
                "Isunood": {"type": "ood", "dataset_class": Isunood},
                "Dtdood": {"type": "ood", "dataset_class": Dtdood},
                "Sunood": {"type": "ood", "dataset_class": Sunood},
                "Oxflowersood": {"type": "ood", "dataset_class": Oxflowersood},
                "iNaturalistood": {"type": "ood", "dataset_class": iNaturalistood},
            })

        max_samples_per_dataset = DEBUG_TEST_SAMPLES if DEBUG_MODE else None
        all_confidences = {}  # Store confidence scores for each dataset

        for dataset_name, config in datasets_to_test.items():
            print(f"\n{'=' * 60}")
            print(f"Testing dataset: {dataset_name} ({config['type'].upper()})")
            if DEBUG_MODE:
                print(f"Debug mode: Limiting samples to ≤ {max_samples_per_dataset}")
            print(f"{'=' * 60}")

            try:
                if config["type"] == "id":
                    features = feature_test
                    labels = label_test
                    print(f"Using ID data: {len(features)} samples")

                    if DEBUG_MODE and len(features) > max_samples_per_dataset:
                        features = features[:max_samples_per_dataset]
                        labels = labels[:max_samples_per_dataset]
                        print(f"  → Truncated to: {len(features)} samples")
                else:
                    print(f"Loading OOD dataset: {dataset_name}")
                    ood_dataset = config["dataset_class"](self.cfg)
                    from torch.utils.data import DataLoader, Subset

                    if DEBUG_MODE and len(ood_dataset) > max_samples_per_dataset:
                        indices = list(range(max_samples_per_dataset))
                        ood_dataset = Subset(ood_dataset, indices)
                        print(f"  → OOD dataset truncated to: {len(ood_dataset)} samples")

                    ood_loader = DataLoader(
                        ood_dataset,
                        batch_size=self.cfg.DATALOADER.TEST.BATCH_SIZE,
                        num_workers=0 if DEBUG_MODE else 4,
                        shuffle=False,
                        pin_memory=True
                    )

                    features = []
                    labels_list = []
                    for batch in tqdm(ood_loader, desc=f"Extract features ({dataset_name})"):
                        if isinstance(batch, (tuple, list)):
                            if len(batch) >= 2:
                                images = batch[0]
                                lbls = batch[1] if len(batch) > 1 else torch.full((len(images),), -1)
                            else:
                                images = batch
                                lbls = torch.full((len(images),), -1)
                        else:
                            images = batch
                            lbls = torch.full((len(images),), -1)

                        images = images.to(device)
                        with torch.no_grad():
                            if hasattr(self.model, 'image_encoder'):
                                feat = self.model.image_encoder(images.type(self.model.dtype))
                            else:
                                _, feat = self.model(images, return_features=True)
                        features.append(feat.cpu())
                        labels_list.append(lbls.cpu())

                    features = torch.cat(features, dim=0)
                    labels = torch.cat(labels_list, dim=0)
                    print(f"Extraction complete: {len(features)} samples")

                features = features.to(device)
                labels = labels.to(device)

                print("Performing Bayesian prediction...")
                with torch.no_grad():
                    output = self.model.forward_features(features)
                    probs = F.softmax(output / T, dim=-1)
                    confidences = probs.max(dim=-1).values  # Confidence: maximum probability value
                    predictions = probs.argmax(dim=-1)

                # ========== Save confidence file (for calculate_ood.py usage) ==========
                # Create save directory
                save_dir = osp.join(self.cfg.OUTPUT_DIR, "test_results")
                os.makedirs(save_dir, exist_ok=True)

                # File format: {dataset_name}_confidence_T{温度}.txt
                # Note: calculate_ood.py reads "cifar10_confidence_T1.0.txt" and "Isunood_confidence_T1.0.txt"
                confidence_file = osp.join(save_dir, f"{dataset_name}_confidence_T{T:.1f}.txt")

                # Save as text file with one confidence value per line
                confidences_np = confidences.detach().cpu().numpy()
                np.savetxt(confidence_file, confidences_np, fmt='%.6f')

                print(f"Confidences saved to: {confidence_file}")
                print(f"   Number of samples: {len(confidences_np)}")
                print(f"   Confidence range: [{confidences_np.min():.4f}, {confidences_np.max():.4f}]")
                print(f"   Mean confidence: {confidences_np.mean():.4f}")

                # Store confidence for subsequent statistics
                all_confidences[dataset_name] = confidences_np

                if config["type"] == "id":
                    acc = (predictions == labels).float().mean().item()
                    print(f"ID dataset accuracy: {acc * 100:.2f}%")


            except Exception as e:
                print(f"Error testing {dataset_name}: {e}")
                import traceback
                traceback.print_exc()
                continue

        # Print list of saved files
        print("\n" + "=" * 80)
        print("Confidence file saving complete!")
        print(f"Directory: {save_dir}")
        print("File list:")
        for fname in os.listdir(save_dir):
            if fname.endswith('.txt'):
                print(f"  - {fname}")
        print("=" * 80)
        print("\nTip: Please run calculate_ood.py to compute OOD metrics")

    def after_train(self):
        """Testing phase after training"""
        print("\n=== Entering testing phase ===")
        print_gpu_memory("Before test phase")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.best_model_state is not None:
            self.model.adapter.load_state_dict(self.best_model_state)
            print(f"Loaded best model with acc: {self.best_acc:.4f}")

        self.model = self.model.to(device)
        self.model.adapter = self.model.adapter.to(device)
        self.model.eval()

        # Check if OOD testing is enabled
        ood_enabled = getattr(self.cfg.TRAINER.BayesADAPTER, 'OOD_TEST', False)

        if ood_enabled:
            # OOD mode: save confidence files for calculate_ood.py usage
            self.test_all_datasets(self.features_train, self.labels_train,
                                   self.features_test, self.labels_test)
        else:
            # Normal mode: test only ID dataset, output brief results
            print("\n=== Normal mode: Testing ID dataset ===")
            T = get_temperature(self.cfg.SHOT, self.cfg.SEED, default_T=1.0)
            with torch.no_grad():
                output = self.model.forward_features(self.features_test)
                probs = F.softmax(output / T, dim=-1)
                confidences = probs.max(dim=-1).values
                predictions = probs.argmax(dim=-1)
                acc = (predictions == self.labels_test).float().mean().item()
                print(f"Accuracy: {acc * 100:.2f}%")

                # Save ID dataset confidence file
                save_dir = osp.join(self.cfg.OUTPUT_DIR, "test_results")
                os.makedirs(save_dir, exist_ok=True)
                confidence_file = osp.join(save_dir, f"cifar10_confidence_T{T:.1f}.txt")
                confidences_np = confidences.detach().cpu().numpy()
                np.savetxt(confidence_file, confidences_np, fmt='%.6f')
                print(f"Confidences saved to: {confidence_file}")

        print("\n=== All testing completed ===")
        print_gpu_memory("Test phase completed")

        elapsed = round(time.time() - self.time_start)
        elapsed = str(datetime.timedelta(seconds=elapsed))
        print(f"Total time elapsed: {elapsed}")
        self.close_writer()

    def reset_hyperparams(self, params):
        import random

        if "ClipA" in self.model.adapter.initialization:
            self.model.adapter.init_clipA(ratio=params["ratio"])
        if "TipA" in self.model.adapter.initialization:
            self.model.adapter.init_tipA(alpha=params["alpha"], beta=params["beta"])
        if "TR" in self.model.adapter.initialization:
            self.model.adapter.init_TR(alpha=params["alpha"])

        if "TipA" in self.model.adapter.initialization:
            self.model.adapter.init_tipadapter(self.features_train, self.labels_train)
            if "-f-" in self.model.adapter.initialization:
                self.max_epoch = 20

        self.model.to(self.device)
        self.model = self.model.float()

        if "lr" in list(params.keys()):
            self.cfg.OPTIM["LR"] = params["lr"]
        self.optim = build_optimizer(self.model.adapter, self.cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, self.cfg.OPTIM)
        self._models.popitem(), self._optims.popitem(), self._scheds.popitem()
        self.register_model("adapter" + str(random.random()), self.model.adapter, self.optim, self.sched)

        return 1

    def forward_backward(self, features, labels):
        prec = self.cfg.TRAINER.BayesADAPTER.PREC
        if prec == "amp":
            with autocast():
                output = self.model.forward_features(torch.tensor(features).to(self.device))
                loss_ce = F.cross_entropy(output, labels)
                if self.model.adapter.apply_constraint != "none":
                    loss_constraint = self.model.adapter.zero_shot_constraint()
                    loss = loss_ce + loss_constraint
                else:
                    loss = loss_ce
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            output = self.model.forward_features(torch.tensor(features).to(self.device))
            loss_ce = F.cross_entropy(output, labels)
            if self.model.adapter.apply_constraint != "none" and self.model.adapter.apply_constraint == 'l2':
                loss_constraint = self.model.adapter.zero_shot_constraint()
                loss = loss_ce + loss_constraint
            if self.model.adapter.apply_constraint != "none" and self.model.adapter.apply_constraint == 'KL':
                loss_kl = self.model.adapter.kl_divergence()
                current_kl_weight = self.model.adapter.kl_weight
                loss = loss_ce + current_kl_weight * loss_kl
                print(f"loss_ce: {loss_ce.item()}")
                print(f"KL divergence: {loss_kl.item()}, weight: {current_kl_weight}")
            else:
                loss = loss_ce

            self.model_backward_and_update(loss)

        with torch.no_grad():
            output_test = self.model.forward_features(self.features_test.clone().detach().to(self.device))

        loss_summary = {
            "loss": loss.item(),
            "acc_train": compute_accuracy(output, labels)[0].item(),
            "acc_test": compute_accuracy(output_test, self.labels_test)[0].item(),
        }
        
        self.current_acc = loss_summary["acc_test"]

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        torch.cuda.empty_cache()
        return loss_summary

    def load_model(self, directory, cfg, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        if self.model.adapter.initialization == "TipA":
            epoch = 1

        names = self.get_model_names()
        model_file = "model-best.pth.tar" if epoch is None else f"model.pth.tar-{epoch}"

        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]

            if "TipA" in self.model.adapter.initialization:
                self.model.adapter.cache_keys = nn.Parameter(state_dict['cache_keys'].clone())
                self.model.adapter.cache_values = nn.Parameter(state_dict['cache_values'].clone())

            if self.cfg.DATASET.NAME == 'ImageNetA' or self.cfg.DATASET.NAME == 'ImageNetR':
                if self.cfg.DATASET.NAME == 'ImageNetA':
                    from datasets.imagenet_a_r_indexes_v2 import find_imagenet_a_indexes as find_indexes
                else:
                    from datasets.imagenet_a_r_indexes_v2 import find_imagenet_r_indexes as find_indexes
                imageneta_indexes = find_indexes()
                state_dict['base_text_features'] = state_dict['base_text_features'][imageneta_indexes]
                state_dict['prototypes'] = state_dict['prototypes'][imageneta_indexes]

                if "TipA" in self.model.adapter.initialization:
                    state_dict['cache_values'] = state_dict['cache_values'][:, imageneta_indexes]
                    self.model.adapter.cache_keys = nn.Parameter(state_dict['cache_keys'].clone())
                    self.model.adapter.cache_values = nn.Parameter(state_dict['cache_values'].clone())

            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]
            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            self._models[name].load_state_dict(state_dict, strict=False)
            self.model.float()

    def extract_features(self, partition, reps=1, transforms=False):
        print("Extracting features from: " + partition, end="\n")
        self.set_model_mode("eval")

        if partition == "train":
            data_loader = copy.deepcopy(self.train_loader_x)
            if not transforms:
                data_loader.dataset.transform = self.val_loader.dataset.transform
            data_loader = torch.utils.data.DataLoader(
                copy.deepcopy(self.train_loader_x.dataset), batch_size=self.train_loader_x.batch_size,
                sampler=self.train_loader_x.sampler, num_workers=self.train_loader_x.num_workers,
                drop_last=False, pin_memory=self.train_loader_x.pin_memory)
        elif partition == "val":
            data_loader = copy.deepcopy(self.val_loader)
        elif partition == "test":
            data_loader = copy.deepcopy(self.test_loader)
        else:
            assert False

        if "TipA" not in self.model.adapter.initialization:
            labels_ds, logits_ds, features_ds = [], [], []
            for rep in range(reps):
                for batch_idx, batch in enumerate(tqdm(data_loader)):
                    with torch.no_grad():
                        input, label = self.parse_batch_test(batch)
                        logits, features = self.model(input, return_features=True)
                        labels_ds.append(label), logits_ds.append(logits.cpu()), features_ds.append(features.cpu())
            labels_ds = torch.cat(labels_ds, dim=0)
            logits_ds = torch.cat(logits_ds, dim=0)
            features_ds = torch.cat(features_ds, dim=0)
        else:
            labels_ds, logits_ds, features_ds = [], [], []
            for rep in range(reps):
                labels_ds_irep, logits_dsirep, features_ds_irep = [], [], []
                for batch_idx, batch in enumerate(tqdm(data_loader)):
                    with torch.no_grad():
                        input, label = self.parse_batch_test(batch)
                        logits, features = self.model(input, return_features=True)
                        labels_ds_irep.append(label), logits_dsirep.append(logits.cpu()), features_ds_irep.append(features.cpu())
                labels_ds_irep = torch.cat(labels_ds_irep, dim=0)
                logits_dsirep = torch.cat(logits_dsirep, dim=0)
                features_ds_irep = torch.cat(features_ds_irep, dim=0)
                labels_ds.append(labels_ds_irep.unsqueeze(0))
                logits_ds.append(logits_dsirep.unsqueeze(0))
                features_ds.append(features_ds_irep.unsqueeze(0))
            labels_ds = torch.cat(labels_ds, dim=0)[0, :]
            logits_ds = torch.cat(logits_ds, dim=0).mean(0)
            features_ds = torch.cat(features_ds, dim=0).mean(0)

        return labels_ds.to(self.device), logits_ds.to(self.device), features_ds.to(self.device)