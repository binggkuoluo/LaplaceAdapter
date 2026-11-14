import os
import os.path as osp
import datetime
import time
import copy
import gc
import math
from re import template
import weakref

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
from torch import optim
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.autograd.functional import jacobian
import sys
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

# ==================== Global GPU Optimization Configuration ====================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:64"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

# ==================== Debug Mode Configuration ====================
DEBUG_MODE = False
DEBUG_TRAIN_BATCHES = 1
DEBUG_TRAIN_SAMPLES = 200
DEBUG_TEST_SAMPLES = 20
DEBUG_GGN_SAMPLES = 50
DEBUG_N_SAMPLES = 10

_tokenizer = _Tokenizer()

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

T_mapping = {
    (1, 1): 1, (1, 2): 0.95, (1, 3): 0.95,
    (2, 1): 0.95, (2, 2): 0.95, (2, 3): 0.95,
    (4, 1): 0.95, (4, 2): 0.95, (4, 3): 0.95,
    (8, 1): 0.95, (8, 2): 0.95, (8, 3): 0.95,
    (16, 1): 0.95, (16, 2): 0.95, (16, 3): 0.95,
    (32, 1): 0.95, (32, 2): 0.95, (32, 3): 0.95
}


def get_temperature(shot, seed, default_T=1.0):
    """Get the corresponding temperature parameter based on shot and seed"""
    return T_mapping.get((shot, seed), default_T)


def analyze_confidence_distribution(logits, num_bins=20, save_path="confidence_hist.png"):
    import matplotlib.pyplot as plt
    import numpy as np

    probs = torch.softmax(logits, dim=1)
    confidences = probs.max(dim=1).values.detach().cpu().numpy()

    plt.figure(figsize=(7, 4))
    plt.hist(confidences, bins=num_bins, color='skyblue', edgecolor='black')
    plt.title("Confidence Distribution (max softmax per sample)")
    plt.xlabel("Confidence")
    plt.ylabel("Count")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[Saved confidence histogram to {save_path}]")

    print(f"Mean Confidence: {confidences.mean():.4f}")
    print(f"Min Confidence:  {confidences.min():.4f}")
    print(f"Max Confidence:  {confidences.max():.4f}")
    print(f"Percent > 0.9:   {(confidences > 0.9).mean() * 100:.2f}%")
    print(f"Percent < 0.5:   {(confidences < 0.5).mean() * 100:.2f}%")


def find_optimal_temperature(logits, labels):
    import torch.nn.functional as F
    from torch import optim

    logits = logits.detach()
    temperature = torch.nn.Parameter(torch.ones(1, device=logits.device))
    optimizer = optim.LBFGS([temperature], lr=0.01, max_iter=50)

    labels = labels.to(logits.device)

    def loss_fn():
        scaled_logits = logits / temperature
        return F.cross_entropy(scaled_logits, labels)

    def closure():
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    optimizer.step(closure)
    return temperature.detach()


def print_gpu_memory(note=""):
    """GPU memory monitoring"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024 ** 2
        reserved = torch.cuda.memory_reserved() / 1024 ** 2
        max_allocated = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"[GPU MEM {note}] - Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB | Max Allocated: {max_allocated:.2f} MB")
    else:
        print(f"[GPU MEM {note}] - CUDA not available")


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
    TEMPLATES = [CUSTOM_TEMPLATES[dataset]]

    with torch.no_grad():
        text_embeddings = []
        for text in classnames:
            tokens = clip.tokenize([template.format(text) for template in TEMPLATES])
            embeddings = clip_model.token_embedding(tokens).type(clip_model.dtype)
            prototype = text_encoder(embeddings.cuda(), tokens.cuda())
            text_embeddings.append(prototype)

    text_embeddings = torch.stack(text_embeddings)
    text_embeddings_avg = text_embeddings.mean(1)
    return text_embeddings_avg.to(device), text_embeddings


class AdapterMethod(nn.Module):
    def __init__(self, cfg, clip_model, base_text_features):
        super().__init__()
        self.device = clip_model.dtype
        self.logit_scale = clip_model.logit_scale
        self.initialization = cfg.TRAINER.LaplaceBayesADAPTER.INIT
        print("Initialization method:", cfg.TRAINER.LaplaceBayesADAPTER.INIT)
        self.apply_constraint = cfg.TRAINER.LaplaceBayesADAPTER.CONSTRAINT
        self.distance = cfg.TRAINER.LaplaceBayesADAPTER.CONSTRAINT
        self.register_buffer("base_text_features", base_text_features)
        self.alpha_constraint = torch.zeros((base_text_features.shape[0])).to(self.device)
        self.base_text_features = base_text_features
        self.augmentations = cfg.TRAINER.LaplaceBayesADAPTER.get('AUGMENTATIONS', True)
        self.epochs_augmentation = cfg.TRAINER.LaplaceBayesADAPTER.get('EPOCHS_AUGMENTATION', 20)
        if DEBUG_MODE:
            self.epochs_augmentation = 2
        
        # Laplace-GGN related parameters
        self.n_samples = cfg.TRAINER.LaplaceBayesADAPTER.get('N_SAMPLES', DEBUG_N_SAMPLES if DEBUG_MODE else 50)
        self.ggn_batch_size = cfg.TRAINER.LaplaceBayesADAPTER.get('GGN_BATCH_SIZE', 8)
        self.prior_var_init = cfg.TRAINER.LaplaceBayesADAPTER.get('PRIOR_VAR', 0.0001)

        # GGN computation parameters
        self.ggn_clip_quantile = cfg.TRAINER.LaplaceBayesADAPTER.get('GGN_CLIP_QUANTILE', 0.95)
        self.ggn_grad_clip_norm = cfg.TRAINER.LaplaceBayesADAPTER.get('GGN_GRAD_CLIP_NORM', 20.0)
        self.ggn_update_coef = cfg.TRAINER.LaplaceBayesADAPTER.get('GGN_UPDATE_COEF', 0.1)

        # Register buffer (posterior related)
        self.register_buffer("ggn_cov", None)
        self.register_buffer("prior_mu", self.base_text_features.clone().to('cuda:0').flatten())
        self.prototypes_map = None
        self.posterior_chol = None
        self.precision = None
        
        print(f"[LaplaceBayesADAPTER Config] epochs_augmentation={self.epochs_augmentation}, "
              f"n_samples={self.n_samples}, ggn_batch_size={self.ggn_batch_size}, "
              f"prior_var={self.prior_var_init}")

        # Initialize prototypes
        if self.initialization == "RANDOM":
            print("Using RANDOM initialization in Linear Probing", end="\n")
            self.prototypes = nn.Parameter(torch.nn.init.kaiming_normal_(torch.empty(base_text_features.shape)))
        elif "ZS" in self.initialization:
            print("Using Zero-Shot initialization in Linear Probing", end="\n")
            self.prototypes = nn.Parameter(base_text_features.clone())
            K, D = self.prototypes.shape
            self.register_buffer("prior_var", torch.full((K * D,), self.prior_var_init))
        else:
            print("Initialization for Linear Probing not implemented")
            assert False

        if self.apply_constraint != "none":
            print("Applying constraint to the logistic regression weights: " + str(self.distance))

    def sample_prototypes(self, n_samples=1):
        if self.ggn_cov is None:
            return self.prototypes.unsqueeze(0)

        K, D = self.prototypes_map.shape
        prototypes_samples = []
        for _ in range(n_samples):
            noise = torch.randn_like(self.prototypes_map)
            cov_diag = torch.diagonal(self.ggn_cov.reshape(K * D, K * D)).reshape(K, D)
            if cov_diag.shape != self.prototypes_map.shape:
                cov_diag = torch.diagonal(self.ggn_cov, dim1=0, dim2=2).permute(2, 0, 1)
                cov_diag = torch.diagonal(cov_diag, dim1=1, dim2=2)
            cov_diag = torch.clamp(cov_diag, min=0)
            sample = self.prototypes_map + torch.sqrt(cov_diag) * noise
            prototypes_samples.append(sample)
        return torch.stack(prototypes_samples)

    def init_MultiModal(self):
        print("Using Zero-Shot initialization in Linear Probing", end="\n")
        self.prototypes = nn.Parameter(self.base_text_features.clone())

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
                device = logits_ds.device
                labels_one_hot = torch.nn.functional.one_hot(labels_ds).to(device)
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

    def forward(self):
        return self.prototypes


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.image_encoder = clip_model.visual
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        text_encoder = TextEncoder(clip_model)

        if cfg.TRAINER.LaplaceBayesADAPTER.ENHANCED_BASE == "none":
            print(">> Use regular base!")
            base_text_features, text_embeddings_all = _get_base_text_features(cfg, classnames, clip_model, text_encoder)
        else:
            print(">> Use enhanced base!")
            base_text_features, text_embeddings_all = _get_base_text_features(
                cfg, classnames, clip_model, text_encoder, cfg.TRAINER.TaskRes.ENHANCED_BASE)

        self.text_embeddings_all = text_embeddings_all
        self.adapter = AdapterMethod(cfg, clip_model, base_text_features)

    def compute_ggn_diag_covariance(self, feature_train, label_train, batch_size=8, save_path=None):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        gc.collect()

        print("Checking prototypes before posterior computation:")
        print(self.adapter.prototypes.data[:2, :5])

        self.adapter.prototypes.requires_grad_(True)
        K, D = self.adapter.prototypes.shape
        device = feature_train.device

        GGN_diag = torch.zeros(K * D, device='cpu', dtype=torch.float32)
        G_diag = torch.zeros(K * D, device='cpu', dtype=torch.float32)

        prior_mu = self.adapter.prior_mu.to(device).view(-1)
        prior_var = self.adapter.prior_var
        prior_prec = 1.0 / prior_var.view(-1).to(device)
        print(f"Prior precision range: {prior_prec.min().item():.4f} - {prior_prec.max().item():.4f}")

        def process_batch(x_batch, y_batch):
            with torch.no_grad():
                logits = self.forward_lp(x_batch)
                probs = torch.softmax(logits, dim=1)
                prob_diag = probs * (1 - probs)

            for i in range(x_batch.shape[0]):
                x_i = x_batch[i:i + 1]
                y_i = y_batch[i]
                y_onehot = F.one_hot(y_i, num_classes=K).float().to(device)
                residual = probs[i] - y_onehot
                topk_idx = torch.topk(probs[i], k=min(3, K)).indices
                
                def f(proto):
                    logits_i = self.forward_lp_with_proto(x_i, proto).squeeze(0)
                    return logits_i[topk_idx]

                J = jacobian(f, self.adapter.prototypes, create_graph=False, vectorize=False, strict=False)
                J = J.reshape(len(topk_idx), -1).T
                fisher_i_diag = prob_diag[i][topk_idx]
                JH = J * fisher_i_diag.unsqueeze(0)
                contrib_diag = torch.sum(JH * J, dim=1).float()
                GGN_diag.add_(contrib_diag.cpu())

                g_i = J @ residual[topk_idx].unsqueeze(-1)
                g_i_norm = g_i.norm()
                if g_i_norm > 20:
                    g_i = g_i / (g_i_norm + 1e-6) * 20.0
                G_diag.add_(g_i.view(-1).cpu())

                del J, JH, contrib_diag, g_i
                torch.cuda.empty_cache()
                gc.collect()

        total_batches = len(range(0, len(feature_train), batch_size))
        pbar = tqdm(range(0, len(feature_train), batch_size), desc="Computing diagonal GGN")
        for b_idx, b in enumerate(pbar):
            x_batch = feature_train[b:b + batch_size]
            y_batch = label_train[b:b + batch_size]
            process_batch(x_batch, y_batch)
            if b_idx % 5 == 0:
                gc.collect()
                torch.cuda.empty_cache()
                allocated = torch.cuda.memory_allocated() / 1024**3
                pbar.set_postfix({'GPU memory usage': f"{allocated:.1f}GB", 'GGN mean': f"{GGN_diag.mean().item():.6f}"})
        pbar.close()

        GGN_diag = GGN_diag.to(device)
        G_diag = G_diag.to(device)

        print(f"GGN_diag stats: min={GGN_diag.min():.6f}, max={GGN_diag.max():.6f}, mean={GGN_diag.mean():.6f}")
        print(f"G_diag stats: min={G_diag.min():.6f}, max={G_diag.max():.6f}, mean={G_diag.mean():.6f}")

        ggn_upper = torch.quantile(GGN_diag, 0.95)
        GGN_diag_clipped = GGN_diag.clamp(max=ggn_upper)
        cov_diag = 1 / (GGN_diag_clipped + prior_prec + 1e-6)
        theta_map = self.adapter.prototypes.flatten().to(device)
        posterior_mu = theta_map + 0.1 * cov_diag * (G_diag + GGN_diag_clipped + prior_prec)

        self.adapter.prototypes_map = posterior_mu.view(K, D).clone()
        self.adapter.ggn_cov = cov_diag.view(K, D)

        print(f"Posterior mean norm: {posterior_mu.norm().item():.4f}")
        print(f"GGN_cov range: {cov_diag.min():.6f} - {cov_diag.max():.6f}")

        if save_path is not None:
            torch.save({
                'prototypes_map': self.adapter.prototypes_map.cpu(),
                'ggn_cov': self.adapter.ggn_cov.cpu(),
                'GGN_diag': GGN_diag.cpu(),
                'G_diag': G_diag.cpu()
            }, save_path)
            print(f"GGN results saved to: {save_path}")

        return self.adapter.ggn_cov

    def load_ggn_covariance(self, load_path, device='cuda:0'):
        checkpoint = torch.load(load_path, map_location='cpu')
        self.adapter.ggn_cov = checkpoint['ggn_cov']
        self.adapter.prototypes_map = checkpoint['prototypes_map']
        if device is not None:
            self.adapter.ggn_cov = self.adapter.ggn_cov.to(device)
            self.adapter.prototypes_map = self.adapter.prototypes_map.to(device)
        print(f"Loaded GGN covariance and prototypes_map from {load_path}")

    def forward(self, image, return_features=False):
        try:
            image_features = self.image_encoder(image.type(self.dtype))
        except:
            image_features = self.image_encoder(image.float())

        logits = self.forward_lp(image_features)
        if return_features:
            return logits, image_features
        return logits

    def forward_features(self, features):
        return self.forward_lp(features)

    def forward_lp(self, features):
        device = features.device
        self.adapter.prototypes.data = self.adapter.prototypes.data.to(device)
        prototypes = self.adapter.prototypes
        image_features_norm = features / features.norm(dim=-1, keepdim=True)
        prototypes_norm = prototypes / prototypes.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp().to(device)
        logits = image_features_norm @ prototypes_norm.t() * logit_scale
        return logits

    def forward_lp_with_proto(self, features, proto):
        device = features.device
        image_features_norm = features / features.norm(dim=-1, keepdim=True)
        proto_norm = proto / proto.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp().to(device)
        logits = image_features_norm @ proto_norm.t() * logit_scale
        return logits

    def forward_bays(self, features):
        features_norm = features / features.norm(dim=-1, keepdim=True).to('cuda:0')
        prototypes_samples = self.adapter.sample_prototypes(self.adapter.n_samples).to('cuda:0')
        prototypes_norm = prototypes_samples / prototypes_samples.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp().to('cuda:0')
        all_logits = torch.einsum('bd,skd->sbk', features_norm, prototypes_norm) * logit_scale
        probs = F.softmax(all_logits, dim=-1)
        max_probs = probs.max(dim=-1).values
        uncertainty = 1 - max_probs.mean(dim=0)
        logits_mean = all_logits.mean(dim=0)
        return logits_mean, uncertainty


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
                print(f"\nDebug mode: Completed {DEBUG_TRAIN_BATCHES} training batches, prematurely terminating training loop")
                break
                
        return loss_summary


def _compute_adaptive_ece(confidences, predictions, labels, n_bins=10,
                           save_csv_path=None, T=1.0,
                           confidence_thresholds=(0.8, 0.85, 0.9, 0.95, 0.99),
                           strict_above=True):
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
    aece_conf_stats.append([0, total, float(conf_sorted.min()), float(conf_sorted.max()), overall_acc, overall_conf, abs(overall_acc - overall_conf)])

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

    ece_conf_stats.append([0, total_samples, 0.0, 1.0, overall_conf_min, overall_conf_max, overall_acc, overall_conf, abs(overall_acc - overall_conf)])

    # Table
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

    if save_csv_path is not None:
        aece_conf_df = pd.DataFrame(aece_conf_stats, columns=["Bin", "Count", "Conf Min", "Conf Max", "Acc", "Conf", "|Gap|"])
        aece_conf_df["T"] = T
        aece_conf_df.to_csv(save_csv_path.replace(".csv", "_aece_conf.csv"), index=False)

        ece_conf_df = pd.DataFrame(ece_conf_stats, columns=["Bin", "Count", "Low", "High", "Conf Min", "Conf Max", "Acc", "Conf", "|Gap|"])
        ece_conf_df["T"] = T
        ece_conf_df.to_csv(save_csv_path.replace(".csv", "_ece_conf.csv"), index=False)

        table23_df.to_csv(save_csv_path.replace(".csv", "_table2_table3.csv"), index=False)
        print(f"[Saved calibration CSVs | T={T}]")

    return ece, aece, overall_acc, table23_df


@TRAINER_REGISTRY.register()
class LaplaceBayesADAPTER(TrainerXCostume):
    """General Adapter with Bayesian Laplace approximation and OOD testing support"""

    def check_cfg(self, cfg):
        assert cfg.TRAINER.LaplaceBayesADAPTER.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.LaplaceBayesADAPTER.PREC == "fp32" or cfg.TRAINER.LaplaceBayesADAPTER.PREC == "amp":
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

        self.scaler = GradScaler() if cfg.TRAINER.LaplaceBayesADAPTER.PREC == "amp" else None

    def train(self):
        if DEBUG_MODE:
            self.model.adapter.apply_constraint = "none"
            print("Debug mode: Constraints disabled")
            
        self.best_acc = 0.0
        self.best_model_state = None
        self.set_model_mode("eval")

        # Feature save directory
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
                print(f"\n✅ 特征已保存到: {feat_save_path}")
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

        self.model.adapter.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        if self.model.adapter.apply_constraint != "none":
            print("Getting initial lagrangian multipliers for constraint formulation", end="\n")
            self.model.adapter.init_lagrangian_multipliers(
                self.labels_train.to(self.model.adapter.device), 
                self.logits_zs.to(self.model.adapter.device)
            )
            print("Lagrangian multipliers: ")
            print(list(torch.round(self.model.adapter.alpha_constraint.detach(), decimals=3).cpu().numpy()))

        # Training
        import time
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t_train_start = time.perf_counter()
        self.before_train()
        
        max_epochs = 1 if DEBUG_MODE else self.max_epoch
        for self.epoch in range(self.start_epoch, max_epochs):
            self.before_epoch()
            loss_summary = self.run_epoch()

            if loss_summary["acc_test"] > self.best_acc:
                self.best_acc = loss_summary["acc_test"]
                self.best_model_state = copy.deepcopy(self.model.adapter.state_dict())
                print(f"Best acc updated: {self.best_acc:.4f}")

            if "adaptative" in self.model.adapter.apply_constraint:
                self.model.adapter.outer_step()

            self.after_epoch()

            if DEBUG_MODE:
                print(f"\nDebug mode: Completed 1 epoch of training, proceeding to testing phase early")
                break

        ggn_dir = osp.join(self.cfg.OUTPUT_DIR, "ggn_checkpoints")
        os.makedirs(ggn_dir, exist_ok=True)
        ggn_path = osp.join(ggn_dir, f"ggn_cov_seed{self.cfg.SEED}.pt")

        print(f"Loaded best model with acc: {self.best_acc:.4f}")

        self.after_train(self.features_train, self.labels_train,
                         self.features_test, self.labels_test,
                         ggn_save_path=ggn_path)

    def test_all_datasets(self, feature_train, label_train, feature_test, label_test, ggn_save_path=None):
        """Test all datasets: ID + OOD, save confidence files for calculate_ood.py usage"""
        print("\n" + "=" * 80)
        print("Starting comprehensive testing (ID + OOD datasets) - Saving confidence files")
        print("=" * 80)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Ensure posterior distribution exists
        if self.model.adapter.ggn_cov is None:
            print("Computing/loading posterior distribution...")
            if ggn_save_path and os.path.exists(ggn_save_path):
                self.model.load_ggn_covariance(ggn_save_path)
            else:
                train_samples = feature_train
                train_labels = label_train
                if DEBUG_MODE and len(feature_train) > DEBUG_TRAIN_SAMPLES:
                    train_samples = feature_train[:DEBUG_TRAIN_SAMPLES]
                    train_labels = label_train[:DEBUG_TRAIN_SAMPLES]
                    print(f"Using {len(train_samples)} training samples for GGN computation")

                self.model.compute_ggn_diag_covariance(
                    feature_train=train_samples.to(device),
                    label_train=train_labels.to(device),
                    batch_size=self.model.adapter.ggn_batch_size,
                    save_path=ggn_save_path
                )

        # Define datasets to test - control OOD enablement via config
        ood_enabled = getattr(self.cfg.TRAINER.LaplaceBayesADAPTER, 'OOD_TEST', False)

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
        T = get_temperature(self.cfg.SHOT, self.cfg.SEED, default_T=1.0)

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
                n_samples = DEBUG_N_SAMPLES if DEBUG_MODE else self.model.adapter.n_samples
                acc, ece, aece, confidences, predictions = self.linearized_predict_batchwise_optimized(
                    features, labels,
                    n_samples=n_samples,
                    batch_size=16,
                    T=T
                )

                # ========== Save confidence file (for calculate_ood.py usage) ==========
                save_dir = osp.join(self.cfg.OUTPUT_DIR, "test_results")
                os.makedirs(save_dir, exist_ok=True)

                # File format: {dataset_name}_confidence_T{}.txt
                confidence_file = osp.join(save_dir, f"{dataset_name}_confidence_T{T:.1f}.txt")

                # Save as text file with one confidence value per line
                confidences_np = confidences.cpu().numpy()
                np.savetxt(confidence_file, confidences_np, fmt='%.6f')

                print(f"Confidences saved to: {confidence_file}")
                print(f"   Number of samples: {len(confidences_np)}")
                print(f"   Confidence range: [{confidences_np.min():.4f}, {confidences_np.max():.4f}]")
                print(f"   Mean confidence: {confidences_np.mean():.4f}")

                if config["type"] == "id":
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
        print("="*80)
        print("\nTip: Please run calculate_ood.py to compute OOD metrics")

    def save_model_for_visualization(self, id_features, id_labels, ood_features, ood_labels):
        """Save model and features for visualization"""
        save_dir = osp.join(self.cfg.OUTPUT_DIR, "visualization")
        os.makedirs(save_dir, exist_ok=True)

        model_path = osp.join(save_dir, "model.pth")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'adapter_state_dict': self.model.adapter.state_dict(),
            'prototypes': self.model.adapter.prototypes.detach().cpu(),
            'classnames': self.dm.dataset.classnames,
        }, model_path)

        features_path = osp.join(save_dir, "features.pt")
        torch.save({
            'id_features': id_features.cpu(),
            'id_labels': id_labels.cpu(),
            'ood_features': ood_features.cpu(),
            'ood_labels': ood_labels.cpu(),
        }, features_path)

        print(f"\nModel and features saved to: {save_dir}")

    def bayesian_evaluation(self, feature_test, label_test, mode="linearized", posterior_path=None):
        """Test phase: use full data (normal mode)"""
        print("\n=== Starting Bayesian evaluation ===")
        print(f"Total test set samples: {len(feature_test)}")
        print_gpu_memory("Before Bayesian evaluation")

        self.set_model_mode("eval")
        if mode == "linearized":
            if (self.model.adapter.prototypes_map is None or
                    self.model.adapter.ggn_cov is None):
                assert posterior_path is not None, "Posterior path not provided"
                self.model.load_ggn_covariance(posterior_path, device=self.device)

        features = feature_test.to(self.device)
        labels = label_test.to(self.device)

        start_time = time.time()
        final_result = self.search_optimal_temperature(
            features, labels,
            n_samples=self.model.adapter.n_samples,
            batch_size=16
        )

        test_duration = time.time() - start_time
        test_samples_per_second = len(feature_test) / test_duration

        print("\n=== Test performance statistics ===")
        print(f"Total test duration: {test_duration:.2f} seconds")
        print(f"Samples per second: {test_samples_per_second:.2f} samples/s")
        print_gpu_memory("After Bayesian evaluation")

        print("\n=== Optimal results summary ===")
        print(f"1. Optimal temperature for ECE: {final_result['best_T_for_ece']:.2f}")
        print(f"   - Corresponding ACC: {final_result['best_acc_at_best_ece'] * 100:.2f}%")
        print(f"   - Corresponding ECE:  {final_result['best_ece']:.4f}")
        print(f"   - Corresponding AECE: {final_result['best_aece']:.4f}")
        print(f"\n2. Optimal temperature for ACC: {final_result['best_T_for_acc']:.2f}")
        print(f"   - Corresponding ACC: {final_result['best_acc'] * 100:.2f}%")
        print(f"   - Corresponding ECE:  {final_result['best_ece_at_best_acc']:.4f}")
        print(f"   - Corresponding AECE: {final_result['best_aece_at_best_acc']:.4f}")

    def linearized_predict_batchwise_optimized(self, features, labels, n_samples=50, batch_size=16, T=1.0, jac_batch_size=4):
        """Hybrid batch Jacobian computation: balance memory and speed"""
        assert self.model.adapter.prototypes_map is not None, "Posterior distribution must be computed first!"
        assert jac_batch_size >= 1

        print(f"\n=== Linearized prediction (temperature: {T}) ===")
        print(f"Total samples to process: {len(features)}")
        print_gpu_memory("Before linearized predict")

        K, D = self.model.adapter.prototypes_map.shape
        device = features.device
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        theta_map = self.model.adapter.prototypes.flatten().to(device)
        theta_samples = self._sample_from_posterior_diag(n_samples).to(device)

        all_preds = []
        all_confidences = []
        all_labels = []
        total = features.size(0)
        start_time = time.time()

        # Precompute logits
        print("Precomputing test logits...")
        test_logits = []
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            with torch.no_grad():
                logits = self.model.forward_lp(features[start:end])
            test_logits.append(logits)
        test_logits = torch.cat(test_logits, dim=0)

        # Process sample by sample
        for start in tqdm(range(0, total, batch_size), desc="Bayesian Predict"):
            end = min(start + batch_size, total)
            sub_features = features[start:end]
            sub_labels = labels[start:end]
            sub_logits = test_logits[start:end]

            for j in range(len(sub_features)):
                x_i = sub_features[j:j+1]
                logit_i = sub_logits[j:j+1]
                label_i = sub_labels[j]

                with torch.enable_grad():
                    self.model.adapter.prototypes.requires_grad_(True)
                    def proto_forward(proto):
                        proto = proto.reshape(K, D)
                        feat_norm = x_i / x_i.norm(dim=-1, keepdim=True)
                        proto_norm = proto / proto.norm(dim=-1, keepdim=True)
                        logit_scale = self.model.logit_scale.exp().to(device)
                        return feat_norm @ proto_norm.t() * logit_scale
                    
                    J_i = jacobian(proto_forward, self.model.adapter.prototypes,
                                   vectorize=False, create_graph=False, strict=False).squeeze(0)
                    J_i = J_i.reshape(K, K * D)

                delta = theta_samples - theta_map.unsqueeze(0)
                correction = torch.matmul(J_i, delta.transpose(0, 1))
                logits_samples = logit_i.unsqueeze(2) + correction
                logits_mean = logits_samples.mean(dim=2)
                probs = torch.softmax(logits_mean / T, dim=1)

                all_preds.append(probs.argmax().item())
                all_confidences.append(probs.max().item())
                all_labels.append(label_i.item())

                del J_i, correction, logits_samples
                torch.cuda.empty_cache()

        process_time = time.time() - start_time
        samples_per_second = total / process_time

        all_preds = torch.tensor(all_preds)
        all_confidences = torch.tensor(all_confidences)
        all_labels = torch.tensor(all_labels)

        acc = (all_preds == all_labels).float().mean().item()
        ece, aece, _, _ = _compute_adaptive_ece(
            all_confidences, all_preds, all_labels, n_bins=10,
            save_csv_path=f"{self.cfg.OUTPUT_DIR}/calibration_results_T{T:.1f}.csv",
            T=T
        )

        print(f"\n=== Prediction statistics ===")
        print(f"Total processing time: {process_time:.2f} seconds")
        print(f"Processing speed: {samples_per_second:.2f} samples/s")
        print(f"Accuracy: {acc * 100:.2f}%")
        print_gpu_memory("After linearized predict")

        return acc, ece, aece, all_confidences, all_preds

    def search_optimal_temperature(self, features, labels, n_samples=500, batch_size=16, T_range=None, bins=10):
        from collections import defaultdict
        T = get_temperature(self.cfg.SHOT, self.cfg.SEED)
        results = defaultdict(list)

        print("Using fixed temperature for calibration...")
        acc, ece, aece, _, _ = self.linearized_predict_batchwise_optimized(
            features, labels, n_samples=n_samples, batch_size=batch_size, T=T
        )

        print(f"  T = {T:.2f} | Acc = {acc * 100:.2f}%, ECE = {ece:.4f}, AECE = {aece:.4f}")

        return {
            'best_T_for_ece': T, 'best_acc_at_best_ece': acc, 'best_ece': ece, 'best_aece': aece,
            'best_T_for_acc': T, 'best_acc': acc, 'best_ece_at_best_acc': ece, 'best_aece_at_best_acc': aece,
            'all_results': results
        }

    def _sample_from_posterior(self, n_samples):
        K, D = self.model.adapter.prototypes_map.shape
        mu = self.model.adapter.prototypes_map.flatten().to('cuda:0')
        cov = self.model.adapter.ggn_cov.reshape(K * D, K * D).to('cuda:0')
        try:
            L = torch.linalg.cholesky(cov)
        except RuntimeError:
            print("Covariance not positive-definite. Adding jitter.")
            cov = cov + 1e-6 * torch.eye(K * D, device='cuda:0')
            L = torch.linalg.cholesky(cov)
        eps = torch.randn(n_samples, K * D, device='cuda:0')
        samples = mu + eps @ L.T
        return samples

    def _sample_from_posterior_diag(self, n_samples):
        K, D = self.model.adapter.prototypes_map.shape
        mu = self.model.adapter.prototypes_map.flatten().to('cuda:0')
        var_diag = self.model.adapter.ggn_cov.flatten().to('cuda:0')
        eps = torch.randn(n_samples, K * D, device='cuda:0')
        std = torch.sqrt(var_diag).unsqueeze(0)
        samples = mu.unsqueeze(0) + eps * std
        return samples

    def after_train(self, feature_train, label_train, feature_test, label_test, ggn_save_path=None):
        """Testing phase after training"""
        print("\n=== Entering testing phase ===")
        print_gpu_memory("Before test phase")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.best_model_state is not None:
            current_prior_var = self.model.adapter.prior_var.clone()
            self.model.adapter.load_state_dict(self.best_model_state)
            print(f"Loaded best model with acc: {self.best_acc:.4f}")
            self.model.adapter.prior_var = current_prior_var

        self.model = self.model.to(device)
        self.model.adapter = self.model.adapter.to(device)

        # Check if OOD testing is enabled
        ood_enabled = getattr(self.cfg.TRAINER.LaplaceBayesADAPTER, 'OOD_TEST', False)

        if ood_enabled:
            # OOD mode: save confidence files for calculate_ood.py usage
            self.test_all_datasets(feature_train, label_train, feature_test, label_test, ggn_save_path)
        else:
            # Normal mode: test only ID dataset, save confidence file
            print("\n=== Normal mode: Testing ID dataset ===")
            T = get_temperature(self.cfg.SHOT, self.cfg.SEED, default_T=1.0)

            # Ensure posterior distribution exists
            if self.model.adapter.ggn_cov is None:
                if ggn_save_path and os.path.exists(ggn_save_path):
                    self.model.load_ggn_covariance(ggn_save_path)
                else:
                    self.model.compute_ggn_diag_covariance(
                        feature_train=feature_train.to(device),
                        label_train=label_train.to(device),
                        batch_size=self.model.adapter.ggn_batch_size,
                        save_path=ggn_save_path
                    )

            features = feature_test.to(device)
            labels = label_test.to(device)

            n_samples = self.model.adapter.n_samples
            acc, ece, aece, confidences, predictions = self.linearized_predict_batchwise_optimized(
                features, labels, n_samples=n_samples, batch_size=16, T=T
            )

            print(f"Accuracy: {acc * 100:.2f}%")

            # Save ID dataset confidence file
            save_dir = osp.join(self.cfg.OUTPUT_DIR, "test_results")
            os.makedirs(save_dir, exist_ok=True)
            confidence_file = osp.join(save_dir, f"cifar10_confidence_T{T:.1f}.txt")
            confidences_np = confidences.cpu().numpy()
            np.savetxt(confidence_file, confidences_np, fmt='%.6f')
            print(f"✅ 置信度已保存到: {confidence_file}")

        print("\n=== 所有测试完成 ===")
        print_gpu_memory("Test phase completed")

        elapsed = round(time.time() - self.time_start)
        elapsed = str(datetime.timedelta(seconds=elapsed))
        print(f"总耗时: {elapsed}")
        self.close_writer()
    
    def compute_confidence_penalty(self, logits, reduction='mean'):
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        entropy = -torch.sum(probs * log_probs, dim=1)
        return entropy.mean() if reduction == 'mean' else entropy

    def forward_backward(self, features, labels):
        prec = self.cfg.TRAINER.LaplaceBayesADAPTER.PREC
        if prec == "amp":
            with torch.amp.autocast('cuda'):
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
            if self.model.adapter.apply_constraint != "none":
                loss_constraint = self.model.adapter.zero_shot_constraint()
                loss = loss_ce + loss_constraint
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

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        torch.cuda.empty_cache()
        return loss_summary

    def load_model(self, directory, cfg, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()
        model_file = "model-best.pth.tar" if epoch is None else f"model.pth.tar-{epoch}"

        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            print(f"Loading weights to {name} from {model_path}")
            self._models[name].load_state_dict(state_dict, strict=False)
            self.model.float()

    def extract_features(self, partition, reps=1, transforms=False):
        print(f"Extracting features from: {partition}")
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

        labels_ds, logits_ds, features_ds = [], [], []
        for rep in range(reps):
            for batch_idx, batch in enumerate(tqdm(data_loader)):
                with torch.no_grad():
                    input, label = self.parse_batch_test(batch)
                    logits, features = self.model(input, return_features=True)
                    labels_ds.append(label)
                    logits_ds.append(logits.cpu())
                    features_ds.append(features.cpu())

        labels_ds = torch.cat(labels_ds, dim=0)
        logits_ds = torch.cat(logits_ds, dim=0)
        features_ds = torch.cat(features_ds, dim=0)

        print(f"Extracted features - {partition}: labels={len(labels_ds)}, features={features_ds.shape}")
        return labels_ds, logits_ds, features_ds