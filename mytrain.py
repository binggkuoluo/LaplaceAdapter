import torch
import trainers
import multiprocessing
import sys

sys.path.insert(0, "/root/autodl-tmp/Dasslpytorch")

from dassl.utils import setup_logger, set_random_seed, collect_env_info
from dassl.config import get_cfg_default
from dassl.engine import build_trainer

import datasets.oxford_pets
import datasets.oxford_flowers
import datasets.fgvc_aircraft
import datasets.dtd
import datasets.eurosat
import datasets.stanford_cars
import datasets.food101
import datasets.sun397
import datasets.caltech101
import datasets.ucf101
import datasets.imagenet

from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
torch.backends.cuda.matmul.allow_tf32 = False


def print_args(args, cfg):
    print("***************")
    print("** Arguments **")
    print("***************")
    for key, value in args.items():
        print(f"{key}: {value}")
    print("************")
    print("** Config **")
    print("************")
    print(cfg)


def reset_cfg(cfg, args):
    if args.get('root'):
        cfg.DATASET.ROOT = args['root']

    if args.get('output_dir'):
        cfg.OUTPUT_DIR = args['output_dir']

    if args.get('resume'):
        cfg.RESUME = args['resume']

    if args.get('seed'):
        cfg.SEED = args['seed']

    if args.get('source_domains'):
        cfg.DATASET.SOURCE_DOMAINS = args['source_domains']

    if args.get('target_domains'):
        cfg.DATASET.TARGET_DOMAINS = args['target_domains']

    if args.get('transforms'):
        cfg.INPUT.TRANSFORMS = args['transforms']

    if args.get('trainer'):
        cfg.TRAINER.NAME = args['trainer']

    if args.get('backbone'):
        cfg.MODEL.BACKBONE.NAME = args['backbone']

    if args.get('head'):
        cfg.MODEL.HEAD.NAME = args['head']

    if args.get('num_shots'):
        cfg.SHOT = args['num_shots']

    if args.get('dataset'):
        cfg.DATASET_NAME = args['dataset']


def extend_cfg(cfg, flag, num_shots=1, ood_test=False):
    from yacs.config import CfgNode as CN

    if flag == 'ADAPTER':
        cfg.TRAINER.ADAPTER = CN()
        cfg.TRAINER.ADAPTER.INIT = "ZS"
        cfg.TRAINER.ADAPTER.CONSTRAINT = "l2"
        cfg.TRAINER.ADAPTER.ENHANCED_BASE = "none"
        cfg.TRAINER.ADAPTER.PREC = "fp16"
        cfg.TRAINER.ADAPTER.OOD_TEST = ood_test

        cfg.DATASET.SUBSAMPLE_CLASSES = "all"
        cfg.DATASET.NUM_SHOTS = num_shots

    if flag == 'BayesADAPTER':
        cfg.TRAINER.BayesADAPTER = CN()

        # ==================== Basic Configuration ====================
        # Initialization method: "GAUSSIAN_PER_CLASS", "ZS", "RANDOM", "TR", "ClipA", "TipA", "CrossModal"
        cfg.TRAINER.BayesADAPTER.INIT = "GAUSSIAN_PER_CLASS"

        # Constraint type: "kl", "l2", "cosine", "none"
        cfg.TRAINER.BayesADAPTER.CONSTRAINT = "kl"

        # Whether to use enhanced text encoder: "none" or pretrained weight path
        cfg.TRAINER.BayesADAPTER.ENHANCED_BASE = "none"

        # Precision mode: "fp16", "fp32", "amp"
        cfg.TRAINER.BayesADAPTER.PREC = "fp16"

        # Whether to enable OOD testing: True/False
        cfg.TRAINER.BayesADAPTER.OOD_TEST = ood_test

        # ==================== Data Augmentation Configuration ====================
        # Whether to use data augmentation (resampling during feature extraction)
        cfg.TRAINER.BayesADAPTER.AUGMENTATIONS = True

        # Number of repetitions during feature extraction (number of data augmentations)
        cfg.TRAINER.BayesADAPTER.EPOCHS_AUGMENTATION = 20

        # ==================== KL Annealing Configuration ====================
        # Initial KL divergence weight
        cfg.TRAINER.BayesADAPTER.KL_WEIGHT_INIT = 0.0

        # Epoch to start annealing (KL weight is 0 before this)
        cfg.TRAINER.BayesADAPTER.ANNEAL_START_EPOCH = 20

        # Total training epochs
        cfg.TRAINER.BayesADAPTER.TOTAL_EPOCHS = 300

        # ==================== Bayesian Sampling Configuration ====================
        # Number of MC samples (used during training and prediction)
        cfg.TRAINER.BayesADAPTER.N_SAMPLES = 50

        # ==================== Gaussian Prior/Posterior Configuration ====================
        # Prior standard deviation (controls dispersion of prior distribution)
        cfg.TRAINER.BayesADAPTER.PRIOR_SIGMA_INIT = 0.01

        # Initial posterior standard deviation (initial uncertainty of variational distribution)
        cfg.TRAINER.BayesADAPTER.POSTERIOR_SIGMA_INIT = 0.01

        # ==================== Adapter-Specific Parameters ====================
        # TaskRes adapter alpha (residual scaling coefficient)
        cfg.TRAINER.BayesADAPTER.TR_ALPHA = 0.5

        # CLIP-Adapter ratio (visual feature residual ratio)
        cfg.TRAINER.BayesADAPTER.CLIPA_RATIO = 0.2

        # TIP-Adapter beta (affinity scaling parameter)
        cfg.TRAINER.BayesADAPTER.TIP_BETA = 1.0

        # TIP-Adapter alpha (cache logits scaling coefficient)
        cfg.TRAINER.BayesADAPTER.TIP_ALPHA = 1.0

        # ==================== Dataset Configuration ====================
        # Class subsampling: "all" means use all classes
        cfg.DATASET.SUBSAMPLE_CLASSES = "all"

        # Few-shot number
        cfg.DATASET.NUM_SHOTS = num_shots

    if flag == 'LaplaceBayesADAPTER':
        cfg.TRAINER.LaplaceBayesADAPTER = CN()

        # ==================== Basic Configuration ====================
        # Initialization method: "ZS" (Zero-Shot), "RANDOM"
        cfg.TRAINER.LaplaceBayesADAPTER.INIT = "ZS"

        # Constraint type: "none", "l2", "cosine"
        cfg.TRAINER.LaplaceBayesADAPTER.CONSTRAINT = "none"

        # Whether to use enhanced text encoder: "none" or pretrained weight path
        cfg.TRAINER.LaplaceBayesADAPTER.ENHANCED_BASE = "none"

        # Precision mode: "fp16", "fp32", "amp"
        cfg.TRAINER.LaplaceBayesADAPTER.PREC = "fp16"

        # Whether to enable OOD testing: True/False
        cfg.TRAINER.LaplaceBayesADAPTER.OOD_TEST = ood_test

        # ==================== Data Augmentation Configuration ====================
        # Whether to use data augmentation (resampling during feature extraction)
        cfg.TRAINER.LaplaceBayesADAPTER.AUGMENTATIONS = True

        # Number of repetitions during feature extraction (number of data augmentations)
        cfg.TRAINER.LaplaceBayesADAPTER.EPOCHS_AUGMENTATION = 20

        # ==================== Bayesian Sampling Configuration ====================
        # Number of MC samples (for uncertainty estimation in Bayesian prediction)
        cfg.TRAINER.LaplaceBayesADAPTER.N_SAMPLES = 50

        # ==================== GGN (Generalized Gauss-Newton) Computation Configuration ====================
        # Batch size for GGN computation (reduce if GPU memory is insufficient)
        cfg.TRAINER.LaplaceBayesADAPTER.GGN_BATCH_SIZE = 8

        # Prior variance (controls regularization strength of posterior distribution)
        cfg.TRAINER.LaplaceBayesADAPTER.PRIOR_VAR = 0.0001

        # Quantile for clipping GGN diagonal elements (for numerical stability)
        cfg.TRAINER.LaplaceBayesADAPTER.GGN_CLIP_QUANTILE = 0.95

        # Gradient clipping threshold (prevents gradient explosion)
        cfg.TRAINER.LaplaceBayesADAPTER.GGN_GRAD_CLIP_NORM = 20.0

        # Posterior mean update coefficient (controls adjustment magnitude from MAP to posterior)
        cfg.TRAINER.LaplaceBayesADAPTER.GGN_UPDATE_COEF = 0.1

        # ==================== Dataset Configuration ====================
        # Class subsampling: "all" means use all classes
        cfg.DATASET.SUBSAMPLE_CLASSES = "all"

        # Few-shot number
        cfg.DATASET.NUM_SHOTS = num_shots


def setup_cfg(args):
    cfg = get_cfg_default()

    # Get ood_test parameter, default is False
    ood_test = args.get('ood_test', False)

    extend_cfg(cfg, flag=args['trainer'], num_shots=args['num_shots'], ood_test=ood_test)

    if args.get('dataset_config_file'):
        cfg.merge_from_file(args['dataset_config_file'])

    if args.get('config_file'):
        cfg.merge_from_file(args['config_file'])

    reset_cfg(cfg, args)

    cfg.merge_from_list(args.get('opts', []))

    # Set sampler based on trainer type
    trainer_name = cfg.TRAINER.NAME
    if trainer_name == 'ADAPTER':
        if "TipA" in cfg.TRAINER.ADAPTER.INIT:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "SequentialSampler"
        else:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "RandomSampler"
    elif trainer_name == 'BayesADAPTER':
        if "TipA" in cfg.TRAINER.BayesADAPTER.INIT:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "SequentialSampler"
        else:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "RandomSampler"
    elif trainer_name == 'LaplaceBayesADAPTER':
        if "TipA" in cfg.TRAINER.LaplaceBayesADAPTER.INIT:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "SequentialSampler"
        else:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "RandomSampler"

    cfg.freeze()
    return cfg


def main(args):
    cfg = setup_cfg(args)
    if cfg.SEED >= 0:
        print("Setting fixed seed: {}".format(cfg.SEED))
        set_random_seed(cfg.SEED)
    setup_logger(cfg.OUTPUT_DIR)

    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True

    print_args(args, cfg)

    trainer = build_trainer(cfg)

    # Evaluation flow
    if args.get('eval_only', False):
        trainer.load_model(args.get('model_dir', ''), cfg, epoch=args.get('load_epoch'))
        trainer.test()
        return

    # Training flow
    if not args.get('no_train', False):
        trainer.train()


if __name__ == "__main__":
    for shot in [1]:
        for seed in [1]:
            ood_test = True

            dataset = "cifar10"
            dataset_config_file = f"configs/datasets/{dataset}.yaml"
            ood_suffix = "_OOD" if ood_test else ""

            # ========== Select Trainer ==========
            trainer_name = "LaplaceBayesADAPTER"  # Options: ADAPTER, BayesADAPTER, LaplaceBayesADAPTER

            # ========== Set opts based on trainer type ==========
            base_opts = [
                'OPTIM.LR', 0.1,
                'OPTIM.MAX_EPOCH', 5,
                'OPTIM.MOMENTUM', 0.9,
                'OPTIM.WEIGHT_DECAY', 0.0,
                'OPTIM.LR_SCHEDULER', 'cosine',
                'OPTIM.WARMUP_EPOCH', 100,
                'OPTIM.WARMUP_TYPE', 'linear',
                'OPTIM.WARMUP_CONS_LR', 1e-5,
                'OPTIM.WARMUP_RECOUNT', True,
                'DATALOADER.TRAIN_X.BATCH_SIZE', 256,
                'DATALOADER.TEST.BATCH_SIZE', 500,
                'DATALOADER.NUM_WORKERS', 8
            ]

            if trainer_name == "BayesADAPTER":
                trainer_opts = [
                    'TRAINER.BayesADAPTER.EPOCHS_AUGMENTATION', 20,
                    'TRAINER.BayesADAPTER.ANNEAL_START_EPOCH', 20,
                    'TRAINER.BayesADAPTER.TOTAL_EPOCHS', 300,
                    'TRAINER.BayesADAPTER.N_SAMPLES', 50,
                    'TRAINER.BayesADAPTER.PRIOR_SIGMA_INIT', 0.01,
                    'TRAINER.BayesADAPTER.POSTERIOR_SIGMA_INIT', 0.01,
                ]
            elif trainer_name == "LaplaceBayesADAPTER":
                trainer_opts = [
                    'TRAINER.LaplaceBayesADAPTER.EPOCHS_AUGMENTATION', 20,
                    'TRAINER.LaplaceBayesADAPTER.N_SAMPLES', 50,
                    'TRAINER.LaplaceBayesADAPTER.GGN_BATCH_SIZE', 8,
                    'TRAINER.LaplaceBayesADAPTER.PRIOR_VAR', 0.0001,
                    'TRAINER.LaplaceBayesADAPTER.GGN_CLIP_QUANTILE', 0.95,
                    'TRAINER.LaplaceBayesADAPTER.GGN_GRAD_CLIP_NORM', 20.0,
                    'TRAINER.LaplaceBayesADAPTER.GGN_UPDATE_COEF', 0.1,
                ]
            else:  # ADAPTER
                trainer_opts = []

            all_opts = base_opts + trainer_opts

            args = {
                'dataset': dataset,
                'root': "/root/autodl-tmp/LA/data",
                'num_shots': shot,
                'output_dir': f"{trainer_name}/FINAL/debug/{dataset}/SGD_lr1e-1_B256_ep300/kl/{shot}shots/{seed}seed{ood_suffix}",
                'resume': "",
                'seed': seed,
                'source_domains': ['source_domain1', 'source_domain2'],
                'target_domains': ['target_domain1', 'target_domain2'],
                'transforms': ["random_resized_crop", "random_flip", "normalize"],
                'config_file': "configs/trainers/SGD_lr1e-1_B256_ep300.yaml",
                'dataset_config_file': dataset_config_file,
                'trainer': trainer_name,  # Use variable
                'backbone': "RN50",
                'head': "",
                'eval_only': False,
                'model_dir': "",
                'load_epoch': None,
                'no_train': False,
                'enhanced_base': "none",
                'ood_test': ood_test,
                'opts': all_opts,  # Use merged opts
                'TRAIN': {'PRINT_FREQ': 5}
            }

            main(args)