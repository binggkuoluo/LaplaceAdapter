# LaplaceAdapter: Laplace-Based Bayesian Fine-tuning for Vision-Language Models

The official implementation of *LaplaceAdapter: Laplace-Based Bayesian Fine-tuning for Vision-Language Models*.  


---

## Overview

Vision-Language Models (VLMs) like CLIP excel at zero-shot recognition, but adapting them to downstream tasks often requires fine-tuning. Parameter-efficient methods such as adapters mitigate overfitting, yet they typically lack well-calibrated uncertainty estimates—critical for safety-sensitive applications. Existing Bayesian adapters based on variational inference (VI) provide posterior approximations but often suffer from suboptimal calibration in few-shot settings and are rarely evaluated for out-of-distribution (OOD) detection.

To address these limitations, we propose **LaplaceAdapter (LA)**, a Bayesian adapter framework that leverages Laplace approximation with local linearization to achieve robust and well-calibrated uncertainty estimation in few-shot scenarios.

---

## Key Contributions

- **Bayesian adapter framework with Laplace-based posterior**  
  We introduce a Laplace-based posterior with local linearization to improve uncertainty estimation in few-shot learning.

- **Consistent and efficient predictive inference**  
  The predictive function is linearized for both posterior construction and inference, ensuring consistency and efficiency.

- **Strong empirical performance**  
  LA reduces Expected Calibration Error (ECE) by over **45%** while maintaining competitive accuracy, and improves OOD detection by **9.6%** on average.

---

## Installation

This repository requires installing the environment and datasets:

- Follow https://github.com/KaiyangZhou/Dassl.pytorch#installation
- Install dependencies:

```bash
pip install -r requirements.txt
```

- Follow `DATASETS.md` to prepare datasets

---

## Usage

We support two experimental settings:

- Few-shot image classification  
- Out-of-Distribution (OOD) detection  

---

### 1. Few-shot Image Classification

We evaluate few-shot classification performance on 11 datasets:

- ImageNet  
- Caltech101  
- OxfordPets  
- StanfordCars  
- Flowers102  
- Food101  
- FGVCAircraft  
- SUN397  
- DTD  
- EuroSAT  
- UCF101  

#### Configuration

```python
trainer_name = "LaplaceBayesADAPTER"  # or "BayesADAPTER"
ood_test = False
dataset = "caltech101" # or "imageNet","oxford_pets"..., see./datasets
num_shots = 1 # or 2,4,8,16,32
seed = 1 # or 2,3
```

#### Run

```bash
python mytrain.py
```

---

### 2. OOD Detection (CIFAR-10 Setting)

In this setting:

- The model is trained on **CIFAR-10 (full training set)**  
- CIFAR-10 test set is treated as **in-distribution (ID)**  
- Six datasets are used as **OOD**  

#### OOD Datasets

- TinyImageNet  
- LSUN  
- DTD  
- SUN  
- Oxford Flowers  
- iNaturalist  

#### Configuration

```python
trainer_name = "LaplaceBayesADAPTER"  # or "BayesADAPTER"
ood_test = True
```

#### Important Note

- `num_shots` is **NOT used** in OOD experiments  
- CIFAR-10 training uses the **full dataset with fixed preprocessing**  

#### Run

```bash
python mytrain.py
```

Then compute OOD metrics:

```bash
python calculate_ood.py
```

---

### OOD Metrics

We report the following metrics:

- TNR95 (True Negative Rate at 95% TPR)  
- AUROC  
- Detection Accuracy  
- AUPR In  
- AUPR Out  

---

## Repository Structure

```
.
├── mytrain.py                 # Main training script
├── calculate_ood.py           # OOD evaluation script
├── requirements.txt
├── DATASETS.md
├── README.md

├── clip/                      # CLIP model implementation
│   ├── clip.py
│   ├── model.py
│   └── simple_tokenizer.py

├── configs/                   # Configuration files
│   ├── datasets/
│   └── trainers/

├── datasets/                  # Dataset definitions
│   ├── cifar10.py
│   ├── imagenet.py
│   ├── dtd.py
│   └── ...

├── ood_preprocess/                      # OOD detection data preprocessing
│   ├── cifar10_organized.py
│   ├── dtd_ood_organized.py
│   └── SUN_organized.py

├── trainers/                  # Adapter implementations
│   ├── adapters.py
│   ├── Bayesadapters.py
│   └── Bayesadapters_laplace.py

└── data/                      # Dataset storage (user-provided)
```

---

## Experimental Results
We report representative results here for brevity. More comprehensive comparisons 
with additional baselines and datasets can be found in the paper.
### Calibration Performance (Average over 11datasets) 

| Method | Accuracy ↑ | ECE ↓ | AECE ↓ |
|--------|------------|------|--------|
| CLAP (CVPR'24) | 70.18 | 6.59 | 6.57 |
| BA (IJCV'26) | 69.48 | 4.15 | 4.10 |
| **LA (Ours)** | **70.83** | **2.20** | **2.21** |

---

### OOD Detection Performance (Average over 6 datasets)

| Method | TNR95 ↑ | AUC ↑ | Det. Acc ↑ | AUPR In ↑ | AUPR Out ↑ |
|--------|--------|------|------------|-----------|------------|
| BA | 18.26 | 72.81 | 67.92 | 72.80 | 69.66 |
| **LA (Ours)** | **24.17** | **78.78** | **72.65** | **79.71** | **75.07** |

---

## Citation

```bibtex
@article{2026laplaceadapter,
    title={LaplaceAdapter: Laplace-Based Bayesian Fine-tuning for Vision-Language Models},
    author={xxx},
    journal={Engineering Applications of Artificial Intelligence},
    year={2026}
}
```

---

## Acknowledgments

This repository is based on:

- [CLAP (Class adaptive Linear Probing)](https://github.com/jusiro/CLAP)  
- [BayesAdapter](https://link.springer.com/content/pdf/10.1007/s11263-025-02630-0.pdf)
- [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch)

We sincerely thank the authors for their contributions.