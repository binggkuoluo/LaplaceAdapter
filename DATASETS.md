# Dataset Preparation Guide

> **Acknowledgement & Source Attribution**
>
> This document (including dataset list, download links, directory structure, data splits, etc.) strictly follows the data processing approach of the CLAP project.
>
> We adopt the same dataset collection and preprocessing protocol to ensure fair comparison and reproducibility.
>
> Original sources:
> - CLAP
> - Dassl.pytorch
> - CoOp
>
> Citation:
> ```bibtex
> @inproceedings{clap24,
>     title={A Closer Look at the Few-Shot Adaptation of Large Vision-Language Models},
>     author={Julio Silva-Rodríguez and Sina Hajimiri and Ismail Ben Ayed and Jose Dolz},
>     booktitle={CVPR},
>     year={2024}
> }
> ```

---

## 1. Overview

This project supports two experimental settings:

1. Few-shot image classification  
2. Out-of-Distribution (OOD) detection  

⚠️ These two settings use different data pipelines.

---

## 2. Few-shot Classification Datasets

Supported datasets:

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

---

## 3. Directory Structure

We recommend organizing datasets under a root directory `$DATA`:

```
$DATA/
|–– imagenet/
|–– caltech-101/
|–– oxford_pets/
|–– stanford_cars/
|–– oxford_flowers/
|–– food-101/
|–– fgvc_aircraft/
|–– sun397/
|–– dtd/
|–– eurosat/
|–– ucf101/
```

---

## 4. Dataset Preparation (Few-shot)

### ImageNet

```
imagenet/
|–– images/
|   |–– train/ # contains 1,000 folders like n01440764, n01443537, etc.
|   |–– val/
```

---

### Caltech101

```
caltech-101/
|–– 101_ObjectCategories/
|–– split_zhou_Caltech101.json
```

---

### OxfordPets

```
oxford_pets/
|–– images/
|–– annotations/
|–– split_zhou_OxfordPets.json
```

---

### StanfordCars

```
stanford_cars/
|–– cars_train/
|–– cars_test/
|–– devkit/
|–– split_zhou_StanfordCars.json
```

---

### Flowers102

```
oxford_flowers/
|–– jpg/
|–– imagelabels.mat
|–– cat_to_name.json
|–– split_zhou_OxfordFlowers.json
```

---

### Food101

```
food-101/
|–– images/
|–– meta/
|–– split_zhou_Food101.json
```

---

### FGVCAircraft

```
fgvc_aircraft/
|–– images/
```

---

### SUN397

```
sun397/
|–– SUN397/
|–– split_zhou_SUN397.json
```

---

### DTD

```
dtd/
|–– images/
|–– split_zhou_DescribableTextures.json
```

---

### EuroSAT

```
eurosat/
|–– 2750/
|–– split_zhou_EuroSAT.json
```

---

### UCF101

```
ucf101/
|–– UCF-101-midframes/
|–– split_zhou_UCF101.json
```

---

## 5. OOD Detection Setting

### Experimental Setup

- Training (ID): CIFAR-10 (full training set)
- Testing (ID): CIFAR-10 test set
- OOD datasets:
  - TinyImageNet
  - LSUN
  - DTD
  - SUN
  - Oxford Flowers
  - iNaturalist

⚠️ Important:

- num_shots is NOT used in OOD experiments  
- CIFAR-10 uses the full dataset  
- Data preprocessing is fixed in code  

---

## 6. OOD Detection Datesets

**Image Datasets:**  
All the OOD  datasets used in this work are available for download [here](<https://drive.google.com/drive/folders/1O5R12sSX2Biu7qXZkh9jlG7HXJh-IIci?usp=sharing>). Please download and extract the files into the `/data` directory located in the root folder of the project.  After extraction, the directory structure should appear as follows:
```
./data
├── cifar10-data
├── svhn-data
├── cifar100-data
├── eurosat-data
├── ...
├── cifar10-data.zip
├── svhn-data.zip
├── cifar100-data.zip
├── eurosat-data.zip
├── ...
├── imagenet-data.zip
├── ...
```
---
For each dataset, our data processing script is as follows:

**Note**: You only need to run the files under `ood_preprocess` to generate the corresponding folders. The subsequent code will automatically process the data via configuration files.
### Cifar10
```
ood_preprocess/cifar_10_organized.py
datasets/cifar10.py
```
---
### TinyImageNet
```
datasets/imangenetood.py
```

### LSUN
```
datasets/Lsun.py
```

### DTD (OOD)

```
ood_preprocess/dtd_ood_organized.py
datasets/dtdood.py
```

### SUN (OOD)

```
ood_preprocess/SUN_organized.py
datasets/sunood.py
```

### Oxford Flowers (OOD)

```
datasets/oxflowersood.py
```

### iNaturalist

```
datasets/iNaturallist.py
```



## 8. Feature Extraction

During evaluation:

- Images are passed through the CLIP image encoder
- Features are saved as:

```
features.pt
```

Contents:

- id_features
- ood_features
- id_labels
- ood_labels

---

## 9. OOD Evaluation

Run:

```
python calculate_ood.py
```

Metrics:

- TNR95
- AUROC
- Detection Accuracy
- AUPR (In / Out)

---

## 10. Notes

- Few-shot and OOD pipelines are independent  
- Dataset paths must match configs  
- Refer to `datasets/` for exact implementation details  