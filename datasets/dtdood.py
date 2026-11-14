import os
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
from dassl.data.datasets import DATASET_REGISTRY


class DtdoodDataset(Dataset):
    def __init__(self, cfg):
        root = os.path.abspath(os.path.expanduser(cfg.DATASET.ROOT)) if cfg.DATASET.ROOT else "/root/autodl-tmp/LA/data"
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Correct path: dtd-data directory contains multiple subdirectories
        self.image_dir = os.path.join(root, "dtd-data")
        self.image_paths = []

        # Traverse all subdirectories to collect images
        if os.path.exists(self.image_dir):
            for subdir in os.listdir(self.image_dir):
                subdir_path = os.path.join(self.image_dir, subdir)
                if os.path.isdir(subdir_path):
                    for fname in os.listdir(subdir_path):
                        if fname.endswith(('.jpg', '.png', '.jpeg')):
                            self.image_paths.append(os.path.join(subdir_path, fname))

        print(f"Dtdood: found {len(self.image_paths)} images")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        impath = self.image_paths[idx]
        image = Image.open(impath).convert('RGB')
        image = self.transform(image)
        label = -1  # OOD data has no class label
        return image, label


@DATASET_REGISTRY.register()
class Dtdood:
    """DTD-OOD dataset wrapper"""

    def __init__(self, cfg):
        self.dataset = DtdoodDataset(cfg)
        self.test = self.dataset  # Used for DataLoader
        self.num_classes = 1
        self.lab2cname = {0: "ood_image"}
        self.classnames = ["ood_image"]
        self.train_u = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]