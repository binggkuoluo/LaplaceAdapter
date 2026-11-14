import os
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
from dassl.data.datasets import DATASET_REGISTRY


class LsunoodDataset(Dataset):
    def __init__(self, cfg):
        root = os.path.abspath(os.path.expanduser(cfg.DATASET.ROOT)) if cfg.DATASET.ROOT else "/root/autodl-tmp/LA/data"
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.image_dir = os.path.join(root, "SUN-data", "SUN")
        
        if not os.path.exists(self.image_dir):
            alternatives = [
                os.path.join(root, "SUN-data"),
                os.path.join(root, "SUN"),
                os.path.join(root, "sun"),
            ]
            for alt in alternatives:
                if os.path.exists(alt):
                    self.image_dir = alt
                    break
        
        self.image_paths = []
        if os.path.exists(self.image_dir):
            for fname in os.listdir(self.image_dir):
                if fname.endswith(('.jpg', '.png', '.jpeg')):
                    self.image_paths.append(os.path.join(self.image_dir, fname))
        
        self.image_paths.sort()
        print(f"Lsunood: found {len(self.image_paths)} images")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        impath = self.image_paths[idx]
        image = Image.open(impath).convert('RGB')
        image = self.transform(image)
        label = -1
        return image, label


@DATASET_REGISTRY.register()
class Lsunood:
    def __init__(self, cfg):
        self.dataset = LsunoodDataset(cfg)
        self.test = self.dataset
        self.num_classes = 1
        self.lab2cname = {0: "ood_image"}
        self.classnames = ["ood_image"]
        self.train_u = None
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        return self.dataset[idx]