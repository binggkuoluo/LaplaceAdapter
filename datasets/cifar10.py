import os
from torchvision import datasets, transforms
from torch.utils.data import Dataset
from dassl.data.datasets import DATASET_REGISTRY, Datum
import torch
from PIL import Image

class Cifar10Dataset(Dataset):
    def __init__(self, cfg, train=True):
        # 获取配置文件中的 ROOT 路径
        root = os.path.abspath(os.path.expanduser(
            cfg.DATASET.ROOT)) if cfg.DATASET.ROOT else "/root/autodl-tmp/LA/data"
        
        # 数据组织的路径
        self.data_root = os.path.join(root, 'cifar-10-organized')
        
        # CIFAR-10 类别名称
        self.classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                        'dog', 'frog', 'horse', 'ship', 'truck']
        self.num_classes = len(self.classes)
        
        # 创建类别到索引的映射
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # 数据预处理（保持与之前一致）
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 加载数据
        self.data = []
        self.targets = []
        
        for class_name in self.classes:
            class_dir = os.path.join(self.data_root, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            label = self.class_to_idx[class_name]
            
            # 获取该类别下的所有图像
            for img_name in sorted(os.listdir(class_dir)):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    # 根据 train 参数筛选训练集或测试集
                    if train and not img_name.startswith('test_'):
                        img_path = os.path.join(class_dir, img_name)
                        self.data.append(img_path)
                        self.targets.append(label)
                    elif not train and img_name.startswith('test_'):
                        img_path = os.path.join(class_dir, img_name)
                        self.data.append(img_path)
                        self.targets.append(label)
        
        print(f"Loaded {len(self.data)} {'training' if train else 'test'} samples from {self.data_root}")
        
        # 为了兼容原有代码，设置 root 属性
        self.root = root
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = self.targets[idx]
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label


@DATASET_REGISTRY.register()
class Cifar10(Dataset):
    def __init__(self, cfg):
        # 创建训练集和测试集实例
        self.dataset_train = Cifar10Dataset(cfg, train=True)
        self.dataset_test = Cifar10Dataset(cfg, train=False)
        
        # 将 dataset_train 和 dataset_test 赋值给 self.dataset
        # 为了保持你原有的代码结构，这里需要创建一个包含 train_data 和 test_data 的对象
        class DatasetWrapper:
            def __init__(self, train_dataset, test_dataset):
                self.train_data = train_dataset
                self.test_data = test_dataset
                self.num_classes = train_dataset.num_classes
                self.classes = train_dataset.classes
                self.lab2cname = {i: train_dataset.classes[i] for i in range(train_dataset.num_classes)}
                self.classnames = train_dataset.classes
        
        self.dataset = DatasetWrapper(self.dataset_train, self.dataset_test)

        # 获取训练集并转换为 Datum 实例
        self.train_x = []
        for idx, (image, label) in enumerate(self.dataset.train_data):
            # 获取图像路径
            img_path = self.dataset.train_data.data[idx]
            class_name = self.dataset.train_data.classes[label]
            self.train_x.append(Datum(
                impath=img_path,
                label=label,
                classname=class_name
            ))

        # 获取测试集并转换为 Datum 实例
        self.test_data = []
        for idx, (image, label) in enumerate(self.dataset.test_data):
            img_path = self.dataset.test_data.data[idx]
            class_name = self.dataset.test_data.classes[label]
            self.test_data.append(Datum(
                impath=img_path,
                label=label,
                classname=class_name
            ))

        # 为 train_u 提供默认值
        self.train_u = None

        # 划分验证集
        self.val_size = 5000
        if self.val_size < len(self.train_x):
            self.train_x, self.val = torch.utils.data.random_split(
                self.train_x,
                [len(self.train_x) - self.val_size, self.val_size]
            )
        else:
            self.val = []

        # 设置数据集属性
        self.train_data = self.train_x
        self.val_data = self.val
        self.test = self.test_data

        # 确保在 DataManager 中使用 num_classes 和 lab2cname
        self.num_classes = self.dataset.num_classes
        self.lab2cname = self.dataset.lab2cname
        self.classnames = self.dataset.classnames
        
        print(f"CIFAR-10 dataset initialized:")
        print(f"  - Training samples: {len(self.train_x)}")
        print(f"  - Validation samples: {len(self.val)}")
        print(f"  - Test samples: {len(self.test)}")