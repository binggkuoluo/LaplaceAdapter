import os
import shutil
from torchvision import datasets

# Set data storage path
root = '/root/autodl-tmp/LA/data/cifar10-data'  # Dataset storage path
new_root = '/root/autodl-tmp/LA/data/cifar-10-organized'  # New path

# Create new folder to store categories
if not os.path.exists(new_root):
    os.makedirs(new_root)

# Load CIFAR-10 dataset
train_data = datasets.CIFAR10(root=root, train=True, download=False)
test_data = datasets.CIFAR10(root=root, train=False, download=False)

# Create a folder for each class
for class_name in train_data.classes:
    class_folder = os.path.join(new_root, class_name)
    if not os.path.exists(class_folder):
        os.makedirs(class_folder)

# Distribute training set images into folders by class
for idx, (image, label) in enumerate(train_data):
    class_name = train_data.classes[label]
    img_filename = f"{idx}.png"  # Assign a new filename to each image
    img_path = os.path.join(new_root, class_name, img_filename)
    image.save(img_path)

# Distribute test set images into folders by class
for idx, (image, label) in enumerate(test_data):
    class_name = test_data.classes[label]
    img_filename = f"test_{idx}.png"  # Assign a new filename to each image
    img_path = os.path.join(new_root, class_name, img_filename)
    image.save(img_path)