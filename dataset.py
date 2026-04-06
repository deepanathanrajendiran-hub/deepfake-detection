import os
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
import random

class DeepfakeDataset(Dataset):
    def __init__(self, real_dirs, fake_dirs, transform=None, max_samples=None):
        """
        Args:
            real_dirs: list of directories containing real images
            fake_dirs: list of directories containing fake images
            transform: image transforms
            max_samples: limit samples per class for balancing
        """
        self.transform = transform
        self.samples = []
        
        # Collect real images (label=0)
        real_images = []
        for real_dir in real_dirs:
            if os.path.exists(real_dir):
                for ext in ['*.jpg', '*.png', '*.jpeg']:
                    real_images.extend(list(Path(real_dir).rglob(ext)))
        
        # Collect fake images (label=1)
        fake_images = []
        for fake_dir in fake_dirs:
            if os.path.exists(fake_dir):
                for ext in ['*.jpg', '*.png', '*.jpeg']:
                    fake_images.extend(list(Path(fake_dir).rglob(ext)))
        
        # Balance classes
        if max_samples:
            real_images = random.sample(real_images, min(len(real_images), max_samples))
            fake_images = random.sample(fake_images, min(len(fake_images), max_samples))
        
        # Create samples list
        for img_path in real_images:
            self.samples.append((str(img_path), 0))
        for img_path in fake_images:
            self.samples.append((str(img_path), 1))
        
        random.shuffle(self.samples)
        print(f"Dataset: {len(real_images)} real, {len(fake_images)} fake = {len(self.samples)} total")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            # Return a random other sample if image fails to load
            return self.__getitem__(random.randint(0, len(self.samples)-1))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(split='train'):
    """Get transforms for training/validation"""
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])


def get_dataloaders(batch_size=32, num_workers=4):
    """Create train/val/test dataloaders"""
    
    # Paths
    kaggle_base = "/workspace/deepfake-detection/data/real_vs_fake/real-vs-fake"
    ff_base = "/workspace/deepfake-detection/data/ff_frames"
    
    # Training data
    train_real_dirs = [
        f"{kaggle_base}/train/real",
        f"{ff_base}/real"
    ]
    train_fake_dirs = [
        f"{kaggle_base}/train/fake",
        f"{ff_base}/fake"
    ]
    
    # Validation data
    val_real_dirs = [f"{kaggle_base}/valid/real"]
    val_fake_dirs = [f"{kaggle_base}/valid/fake"]
    
    # Test data
    test_real_dirs = [f"{kaggle_base}/test/real"]
    test_fake_dirs = [f"{kaggle_base}/test/fake"]
    
    # Create datasets
    train_dataset = DeepfakeDataset(
        train_real_dirs, train_fake_dirs,
        transform=get_transforms('train'),
        max_samples=50000  # Balance to 50K per class
    )
    
    val_dataset = DeepfakeDataset(
        val_real_dirs, val_fake_dirs,
        transform=get_transforms('val'),
        max_samples=5000
    )
    
    test_dataset = DeepfakeDataset(
        test_real_dirs, test_fake_dirs,
        transform=get_transforms('val'),
        max_samples=5000
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=32)
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test one batch
    images, labels = next(iter(train_loader))
    print(f"\nBatch shape: {images.shape}")
    print(f"Labels: {labels[:10]}")
