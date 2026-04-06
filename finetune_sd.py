import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import random

from model import DeepfakeDetector

class SDFinetuneDataset(Dataset):
    """Mix SD fakes with some real faces for fine-tuning"""
    def __init__(self, sd_dir, real_dir, transform=None):
        self.transform = transform
        self.samples = []
        
        # SD faces (fake = 1)
        sd_images = list(Path(sd_dir).glob("*.png"))[:400]  # Use 400 for training
        for img in sd_images:
            self.samples.append((str(img), 1))
        
        # Real faces (real = 0)
        real_images = list(Path(real_dir).glob("*.jpg"))[:400]
        for img in real_images:
            self.samples.append((str(img), 0))
        
        random.shuffle(self.samples)
        print(f"Fine-tune dataset: {len(sd_images)} SD fake + {len(real_images)} real")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def finetune():
    device = torch.device('cuda')
    
    # Load best model
    model = DeepfakeDetector(num_classes=2, pretrained=True, freeze_backbone=False)
    checkpoint = torch.load('best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    print(f"Loaded model (AUC: {checkpoint['val_auc']:.4f})")
    
    # Freeze ViT, only train classifier + frequency branch
    model.freeze_vit()
    
    # Dataset
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = SDFinetuneDataset(
        sd_dir="/workspace/deepfake-detection/data/sd_faces",
        real_dir="/workspace/deepfake-detection/data/real_vs_fake/real-vs-fake/train/real",
        transform=transform
    )
    
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
    
    # Optimizer (low LR for fine-tuning)
    optimizer = optim.AdamW([
        {'params': model.freq_branch.parameters(), 'lr': 5e-5},
        {'params': model.classifier.parameters(), 'lr': 5e-5}
    ], weight_decay=0.01)
    
    criterion = nn.CrossEntropyLoss()
    
    # Fine-tune for 3 epochs
    model.train()
    for epoch in range(3):
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in tqdm(loader, desc=f"Epoch {epoch+1}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        print(f"Epoch {epoch+1}: Loss={total_loss/len(loader):.4f}, Acc={correct/total:.4f}")
    
    # Save fine-tuned model
    torch.save({
        'model_state_dict': model.state_dict(),
        'val_auc': checkpoint['val_auc'],
        'finetuned_on': 'stable_diffusion'
    }, 'best_model_finetuned.pth')
    print("Saved fine-tuned model to best_model_finetuned.pth")
    
    # Test on held-out SD faces
    model.eval()
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Test on remaining 100 SD faces
    sd_test = list(Path("/workspace/deepfake-detection/data/sd_faces").glob("*.png"))[400:]
    correct = 0
    
    with torch.no_grad():
        for img_path in sd_test:
            image = Image.open(img_path).convert('RGB')
            tensor = test_transform(image).unsqueeze(0).to(device)
            logits = model(tensor)
            if logits.argmax(dim=1).item() == 1:
                correct += 1
    
    print(f"\n{'='*50}")
    print("POST FINE-TUNING: SD Face Detection")
    print(f"{'='*50}")
    print(f"Test images: {len(sd_test)}")
    print(f"Detected as fake: {correct}")
    print(f"Accuracy: {correct/len(sd_test):.2%}")


if __name__ == "__main__":
    finetune()
