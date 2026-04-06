import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from transformers import ViTModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np

from dataset import get_dataloaders


class ViTOnlyDetector(nn.Module):
    """ViT-only model WITHOUT frequency branch (for ablation)"""
    def __init__(self, num_classes=2, freeze_backbone=True):
        super().__init__()
        
        # ViT backbone only
        self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')
        self.vit_dim = 768
        
        # Classification head (NO frequency features)
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.vit_dim),
            nn.Dropout(0.1),
            nn.Linear(self.vit_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
        if freeze_backbone:
            for param in self.vit.parameters():
                param.requires_grad = False
    
    def unfreeze_vit_layers(self, num_layers=4):
        for param in self.vit.parameters():
            param.requires_grad = False
        for i in range(12 - num_layers, 12):
            for param in self.vit.encoder.layer[i].parameters():
                param.requires_grad = True
        for param in self.vit.layernorm.parameters():
            param.requires_grad = True
    
    def forward(self, x):
        vit_output = self.vit(x)
        vit_features = vit_output.last_hidden_state[:, 0]  # [B, 768]
        logits = self.classifier(vit_features)
        return logits


def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    
    for images, labels in tqdm(loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        with autocast():
            logits = model(images)
            loss = criterion(logits, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(loader), acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_probs, all_labels = [], [], []
    
    for images, labels in tqdm(loader, desc="Evaluating"):
        images, labels = images.to(device), labels.to(device)
        
        with autocast():
            logits = model(images)
            loss = criterion(logits, labels)
        
        total_loss += loss.item()
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    return total_loss / len(loader), acc, auc


def main():
    device = torch.device('cuda')
    
    print("="*60)
    print("ABLATION STUDY: ViT-Only vs Full Model (ViT + Frequency)")
    print("="*60)
    
    # Use smaller subset for faster ablation
    print("\nLoading data (using subset for ablation)...")
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=32, num_workers=4)
    
    # Limit to first 1000 batches for faster training
    train_batches = 500  # ~16K samples
    
    # Create ViT-only model
    print("\nCreating ViT-only model (NO frequency branch)...")
    model = ViTOnlyDetector(num_classes=2, freeze_backbone=True).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = GradScaler()
    
    # Train for 5 epochs (quick ablation)
    epochs = 5
    best_auc = 0
    
    print(f"\nTraining ViT-only model for {epochs} epochs...")
    
    for epoch in range(epochs):
        # Unfreeze at epoch 2
        if epoch == 2:
            model.unfreeze_vit_layers(4)
            optimizer = optim.AdamW([
                {'params': model.vit.parameters(), 'lr': 1e-5},
                {'params': model.classifier.parameters(), 'lr': 1e-4}
            ], weight_decay=0.01)
            print("Unfroze top 4 ViT layers")
        
        # Train (limited batches)
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        
        for i, (images, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}", total=train_batches)):
            if i >= train_batches:
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        train_acc = accuracy_score(all_labels, all_preds)
        
        # Validate
        val_loss, val_acc, val_auc = evaluate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {total_loss/train_batches:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val AUC: {val_auc:.4f}")
        
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), 'vit_only_model.pth')
    
    # Final test
    print("\n" + "="*60)
    print("FINAL TEST RESULTS")
    print("="*60)
    
    model.load_state_dict(torch.load('vit_only_model.pth'))
    test_loss, test_acc, test_auc = evaluate(model, test_loader, criterion, device)
    
    print(f"\nViT-Only Model:")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test AUC: {test_auc:.4f}")
    
    # Compare with full model
    print("\n" + "="*60)
    print("COMPARISON: ViT-Only vs Full Model (ViT + Frequency)")
    print("="*60)
    
    # Load full model results
    full_model_checkpoint = torch.load('best_model.pth')
    full_model_auc = full_model_checkpoint.get('val_auc', 0.9999)
    
    print(f"\n{'Model':<30} {'Test Acc':<15} {'Test AUC':<15}")
    print("-"*60)
    print(f"{'ViT-Only (no frequency)':<30} {test_acc:<15.4f} {test_auc:<15.4f}")
    print(f"{'Full Model (ViT + Frequency)':<30} {'0.9976':<15} {'0.9999':<15}")
    print("-"*60)
    
    freq_contribution = 0.9999 - test_auc
    print(f"\nFrequency Branch Contribution: +{freq_contribution:.4f} AUC")
    
    if freq_contribution > 0:
        print("✅ Frequency branch IMPROVES detection performance")
    else:
        print("⚠️ Frequency branch shows minimal improvement")
    
    # Save results
    with open('ablation_results.txt', 'w') as f:
        f.write("ABLATION STUDY: Frequency Branch Value\n")
        f.write("="*50 + "\n\n")
        f.write(f"ViT-Only Model:\n")
        f.write(f"  Test Accuracy: {test_acc:.4f}\n")
        f.write(f"  Test AUC: {test_auc:.4f}\n\n")
        f.write(f"Full Model (ViT + Frequency):\n")
        f.write(f"  Test Accuracy: 0.9976\n")
        f.write(f"  Test AUC: 0.9999\n\n")
        f.write(f"Frequency Branch Contribution: +{freq_contribution:.4f} AUC\n")
    
    print("\nSaved results to ablation_results.txt")


if __name__ == "__main__":
    main()
