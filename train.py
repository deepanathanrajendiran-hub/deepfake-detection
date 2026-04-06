import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import os
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import numpy as np
import time

from dataset import get_dataloaders
from model import DeepfakeDetector


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Data
        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(
            batch_size=config['batch_size'],
            num_workers=config['num_workers']
        )
        
        # Model
        self.model = DeepfakeDetector(
            num_classes=2,
            pretrained=True,
            freeze_backbone=True
        ).to(self.device)
        
        # Loss with label smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config['label_smoothing'])
        
        # Optimizer (different LR for backbone vs head)
        self.setup_optimizer()
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config['epochs'], eta_min=1e-6
        )
        
        # Mixed precision
        self.scaler = GradScaler()
        
        # Tracking
        self.best_auc = 0
        self.patience_counter = 0
        
    def setup_optimizer(self):
        """Setup optimizer with different LR for backbone vs classifier"""
        backbone_params = list(self.model.vit.parameters())
        freq_params = list(self.model.freq_branch.parameters())
        classifier_params = list(self.model.classifier.parameters())
        
        self.optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': self.config['lr_backbone']},
            {'params': freq_params, 'lr': self.config['lr_classifier']},
            {'params': classifier_params, 'lr': self.config['lr_classifier']}
        ], weight_decay=self.config['weight_decay'])
    
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}')
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            with autocast():
                logits = self.model(images)
                loss = self.criterion(logits, labels)
            
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        acc = accuracy_score(all_labels, all_preds)
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss, acc
    
    @torch.no_grad()
    def evaluate(self, loader, desc='Val'):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_probs = []
        all_labels = []
        
        for images, labels in tqdm(loader, desc=desc):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            with autocast():
                logits = self.model(images)
                loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
        
        acc = accuracy_score(all_labels, all_preds)
        auc = roc_auc_score(all_labels, all_probs)
        f1 = f1_score(all_labels, all_preds)
        avg_loss = total_loss / len(loader)
        
        return avg_loss, acc, auc, f1
    
    def train(self):
        print(f"\n{'='*50}")
        print("Starting Training")
        print(f"{'='*50}\n")
        
        for epoch in range(self.config['epochs']):
            # Progressive unfreezing
            if epoch == 3:
                self.model.unfreeze_vit_layers(4)
                self.setup_optimizer()
            elif epoch == 8:
                self.model.unfreeze_all()
                self.setup_optimizer()
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc, val_auc, val_f1 = self.evaluate(self.val_loader, 'Val')
            
            # Update scheduler
            self.scheduler.step()
            
            # Print results
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val AUC: {val_auc:.4f} | Val F1: {val_f1:.4f}")
            
            # Save best model
            if val_auc > self.best_auc:
                self.best_auc = val_auc
                self.patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_auc': val_auc,
                    'val_acc': val_acc,
                }, 'best_model.pth')
                print(f"  ✓ Saved best model (AUC: {val_auc:.4f})")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.config['patience']:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
        
        # Final test evaluation
        print(f"\n{'='*50}")
        print("Final Test Evaluation")
        print(f"{'='*50}")
        
        # Load best model
        checkpoint = torch.load('best_model.pth')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        test_loss, test_acc, test_auc, test_f1 = self.evaluate(self.test_loader, 'Test')
        print(f"Test Acc: {test_acc:.4f} | Test AUC: {test_auc:.4f} | Test F1: {test_f1:.4f}")
        
        return test_acc, test_auc, test_f1


if __name__ == "__main__":
    config = {
        'batch_size': 32,
        'epochs': 15,
        'lr_backbone': 1e-5,
        'lr_classifier': 1e-4,
        'weight_decay': 0.01,
        'label_smoothing': 0.1,
        'patience': 5,
        'num_workers': 4
    }
    
    trainer = Trainer(config)
    test_acc, test_auc, test_f1 = trainer.train()
