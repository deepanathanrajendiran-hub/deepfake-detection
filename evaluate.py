import torch
import torch.nn as nn
from torch.cuda.amp import autocast
import numpy as np
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, 
    confusion_matrix, classification_report,
    roc_curve
)
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import get_dataloaders, DeepfakeDataset, get_transforms
from model import DeepfakeDetector


def calculate_eer(y_true, y_scores):
    """Calculate Equal Error Rate"""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    return eer, thresholds[eer_idx]


def evaluate_model(model, loader, device, desc="Evaluating"):
    """Full evaluation with all metrics"""
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc=desc):
            images = images.to(device)
            
            with autocast():
                logits = model(images)
            
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    # Calculate metrics
    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    f1 = f1_score(all_labels, all_preds)
    eer, eer_thresh = calculate_eer(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'accuracy': acc,
        'auc': auc,
        'f1': f1,
        'eer': eer,
        'eer_threshold': eer_thresh,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'probabilities': all_probs,
        'labels': all_labels
    }


def plot_results(results, save_path='results.png'):
    """Plot ROC curve and confusion matrix"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(results['labels'], results['probabilities'])
    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f"AUC = {results['auc']:.4f}")
    axes[0].plot([0, 1], [0, 1], 'k--')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve')
    axes[0].legend()
    axes[0].grid(True)
    
    # Confusion Matrix
    cm = results['confusion_matrix']
    im = axes[1].imshow(cm, cmap='Blues')
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(['Real', 'Fake'])
    axes[1].set_yticklabels(['Real', 'Fake'])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    axes[1].set_title('Confusion Matrix')
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=16)
    
    plt.colorbar(im, ax=axes[1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved results plot to {save_path}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = DeepfakeDetector(num_classes=2, pretrained=True, freeze_backbone=False)
    checkpoint = torch.load('best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"Loaded best model (Val AUC: {checkpoint['val_auc']:.4f})")
    
    # Get test loader
    _, _, test_loader = get_dataloaders(batch_size=32, num_workers=4)
    
    # Evaluate
    print("\n" + "="*50)
    print("TEST SET EVALUATION")
    print("="*50)
    
    results = evaluate_model(model, test_loader, device, "Testing")
    
    print(f"\nAccuracy:  {results['accuracy']:.4f}")
    print(f"AUC-ROC:   {results['auc']:.4f}")
    print(f"F1 Score:  {results['f1']:.4f}")
    print(f"EER:       {results['eer']:.4f}")
    print(f"\nConfusion Matrix:")
    print(results['confusion_matrix'])
    
    # Plot results
    plot_results(results, 'test_results.png')
    
    # Save metrics to file
    with open('metrics.txt', 'w') as f:
        f.write("DEEPFAKE DETECTION RESULTS\n")
        f.write("="*40 + "\n\n")
        f.write(f"Accuracy:  {results['accuracy']:.4f}\n")
        f.write(f"AUC-ROC:   {results['auc']:.4f}\n")
        f.write(f"F1 Score:  {results['f1']:.4f}\n")
        f.write(f"EER:       {results['eer']:.4f}\n")
    
    print("\nSaved metrics to metrics.txt")


if __name__ == "__main__":
    main()
