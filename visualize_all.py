import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from torchvision import transforms
from pathlib import Path
import os

from model import DeepfakeDetector


def load_model(checkpoint_path='best_model.pth'):
    """Load trained model with eager attention"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DeepfakeDetector(num_classes=2, pretrained=True, freeze_backbone=False)
    
    # Reload ViT with eager attention for attention extraction
    from transformers import ViTModel
    model.vit = ViTModel.from_pretrained(
        'google/vit-base-patch16-224-in21k', 
        attn_implementation='eager'
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()
    return model, device


def get_attention_map(model, tensor, device):
    """Get attention rollout map"""
    tensor = tensor.to(device)
    
    with torch.no_grad():
        outputs = model.vit(tensor, output_attentions=True)
        attentions = outputs.attentions
    
    # Stack and average attention matrices
    att_mat = torch.stack(attentions).squeeze(1)  # [12, heads, 197, 197]
    att_mat = att_mat.mean(dim=1)  # Average heads [12, 197, 197]
    
    # Attention rollout
    residual = torch.eye(att_mat.size(-1)).to(device)
    aug_att = att_mat + residual
    aug_att = aug_att / aug_att.sum(dim=-1, keepdim=True)
    
    joint_att = aug_att[0]
    for i in range(1, aug_att.size(0)):
        joint_att = torch.matmul(aug_att[i], joint_att)
    
    # Get CLS attention to patches (exclude CLS token itself)
    v = joint_att[0, 1:]  # [196]
    mask = v.reshape(14, 14).cpu().numpy()
    
    # Normalize
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    
    return mask


def predict_image(model, tensor, device):
    """Get prediction for image"""
    with torch.no_grad():
        logits = model(tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0]
    return probs[0].item(), probs[1].item()  # real_prob, fake_prob


def create_visualization(image_path, model, device, transform):
    """Create attention visualization for single image"""
    # Load image
    orig_image = Image.open(image_path).convert('RGB')
    tensor = transform(orig_image).unsqueeze(0)
    
    # Get prediction
    real_prob, fake_prob = predict_image(model, tensor, device)
    pred = "FAKE" if fake_prob > 0.5 else "REAL"
    conf = fake_prob if pred == "FAKE" else real_prob
    
    # Get attention map
    att_map = get_attention_map(model, tensor, device)
    att_resized = cv2.resize(att_map, (224, 224))
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * att_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Resize original
    orig_resized = np.array(orig_image.resize((224, 224)))
    
    # Overlay
    overlay = (0.6 * orig_resized + 0.4 * heatmap).astype(np.uint8)
    
    return orig_resized, att_resized, overlay, pred, conf


def visualize_category(image_paths, model, device, transform, category_name, output_dir):
    """Visualize a category of images (5 images in one figure)"""
    
    fig, axes = plt.subplots(5, 3, figsize=(12, 20))
    fig.suptitle(f'{category_name} - Attention Heatmaps', fontsize=16, fontweight='bold')
    
    for idx, img_path in enumerate(image_paths[:5]):
        orig, att, overlay, pred, conf = create_visualization(img_path, model, device, transform)
        
        # Original
        axes[idx, 0].imshow(orig)
        axes[idx, 0].set_title('Original' if idx == 0 else '')
        axes[idx, 0].axis('off')
        
        # Attention map
        axes[idx, 1].imshow(att, cmap='jet')
        axes[idx, 1].set_title('Attention Map' if idx == 0 else '')
        axes[idx, 1].axis('off')
        
        # Overlay with prediction
        axes[idx, 2].imshow(overlay)
        axes[idx, 2].set_title(f'Overlay' if idx == 0 else '')
        axes[idx, 2].text(112, 210, f'{pred} ({conf:.1%})', 
                         ha='center', fontsize=10, color='white',
                         bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    save_path = f'{output_dir}/{category_name.lower().replace(" ", "_")}_attention.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def create_comparison_figure(real_paths, gan_paths, sd_paths, model, device, transform, output_dir):
    """Create a single comparison figure with all three categories"""
    
    fig, axes = plt.subplots(3, 6, figsize=(20, 10))
    
    categories = [
        ("Real Faces", real_paths, 0),
        ("StyleGAN Fakes", gan_paths, 1),
        ("Stable Diffusion Fakes", sd_paths, 2)
    ]
    
    for cat_name, paths, row in categories:
        axes[row, 0].set_ylabel(cat_name, fontsize=12, fontweight='bold')
        
        for col, img_path in enumerate(paths[:6]):
            if col >= 6:
                break
            orig, att, overlay, pred, conf = create_visualization(img_path, model, device, transform)
            
            axes[row, col].imshow(overlay)
            axes[row, col].set_title(f'{pred}\n({conf:.1%})', fontsize=9)
            axes[row, col].axis('off')
    
    plt.suptitle('Attention Heatmap Comparison: Real vs GAN vs Diffusion', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = f'{output_dir}/attention_comparison.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    print("Loading model...")
    model, device = load_model('best_model.pth')
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create output directory
    output_dir = 'attention_visualizations'
    os.makedirs(output_dir, exist_ok=True)
    
    # Get image paths
    real_dir = Path("/workspace/deepfake-detection/data/real_vs_fake/real-vs-fake/test/real")
    fake_dir = Path("/workspace/deepfake-detection/data/real_vs_fake/real-vs-fake/test/fake")
    sd_dir = Path("/workspace/deepfake-detection/data/sd_faces")
    
    real_images = list(real_dir.glob("*.jpg"))[:5]
    gan_images = list(fake_dir.glob("*.jpg"))[:5]
    sd_images = list(sd_dir.glob("*.png"))[:5]
    
    print(f"Found: {len(real_images)} real, {len(gan_images)} GAN, {len(sd_images)} SD images")
    
    # Generate individual category visualizations
    print("\n=== Generating Real Face Attention Maps ===")
    visualize_category(real_images, model, device, transform, "Real Faces", output_dir)
    
    print("\n=== Generating StyleGAN Fake Attention Maps ===")
    visualize_category(gan_images, model, device, transform, "StyleGAN Fakes", output_dir)
    
    print("\n=== Generating Stable Diffusion Fake Attention Maps ===")
    visualize_category(sd_images, model, device, transform, "Stable Diffusion Fakes", output_dir)
    
    # Generate comparison figure
    print("\n=== Generating Comparison Figure ===")
    real_images_6 = list(real_dir.glob("*.jpg"))[:6]
    gan_images_6 = list(fake_dir.glob("*.jpg"))[:6]
    sd_images_6 = list(sd_dir.glob("*.png"))[:6]
    create_comparison_figure(real_images_6, gan_images_6, sd_images_6, model, device, transform, output_dir)
    
    print(f"\n✅ All visualizations saved to '{output_dir}/' folder")
    print("\nGenerated files:")
    for f in os.listdir(output_dir):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
