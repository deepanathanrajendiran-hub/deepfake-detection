import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from torchvision import transforms
from pathlib import Path

from model import DeepfakeDetector


def load_model(checkpoint_path='best_model.pth'):
    """Load trained model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DeepfakeDetector(num_classes=2, pretrained=True, freeze_backbone=False)
    model.vit = model.vit.__class__.from_pretrained(
        'google/vit-base-patch16-224-in21k', 
        attn_implementation='eager'
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()
    return model, device


def preprocess_image(image_path):
    """Load and preprocess single image"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0)
    return image, tensor


def get_attention_map(model, tensor, device):
    """Get attention rollout map"""
    tensor = tensor.to(device)
    
    with torch.no_grad():
        outputs = model.vit(tensor, output_attentions=True)
        attentions = outputs.attentions  # tuple of 12 layers
    
    # Stack attention matrices
    att_mat = torch.stack(attentions).squeeze(1)  # [12, heads, 197, 197]
    att_mat = att_mat.mean(dim=1)  # Average heads [12, 197, 197]
    
    # Attention rollout
    residual = torch.eye(att_mat.size(-1)).to(device)
    aug_att = att_mat + residual
    aug_att = aug_att / aug_att.sum(dim=-1, keepdim=True)
    
    joint_att = aug_att[0]
    for i in range(1, aug_att.size(0)):
        joint_att = torch.matmul(aug_att[i], joint_att)
    
    # Get CLS attention
    v = joint_att[0, 1:]  # [196]
    mask = v.reshape(14, 14).cpu().numpy()
    
    # Normalize
    mask = (mask - mask.min()) / (mask.max() - mask.min())
    
    return mask


def visualize_attention(image_path, model, device, save_path=None):
    """Create attention heatmap overlay"""
    # Load and process
    orig_image, tensor = preprocess_image(image_path)
    
    # Get prediction
    with torch.no_grad():
        logits = model(tensor.to(device))
        prob = torch.softmax(logits, dim=1)[0]
        pred = "FAKE" if prob[1] > 0.5 else "REAL"
        conf = prob[1].item() if pred == "FAKE" else prob[0].item()
    
    # Get attention map
    att_map = get_attention_map(model, tensor, device)
    
    # Resize attention to image size
    att_resized = cv2.resize(att_map, (224, 224))
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * att_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay
    orig_resized = orig_image.resize((224, 224))
    orig_array = np.array(orig_resized)
    overlay = (0.6 * orig_array + 0.4 * heatmap).astype(np.uint8)
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(orig_resized)
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].imshow(att_resized, cmap='jet')
    axes[1].set_title('Attention Map')
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title(f'{pred} ({conf:.1%})')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    
    plt.close()
    return pred, conf


def batch_visualize(image_dir, model, device, output_dir='attention_maps', num_samples=10):
    """Visualize multiple images"""
    Path(output_dir).mkdir(exist_ok=True)
    
    image_paths = list(Path(image_dir).glob('*.jpg'))[:num_samples]
    
    for img_path in image_paths:
        save_path = f"{output_dir}/{img_path.stem}_attention.png"
        pred, conf = visualize_attention(str(img_path), model, device, save_path)
        print(f"{img_path.name}: {pred} ({conf:.1%})")


if __name__ == "__main__":
    print("Loading model...")
    model, device = load_model('best_model.pth')
    
    # Create output directory
    Path('attention_maps').mkdir(exist_ok=True)
    
    # Visualize some test images
    test_real = "/workspace/deepfake-detection/data/real_vs_fake/real-vs-fake/test/real"
    test_fake = "/workspace/deepfake-detection/data/real_vs_fake/real-vs-fake/test/fake"
    
    print("\n=== Real Images ===")
    batch_visualize(test_real, model, device, 'attention_maps/real', num_samples=5)
    
    print("\n=== Fake Images ===")
    batch_visualize(test_fake, model, device, 'attention_maps/fake', num_samples=5)
    
    print("\nDone! Check attention_maps/ folder")
