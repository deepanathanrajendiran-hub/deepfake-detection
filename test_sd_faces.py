import torch
from torch.cuda.amp import autocast
from torchvision import transforms
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np

from model import DeepfakeDetector


def test_sd_faces():
    device = torch.device('cuda')
    
    # Load model
    model = DeepfakeDetector(num_classes=2, pretrained=True, freeze_backbone=False)
    checkpoint = torch.load('best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"Loaded model (Val AUC: {checkpoint['val_auc']:.4f})")
    
    # Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load SD faces
    sd_dir = Path("/workspace/deepfake-detection/data/sd_faces")
    images = list(sd_dir.glob("*.png"))
    print(f"Testing {len(images)} SD-generated faces...")
    
    # Predict
    correct = 0
    fake_probs = []
    
    with torch.no_grad():
        for img_path in tqdm(images):
            image = Image.open(img_path).convert('RGB')
            tensor = transform(image).unsqueeze(0).to(device)
            
            with autocast():
                logits = model(tensor)
            
            prob = torch.softmax(logits, dim=1)[0, 1].item()
            fake_probs.append(prob)
            
            # SD faces are ALL fake (label=1)
            if prob > 0.5:
                correct += 1
    
    # Results
    accuracy = correct / len(images)
    avg_prob = np.mean(fake_probs)
    
    print(f"\n{'='*50}")
    print("CROSS-GENERATOR TEST: Stable Diffusion Faces")
    print(f"{'='*50}")
    print(f"Total images:     {len(images)}")
    print(f"Detected as fake: {correct}")
    print(f"Accuracy:         {accuracy:.2%}")
    print(f"Avg fake prob:    {avg_prob:.4f}")
    print(f"{'='*50}")
    
    # Interpretation
    if accuracy > 0.8:
        print("✅ Excellent! Model generalizes well to unseen diffusion generator")
    elif accuracy > 0.6:
        print("⚠️ Moderate generalization. Frequency branch is helping.")
    else:
        print("❌ Poor generalization. Model overfitted to GAN artifacts.")
    
    return accuracy, avg_prob


if __name__ == "__main__":
    test_sd_faces()
