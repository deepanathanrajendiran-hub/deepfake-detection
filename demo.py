import torch
import gradio as gr
import numpy as np
from PIL import Image
import cv2
from torchvision import transforms
from transformers import ViTModel

from model import DeepfakeDetector


# Global model
MODEL = None
DEVICE = None


def load_model():
    global MODEL, DEVICE
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL = DeepfakeDetector(num_classes=2, pretrained=True, freeze_backbone=False)
    
    # Reload ViT with eager attention
    MODEL.vit = ViTModel.from_pretrained(
        'google/vit-base-patch16-224-in21k',
        attn_implementation='eager'
    )
    
    checkpoint = torch.load('best_model.pth', map_location=DEVICE)
    MODEL.load_state_dict(checkpoint['model_state_dict'], strict=False)
    MODEL = MODEL.to(DEVICE)
    MODEL.eval()
    print("Model loaded!")


def get_attention_heatmap(tensor):
    """Generate attention heatmap"""
    with torch.no_grad():
        outputs = MODEL.vit(tensor.to(DEVICE), output_attentions=True)
        attentions = outputs.attentions
    
    att_mat = torch.stack(attentions).squeeze(1).mean(dim=1)
    residual = torch.eye(att_mat.size(-1)).to(DEVICE)
    aug_att = att_mat + residual
    aug_att = aug_att / aug_att.sum(dim=-1, keepdim=True)
    
    joint_att = aug_att[0]
    for i in range(1, aug_att.size(0)):
        joint_att = torch.matmul(aug_att[i], joint_att)
    
    mask = joint_att[0, 1:].reshape(14, 14).cpu().numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask


def predict(image):
    """Main prediction function"""
    if image is None:
        return None, "Please upload an image", None
    
    # Preprocess
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    tensor = transform(image.convert('RGB')).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        logits = MODEL(tensor.to(DEVICE))
        probs = torch.softmax(logits, dim=1)[0]
    
    real_prob = probs[0].item()
    fake_prob = probs[1].item()
    
    # Get attention map
    att_map = get_attention_heatmap(tensor)
    att_resized = cv2.resize(att_map, (224, 224))
    
    # Create heatmap overlay
    heatmap = cv2.applyColorMap(np.uint8(255 * att_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    orig_resized = np.array(image.resize((224, 224)))
    overlay = (0.6 * orig_resized + 0.4 * heatmap).astype(np.uint8)
    
    # Result
    if fake_prob > 0.5:
        result = f"🚨 FAKE (Confidence: {fake_prob:.1%})"
    else:
        result = f"✅ REAL (Confidence: {real_prob:.1%})"
    
    label_output = {
        "Real": real_prob,
        "Fake": fake_prob
    }
    
    return overlay, result, label_output


# Load model on startup
print("Loading model...")
load_model()

# Create Gradio interface
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Face Image"),
    outputs=[
        gr.Image(type="numpy", label="Attention Heatmap"),
        gr.Textbox(label="Prediction"),
        gr.Label(label="Confidence", num_top_classes=2)
    ],
    title="🔍 Deepfake Detector",
    description="""
    **Cross-Generator Deepfake Detection with Explainable Vision Transformers**
    
    Upload a face image to detect if it's real or AI-generated.
    
    - **Architecture:** ViT-B/16 + Frequency Analysis Branch
    - **Training Data:** FaceForensics++, FFHQ, StyleGAN
    - **Accuracy:** 99.76% on seen generators
    
    The attention heatmap shows which regions the model focuses on for detection.
    """
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
