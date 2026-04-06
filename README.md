# Cross-Generator Deepfake Detection with Explainable Vision Transformers

A deepfake face detection system that combines a **Vision Transformer (ViT-B/16)** backbone with a **CNN-based Frequency Analysis Branch** to detect AI-generated faces across multiple generators (GAN, Stable Diffusion, FaceForensics++). Achieves **99.79% accuracy** and **AUC-ROC of 0.9999** on the test set.

---

## What Was Built

### Architecture: ViT + Frequency Branch

The model (`model.py`) fuses two complementary signals:

| Component | Role |
|---|---|
| **ViT-B/16** (`google/vit-base-patch16-224-in21k`) | Spatial/semantic features via self-attention |
| **Frequency Branch (CNN)** | FFT-based artifact detection in frequency domain |
| **Classifier Head** | LayerNorm → Linear(832→256) → GELU → Linear(256→2) |

The frequency branch converts images to grayscale, applies 2D FFT, takes the log-magnitude spectrum, then passes it through a 3-layer CNN. The 768-dim ViT CLS token and 64-dim frequency features are concatenated (832-dim total) before classification.

### Training Strategy

- **Progressive unfreezing**: ViT frozen for epochs 0–2, top-4 layers unfrozen at epoch 3, full model unfrozen at epoch 8
- **Mixed precision training** with `GradScaler`
- **Label smoothing** (0.1) and **gradient clipping** (1.0)
- **AdamW** with differential learning rates: backbone `1e-5`, head `1e-4`
- **CosineAnnealingLR** scheduler

### Datasets Used

| Dataset | Description |
|---|---|
| **Kaggle Real-vs-Fake** | 70K real + 70K StyleGAN2 fake face images |
| **FaceForensics++** | Video-based fakes: Deepfakes, Face2Face, FaceSwap, NeuralTextures |
| **Stable Diffusion v1.5** | 500 SD-generated faces (unseen generator — cross-generalization test) |

### Results

| Metric | Score |
|---|---|
| Test Accuracy | **99.79%** |
| AUC-ROC | **0.9999** |
| F1 Score | **99.79%** |
| EER | **0.22%** |

#### Ablation Study: Frequency Branch Value

| Model | Test Acc | Test AUC |
|---|---|---|
| ViT-Only (no freq branch) | 91.37% | 0.9763 |
| **Full Model (ViT + Freq)** | **99.76%** | **0.9999** |

The frequency branch contributes **+0.0236 AUC** — proving that spatial (ViT) and spectral (FFT) features are complementary.

---

## Project Structure

```
deepfake-detection/
├── model.py              # ViT + Frequency Branch architecture
├── dataset.py            # Dataset classes and data loaders
├── train.py              # Training loop with progressive unfreezing
├── evaluate.py           # Full evaluation: ROC, confusion matrix, EER
├── demo.py               # Gradio web demo with attention heatmaps
├── visualize.py          # Attention rollout visualization (single image)
├── visualize_all.py      # Batch visualization: real vs GAN vs SD comparison
├── ablation_vit_only.py  # Ablation: ViT-only baseline
├── generate_sd_faces.py  # Generate SD faces using diffusers
├── finetune_sd.py        # Fine-tune on Stable Diffusion faces
├── test_sd_faces.py      # Cross-generator evaluation on SD faces
├── extract_frames.py     # Extract frames from FaceForensics++ videos
├── download_ff.py        # Download FaceForensics++ dataset
├── metrics.txt           # Final test metrics
├── ablation_results.txt  # Ablation study results
├── test_results.png      # ROC curve + confusion matrix plot
└── attention_visualizations/
    ├── real_faces_attention.png
    ├── stylegan_fakes_attention.png
    ├── stable_diffusion_fakes_attention.png
    └── attention_comparison.png
```

---

## Replication Guide

### 1. Environment Setup

```bash
pip install torch torchvision transformers diffusers gradio
pip install scikit-learn matplotlib opencv-python tqdm Pillow
```

Requires Python 3.10+ and a CUDA GPU (trained on a single A100).

### 2. Get the Data

**Option A — Kaggle Real-vs-Fake (recommended for quick start)**
```bash
# Download from: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
# Extract to: data/real_vs_fake/real-vs-fake/
# Expected structure:
#   data/real_vs_fake/real-vs-fake/train/real/
#   data/real_vs_fake/real-vs-fake/train/fake/
#   data/real_vs_fake/real-vs-fake/valid/
#   data/real_vs_fake/real-vs-fake/test/
```

**Option B — FaceForensics++ (optional, improves video-based deepfake detection)**
```bash
# Request access at: https://github.com/ondyari/FaceForensics
python download_ff.py /path/to/output -d all -c c23 -t videos
python extract_frames.py   # extracts 15 frames per video
```

**Option C — Stable Diffusion faces (for cross-generator generalization)**
```bash
python generate_sd_faces.py   # generates 500 SD faces into data/sd_faces/
```

### 3. Train

```bash
python train.py
# Saves best checkpoint to best_model.pth (~990MB)
```

Config (inside `train.py`):
```python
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
```

### 4. Evaluate

```bash
python evaluate.py          # full test metrics + ROC plot
python test_sd_faces.py     # cross-generator test on SD faces
python ablation_vit_only.py # reproduce ablation study
```

### 5. Visualize Attention Maps

```bash
python visualize_all.py     # generates attention_visualizations/
python visualize.py         # single-image attention heatmap
```

### 6. Run the Gradio Demo

```bash
python demo.py
# Opens at http://localhost:7860
# Upload any face image to get: prediction + confidence + attention heatmap
```

---

## Key Design Decisions

- **Why frequency branch?** GANs and diffusion models leave spectral artifacts (unnatural high-frequency patterns). The FFT branch catches these even when visual appearance is photorealistic.
- **Why ViT over CNN?** ViT's global self-attention captures long-range facial inconsistencies (e.g., mismatched lighting across face regions) that local CNNs miss.
- **Why progressive unfreezing?** The pretrained ViT has strong general vision features. Freezing early layers prevents catastrophic forgetting while the classifier adapts.
- **Why label smoothing?** Prevents overconfident predictions which hurt calibration, especially on unseen generators.

---

## Attention Heatmaps

The model uses **attention rollout** across all 12 ViT transformer layers to show which facial regions drive the prediction. On fake images, attention concentrates on high-frequency artifact zones (eye regions, hair boundaries, skin texture). On real images, attention is more diffuse across the face.

![Attention Comparison](attention_visualizations/attention_comparison.png)

---

## Notes

- Model weights (`.pth` files, ~1.6GB total) and the data directory (~11GB) are excluded from this repo via `.gitignore`.
- The `download_ff.py` script is the official FaceForensics++ download utility — you need to accept their TOS to use it.
- Fine-tuning on SD faces (`finetune_sd.py`) freezes the ViT and only updates the frequency branch + classifier, preventing forgetting of GAN detection ability.
