import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, ViTConfig
import numpy as np

class FrequencyBranch(nn.Module):
    """CNN branch for frequency domain analysis"""
    def __init__(self, output_dim=64):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, output_dim)
        
    def forward(self, x):
        # x: [B, 3, H, W] -> grayscale -> FFT
        gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        gray = gray.unsqueeze(1)  # [B, 1, H, W]
        
        # FFT
        fft = torch.fft.fft2(gray)
        fft_shift = torch.fft.fftshift(fft)
        magnitude = torch.log(torch.abs(fft_shift) + 1e-8)
        
        # Normalize
        magnitude = (magnitude - magnitude.mean()) / (magnitude.std() + 1e-8)
        
        # CNN
        x = F.relu(self.bn1(self.conv1(magnitude)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x


class DeepfakeDetector(nn.Module):
    """ViT + Frequency branch for deepfake detection"""
    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=True):
        super().__init__()
        
        # ViT backbone (spatial features)
        self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k', attn_implementation='eager')
        self.vit_dim = 768
        
        # Frequency branch
        self.freq_branch = FrequencyBranch(output_dim=64)
        self.freq_dim = 64
        
        # Combined dimension
        combined_dim = self.vit_dim + self.freq_dim  # 768 + 64 = 832
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(combined_dim),
            nn.Dropout(0.1),
            nn.Linear(combined_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
        # Freeze backbone initially
        if freeze_backbone:
            self.freeze_vit()
    
    def freeze_vit(self):
        """Freeze all ViT parameters"""
        for param in self.vit.parameters():
            param.requires_grad = False
        print("ViT backbone frozen")
    
    def unfreeze_vit_layers(self, num_layers=4):
        """Unfreeze top N transformer layers"""
        # First unfreeze all
        for param in self.vit.parameters():
            param.requires_grad = False
        
        # Unfreeze top N layers
        for i in range(12 - num_layers, 12):
            for param in self.vit.encoder.layer[i].parameters():
                param.requires_grad = True
        
        # Unfreeze layer norm
        for param in self.vit.layernorm.parameters():
            param.requires_grad = True
        
        print(f"Unfroze top {num_layers} ViT layers")
    
    def unfreeze_all(self):
        """Unfreeze entire model"""
        for param in self.vit.parameters():
            param.requires_grad = True
        print("Full model unfrozen")
    
    def forward(self, x, return_attention=False):
        # ViT features (CLS token)
        vit_output = self.vit(x, output_attentions=return_attention)
        vit_features = vit_output.last_hidden_state[:, 0]  # [B, 768]
        
        # Frequency features
        freq_features = self.freq_branch(x)  # [B, 64]
        
        # Concatenate
        combined = torch.cat([vit_features, freq_features], dim=1)  # [B, 832]
        
        # Classification
        logits = self.classifier(combined)
        
        if return_attention:
            return logits, vit_output.attentions
        return logits
    
    def get_attention_map(self, x):
        """Get attention rollout for visualization"""
        _, attentions = self.forward(x, return_attention=True)
        
        # Attention rollout
        att_mat = torch.stack(attentions).squeeze(1)  # [12, heads, 197, 197]
        att_mat = att_mat.mean(dim=1)  # Average over heads [12, 197, 197]
        
        # Add residual and normalize
        residual_att = torch.eye(att_mat.size(-1)).to(att_mat.device)
        aug_att_mat = att_mat + residual_att
        aug_att_mat = aug_att_mat / aug_att_mat.sum(dim=-1, keepdim=True)
        
        # Rollout
        joint_attentions = aug_att_mat[0]
        for i in range(1, aug_att_mat.size(0)):
            joint_attentions = torch.matmul(aug_att_mat[i], joint_attentions)
        
        # Get CLS attention to patches
        v = joint_attentions[0, 1:]  # [196]
        grid_size = int(np.sqrt(v.size(0)))
        mask = v.reshape(grid_size, grid_size).detach().cpu().numpy()
        
        return mask


if __name__ == "__main__":
    # Test model
    model = DeepfakeDetector(pretrained=True, freeze_backbone=True)
    
    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total:,}")
    print(f"Trainable params: {trainable:,}")
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    print(f"Output shape: {logits.shape}")
    
    # Test attention map
    model.eval()
    att_map = model.get_attention_map(x[:1])
    print(f"Attention map shape: {att_map.shape}")
