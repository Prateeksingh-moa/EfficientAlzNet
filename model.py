import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from tqdm.notebook import tqdm
from collections import Counter
import random

# Set device and check for multiple GPUs
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_gpus = torch.cuda.device_count()
print(f"Using device: {device} with {num_gpus} GPU(s) available.")

# =============================================================================
# 1. NOVEL COMPONENT: Multi-Scale Dynamic Feature Recalibration (MSDFR)
# =============================================================================

class MultiScaleDynamicFeatureRecalibration(nn.Module):
    def __init__(self, in_channels: int, num_scales: int = 3, reduction: int = 8):
        super().__init__()
        self.C = in_channels
        self.S = num_scales

        pool_sizes = [max(1, int(round(3 ** i))) for i in range(num_scales)]
        self.scale_pools = nn.ModuleList([nn.AdaptiveAvgPool2d(k) for k in pool_sizes])

        gate_in     = in_channels * num_scales
        gate_hidden = max(gate_in // reduction, 8)
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in, gate_hidden, bias=True),
            nn.LayerNorm(gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, in_channels, bias=True),
            nn.Sigmoid()
        )

        self.spatial_mod = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )

        nn.init.zeros_(self.gate_mlp[-2].weight)
        nn.init.zeros_(self.gate_mlp[-2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, _, _ = x.shape
        scale_stats = [pool(x).mean(dim=[2, 3]) for pool in self.scale_pools]  
        scale_diffs = [scale_stats[0]] + [scale_stats[i] - scale_stats[i-1] for i in range(1, self.S)]
        multi_scale_features = torch.cat(scale_diffs, dim=1)                   
        gate      = self.gate_mlp(multi_scale_features) * 2.0                  
        x_recalib = x * gate.view(N, C, 1, 1)
        return x_recalib * self.spatial_mod(x_recalib) + x


# =============================================================================
# 2. MODEL ARCHITECTURE
# =============================================================================

class EfficientBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4,
                 use_residual=True, msdfr_scales=3, msdfr_reduction=8):
        super().__init__()
        expanded_channels = in_channels * expand_ratio

        self.expand_conv = nn.Conv2d(in_channels, expanded_channels, 1, bias=False) if expand_ratio != 1 else None
        self.expand_bn   = nn.BatchNorm2d(expanded_channels) if expand_ratio != 1 else None

        self.depthwise_conv = nn.Conv2d(expanded_channels, expanded_channels, 3,
                                        stride=stride, padding=1, groups=expanded_channels, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(expanded_channels)

        self.msdfr = MultiScaleDynamicFeatureRecalibration(
            in_channels=expanded_channels,
            num_scales=msdfr_scales,
            reduction=msdfr_reduction
        )

        self.project_conv = nn.Conv2d(expanded_channels, out_channels, 1, bias=False)
        self.project_bn   = nn.BatchNorm2d(out_channels)

        self.apply_residual = (in_channels == out_channels and stride == 1) and use_residual

    def forward(self, x):
        identity = x
        if self.expand_conv is not None:
            x = F.relu6(self.expand_bn(self.expand_conv(x)))
        x = F.relu6(self.depthwise_bn(self.depthwise_conv(x)))
        x = self.msdfr(x) 
        x = self.project_bn(self.project_conv(x))
        if self.apply_residual:
            x = x + identity
        return x


class EfficientAlzNet(nn.Module):
    def __init__(self, num_classes=4, input_channels=3, global_expand_ratio=6,
                 block_repeats=None, use_residual=True, dropout_rate=0.3,
                 msdfr_scales=3, msdfr_reduction=8):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU6(inplace=True)
        )

        if block_repeats is None:
            block_repeats = [1, 2, 2, 3, 3, 4]

        base_configs = [
            [32, 16, 1, 1],  [16, 24, 2, 6],  [24, 40, 2, 6],
            [40, 80, 2, 6],  [80, 112, 1, 6], [112, 192, 2, 6]
        ]

        self.blocks = nn.ModuleList()
        in_ch = 32
        for i, (_, out_ch, stride, orig_expand) in enumerate(base_configs):
            expand = 1 if orig_expand == 1 else global_expand_ratio
            n      = block_repeats[i]
            self.blocks.append(EfficientBlock(in_ch, out_ch, stride, expand,
                                              use_residual, msdfr_scales, msdfr_reduction))
            for _ in range(n - 1):
                self.blocks.append(EfficientBlock(out_ch, out_ch, 1, expand,
                                                  use_residual, msdfr_scales, msdfr_reduction))
            in_ch = out_ch

        self.head_conv       = nn.Conv2d(192, 320, 1, bias=False)
        self.head_bn         = nn.BatchNorm2d(320)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout         = nn.Dropout(dropout_rate)
        self.classifier      = nn.Linear(320, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01); nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        x = F.relu6(self.head_bn(self.head_conv(x)))
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# 3. DATA HANDLING
# =============================================================================

class AlzheimerDataset(Dataset):
    def __init__(self, root_dir, transform=None, indices=None, oversample=False):
        self.transform   = transform
        self.class_names = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']
        self.class_to_idx = {n: i for i, n in enumerate(self.class_names)}
        self.idx_to_class = {i: n for i, n in enumerate(self.class_names)}

        all_images, all_labels = [], []
        for name in self.class_names:
            p = os.path.join(root_dir, name)
            if os.path.exists(p):
                for img in os.listdir(p):
                    if img.lower().endswith(('.png', '.jpg', '.jpeg')):
                        all_images.append(os.path.join(p, img))
                        all_labels.append(self.class_to_idx[name])

        self.images = [all_images[i] for i in indices] if indices is not None else all_images
        self.labels = [all_labels[i] for i in indices] if indices is not None else all_labels

        if oversample and self.images:
            self._apply_oversampling()

    def _apply_oversampling(self):
        max_size = max(Counter(self.labels).values())
        res_img, res_lbl = [], []
        for idx in self.class_to_idx.values():
            ci = [i for i, l in enumerate(self.labels) if l == idx]
            if not ci: continue
            ri = np.random.choice(ci, size=max_size, replace=True)
            res_img.extend([self.images[i] for i in ri])
            res_lbl.extend([self.labels[i] for i in ri])
        self.images, self.labels = res_img, res_lbl

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10), transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return train_tf, val_tf


def create_stratified_splits(data_dir, val_split=0.2, test_split=0.1, random_state=42):
    _, val_tf = get_transforms()
    full_ds   = AlzheimerDataset(data_dir, transform=val_tf)
    if not full_ds:
        raise ValueError("No images found")
    indices, labels = list(range(len(full_ds))), full_ds.labels
    tv_idx, test_idx, tv_lbl, _ = train_test_split(
        indices, labels, test_size=test_split, stratify=labels, random_state=random_state)
    train_idx, val_idx, _, _ = train_test_split(
        tv_idx, tv_lbl, test_size=val_split/(1-test_split),
        stratify=tv_lbl, random_state=random_state)
    print(f"\nData splits — Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    return train_idx, val_idx, test_idx


# =============================================================================
# 4. GRAD-CAM IMPLEMENTATION
# =============================================================================

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        self.model.zero_grad()
        
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
            
        score = output[:, class_idx]
        score.backward(retain_graph=True)
        
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        cam = cam - np.min(cam)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
        return cam

def display_gradcam(model, dataset, device, num_images=4):
    """Generates and saves a grid of Grad-CAM visualizations."""
    model.eval()
    
    # Handle DataParallel unwrapping for target layer
    actual_model = model.module if hasattr(model, 'module') else model
    target_layer = actual_model.head_conv 
    
    cam_extractor = GradCAM(model, target_layer)
    
    fig, axes = plt.subplots(num_images, 3, figsize=(10, 3 * num_images))
    
    for i in range(num_images):
        idx = random.randint(0, len(dataset) - 1)
        img_tensor, label = dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        cam = cam_extractor.generate(img_tensor)
        
        img_display = img_tensor.cpu().squeeze().permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_display = std * img_display + mean
        img_display = np.clip(img_display, 0, 1)
        
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = np.float32(heatmap) / 255
        heatmap = heatmap[..., ::-1] # BGR to RGB
        
        overlay = heatmap * 0.5 + img_display * 0.5
        overlay = np.clip(overlay, 0, 1)
        
        class_name = dataset.idx_to_class[label]
        
        axes[i, 0].imshow(img_display)
        axes[i, 0].set_title(f"Original: {class_name}")
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(cam, cmap='jet')
        axes[i, 1].set_title("Grad-CAM")
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Overlay")
        axes[i, 2].axis('off')
        
    plt.tight_layout()
    plt.savefig("gradcam_visualizations.png", dpi=300)
    print("Grad-CAM visualizations saved to 'gradcam_visualizations.png'")


# =============================================================================
# 5. TRAINING & EVALUATION (With Weights Saving)
# =============================================================================

class ModelTrainer:
    def __init__(self, model, device):
        self.model = model.to(device)
        self.device = device

    def train_epoch(self, dl, opt, crit):
        self.model.train()
        loss, corr, total = 0.0, 0, 0
        for data, target in tqdm(dl, desc="Training", leave=False):
            data, target = data.to(self.device), target.to(self.device)
            opt.zero_grad()
            out = self.model(data)
            l = crit(out, target)
            l.backward()
            opt.step()
            loss += l.item()
            _, pred = out.max(1)
            total += target.size(0)
            corr += pred.eq(target).sum().item()
        return loss / len(dl), 100. * corr / total

    def validate_epoch(self, dl, crit):
        self.model.eval()
        loss, corr, total = 0.0, 0, 0
        preds, targets = [], []
        with torch.no_grad():
            for data, target in tqdm(dl, desc="Validation", leave=False):
                data, target = data.to(self.device), target.to(self.device)
                out = self.model(data)
                loss += crit(out, target).item()
                _, pred = out.max(1)
                total += target.size(0)
                corr += pred.eq(target).sum().item()
                preds.extend(pred.cpu().numpy())
                targets.extend(target.cpu().numpy())
        return loss / len(dl), 100. * corr / total, preds, targets

    def train(self, train_dl, val_dl, epochs=75, lr=0.001, patience=15, save_path="efficientalznet_best.pth"):
        opt   = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.2, patience=5)
        crit  = nn.CrossEntropyLoss()
        
        best_acc, best_state = 0.0, None
        patience_counter = 0 
        
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_dl, opt, crit)
            val_loss, val_acc, _, _ = self.validate_epoch(val_dl, crit)
            sched.step(val_loss)
            
            print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
            
            if val_acc > best_acc:
                best_acc = val_acc
                # Extract state dict from DataParallel module if wrapped
                best_state = self.model.module.state_dict().copy() if hasattr(self.model, 'module') else self.model.state_dict().copy()
                
                # Save immediately when a new best is found to ensure it persists
                torch.save(best_state, save_path)
                print(f"--> Saved new best model to {save_path}")
                
                patience_counter = 0 
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}. Validation accuracy did not improve for {patience} epochs.")
                break
                
        # Load the best state back into the active model
        if hasattr(self.model, 'module'):
            self.model.module.load_state_dict(best_state)
        else:
            self.model.load_state_dict(best_state)
            
        print(f"Finished. Best Val Acc: {best_acc:.2f}%")


# =============================================================================
# 6. MAIN — FULL MODEL TRAINING (NO ABLATIONS)
# =============================================================================

def get_param_count(model):
    """Safely count parameters whether model is wrapped in DataParallel or not."""
    actual_model = model.module if hasattr(model, 'module') else model
    return sum(p.numel() for p in actual_model.parameters() if p.requires_grad)

def main():
    print("EfficientAlzNet + MSDFR: Training Full Baseline Model (Multi-GPU)")
    print("=" * 80)

    data_dir = "/kaggle/input/datasets/aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented/combined_images"
    if not os.path.exists(data_dir):
        print(f"Data directory not found: {data_dir}")
        return

    train_idx, val_idx, test_idx = create_stratified_splits(data_dir)
    train_tf, val_tf = get_transforms()
    class_names = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']

    train_ds = AlzheimerDataset(data_dir, transform=train_tf, indices=train_idx, oversample=True)
    val_ds   = AlzheimerDataset(data_dir, transform=val_tf,   indices=val_idx)
    test_ds  = AlzheimerDataset(data_dir, transform=val_tf,   indices=test_idx)

    bs = 64 if num_gpus > 1 else 32 
    nw = 4 if num_gpus > 0 else 0
    pin = torch.cuda.is_available()
    
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=nw, pin_memory=pin)
    val_dl   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    test_dl  = DataLoader(test_ds,  batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)

    # Full Baseline Configuration (3 Scales)
    cfg = {
        'global_expand_ratio': 6,
        'block_repeats':       [1, 2, 2, 3, 3, 4],
        'use_residual':        True,
        'dropout_rate':        0.3,
        'msdfr_scales':        3,   
        'msdfr_reduction':     8,    
    }

    model = EfficientAlzNet(num_classes=len(class_names), **cfg)
    
    # Multi-GPU Wrap
    if num_gpus > 1:
        model = nn.DataParallel(model)
        
    trainer = ModelTrainer(model, device)
    print(f"Parameters : {get_param_count(model):,}")

    save_path = "efficientalznet_baseline_best.pth"
    print(f"Training for up to 75 epochs. Best weights will be saved to '{save_path}'")
    
    trainer.train(train_dl, val_dl, epochs=75, lr=0.001, patience=15, save_path=save_path)

    print("\nEvaluating on test set...")
    crit = nn.CrossEntropyLoss()
    _, test_acc, test_preds, test_targets = trainer.validate_epoch(test_dl, crit)
    report = classification_report(
        test_targets, test_preds,
        target_names=class_names, output_dict=True, zero_division=0
    )
    
    print("\n" + "=" * 80)
    print("FULL MODEL EVALUATION RESULTS")
    print("=" * 80)
    print(f"Test Accuracy (%): {test_acc:.2f}")
    print(f"Macro F1:          {report['macro avg']['f1-score']:.4f}")
    print(f"Weighted F1:       {report['weighted avg']['f1-score']:.4f}")
    print("-" * 80)
              
    print("\nGenerating Grad-CAM visualizations...")
    display_gradcam(model, test_ds, device, num_images=4)

if __name__ == "__main__":
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    np.random.seed(42);    random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    main()