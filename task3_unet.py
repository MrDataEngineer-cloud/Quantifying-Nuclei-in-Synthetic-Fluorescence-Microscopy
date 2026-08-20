"""
Task 3 - Compact U-Net for binary nucleus segmentation.

Dataset: nuclei_dataset/{train,val}/{images,masks}
Loss: BCEWithLogits + soft Dice
Metrics logged per epoch: mean Dice, mean IoU (validation set)
"""
import glob
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

IMG_SIZE = 256


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class NucleiDataset(Dataset):
    def __init__(self, root: str, split: str, size: int = IMG_SIZE):
        self.image_paths = sorted(glob.glob(os.path.join(root, split, "images", "*.png")))
        self.mask_paths = sorted(glob.glob(os.path.join(root, split, "masks", "*.png")))
        assert len(self.image_paths) == len(self.mask_paths), "image/mask count mismatch"
        self.size = size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0

        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.float32)

        img_t = torch.from_numpy(img).unsqueeze(0)   # (1, H, W)
        mask_t = torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)
        return img_t, mask_t


# --------------------------------------------------------------------------
# Compact U-Net
# --------------------------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Compact 4-level U-Net. Base width kept small (32) since this dataset
    is tiny (80 training images) and a full-width U-Net would overfit."""

    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.bottleneck = DoubleConv(base * 4, base * 8)

        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)

        self.out_conv = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out_conv(d1)  # logits


# --------------------------------------------------------------------------
# Loss + metrics
# --------------------------------------------------------------------------
def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    probs = probs.flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(1)
    union = probs.sum(1) + targets.sum(1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def bce_dice_loss(logits, targets, bce_weight=0.5):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dl = dice_loss(logits, targets)
    return bce_weight * bce + (1 - bce_weight) * dl


@torch.no_grad()
def dice_iou_metrics(logits, targets, threshold=0.5, eps=1e-6):
    preds = (torch.sigmoid(logits) > threshold).float().flatten(1)
    targets = targets.flatten(1)
    intersection = (preds * targets).sum(1)
    union = preds.sum(1) + targets.sum(1)
    dice = (2 * intersection + eps) / (union + eps)
    iou = (intersection + eps) / (union - intersection + eps)
    return dice.mean().item(), iou.mean().item()


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
def train(root="nuclei_dataset", epochs=25, batch_size=8, lr=1e-3, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = NucleiDataset(root, "train")
    val_ds = NucleiDataset(root, "val")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_dice": [], "val_iou": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = bce_dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * imgs.size(0)
        epoch_loss /= len(train_ds)

        model.eval()
        dices, ious = [], []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                d, i = dice_iou_metrics(logits, masks)
                dices.append(d)
                ious.append(i)
        val_dice, val_iou = float(np.mean(dices)), float(np.mean(ious))

        history["train_loss"].append(epoch_loss)
        history["val_dice"].append(val_dice)
        history["val_iou"].append(val_iou)
        print(f"epoch {epoch:03d}  train_loss={epoch_loss:.4f}  "
              f"val_dice={val_dice:.4f}  val_iou={val_iou:.4f}")

    return model, history


# --------------------------------------------------------------------------
# Visualization: input / ground-truth / prediction, 3 val samples
# --------------------------------------------------------------------------
@torch.no_grad()
def visualize_predictions(model, root="nuclei_dataset", split="val", n_samples=3,
                           device=None, out_path="unet_val_predictions.png"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    ds = NucleiDataset(root, split)

    fig, axes = plt.subplots(n_samples, 3, figsize=(9, 3 * n_samples))
    for i in range(n_samples):
        img_t, mask_t = ds[i]
        logits = model(img_t.unsqueeze(0).to(device))
        pred = (torch.sigmoid(logits) > 0.5).float().cpu().squeeze().numpy()

        axes[i, 0].imshow(img_t.squeeze().numpy(), cmap="gray")
        axes[i, 0].set_title("Input")
        axes[i, 1].imshow(mask_t.squeeze().numpy(), cmap="gray")
        axes[i, 1].set_title("Ground truth")
        axes[i, 2].imshow(pred, cmap="gray")
        axes[i, 2].set_title("Predicted")
        for j in range(3):
            axes[i, j].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    model, history = train(epochs=20)
    torch.save(model.state_dict(), "unet_nuclei.pt")
    path = visualize_predictions(model)
    print("Saved validation prediction grid to:", path)
    print("Final val_dice=%.4f  val_iou=%.4f" % (history["val_dice"][-1], history["val_iou"][-1]))
