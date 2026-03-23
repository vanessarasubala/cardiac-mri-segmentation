from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import build_slice_index, split_by_patient, CardiacSliceDataset
from model import UNet


def dice_score(preds, targets, num_classes=4, eps=1e-6):
    """
    preds: [B, H, W]
    targets: [B, H, W]
    """
    dice_per_class = []

    for cls in range(num_classes):
        pred_cls = (preds == cls).float()
        target_cls = (targets == cls).float()

        intersection = (pred_cls * target_cls).sum()
        union = pred_cls.sum() + target_cls.sum()

        dice = (2.0 * intersection + eps) / (union + eps)
        dice_per_class.append(dice.item())

    return dice_per_class


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0

    for images, masks in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)               # [B, 4, H, W]
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    dice_scores = []

    for images, masks in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        loss = criterion(outputs, masks)
        running_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)  # [B, H, W]
        batch_dice = dice_score(preds, masks, num_classes=4)
        dice_scores.append(batch_dice)

    avg_loss = running_loss / len(loader)

    avg_dice = [0.0, 0.0, 0.0, 0.0]
    for ds in dice_scores:
        for i in range(4):
            avg_dice[i] += ds[i]

    avg_dice = [x / len(dice_scores) for x in avg_dice]
    mean_dice = sum(avg_dice[1:]) / 3.0  # ignore background for main metric

    return avg_loss, avg_dice, mean_dice


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1) Build samples
    samples = build_slice_index(raw_dir="data/raw", skip_empty_masks=True)
    train_samples, val_samples = split_by_patient(samples, train_ratio=0.8)

    train_samples = train_samples[:200]
    val_samples = val_samples[:50]

    print("Total samples:", len(samples))
    print("Train samples:", len(train_samples))
    print("Val samples:", len(val_samples))

    # 2) Dataset and DataLoader
    train_dataset = CardiacSliceDataset(train_samples)
    val_dataset = CardiacSliceDataset(val_samples)

    print("\n=== DEBUG MASK LABELS ===")
    for i in range(5):
        _, m = train_dataset[i]
        print(f"Sample {i} labels:", torch.unique(m))

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0)

    # 3) Model
    model = UNet(in_channels=1, num_classes=4).to(device)

    # 4) Loss and optimizer
    class_weights = torch.tensor([0.2, 1.0, 1.0, 1.0], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 5) Train loop
    num_epochs = 5
    best_val_loss = float("inf")

    Path("outputs/checkpoints").mkdir(parents=True, exist_ok=True)

    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, avg_dice, mean_dice = validate(model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss  : {val_loss:.4f}")
        print(f"Dice BG   : {avg_dice[0]:.4f}")
        print(f"Dice RV   : {avg_dice[1]:.4f}")
        print(f"Dice MYO  : {avg_dice[2]:.4f}")
        print(f"Dice LV   : {avg_dice[3]:.4f}")
        print(f"Mean Dice : {mean_dice:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "outputs/checkpoints/best_unet.pth")
            print("Saved best model.")

    print("\nTraining finished.")
    print("Best model saved to outputs/checkpoints/best_unet.pth")


if __name__ == "__main__":
    main()