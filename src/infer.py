import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import os

from dataset import build_slice_index, split_by_patient, CardiacSliceDataset
from model import UNet


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # load data
    samples = build_slice_index(raw_dir="data/raw", skip_empty_masks=True)
    train_samples, val_samples = split_by_patient(samples, train_ratio=0.8)

    val_dataset = CardiacSliceDataset(val_samples)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=True)

    # load model
    model = UNet(in_channels=1, num_classes=4).to(device)
    model.load_state_dict(torch.load("outputs/checkpoints/best_unet.pth", map_location=device))
    model.eval()

    # create folder
    os.makedirs("outputs/figures", exist_ok=True)

    # ambil 5 sample
    for i, (images, masks) in enumerate(val_loader):
        if i >= 5:
            break

        images = images.to(device)
        masks = masks.to(device)

        with torch.no_grad():
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

        img = images[0].cpu().squeeze(0).numpy()
        gt = masks[0].cpu().numpy()
        pred = preds[0].cpu().numpy()

        plt.figure(figsize=(16, 4))

        plt.subplot(1, 4, 1)
        plt.imshow(img, cmap="gray")
        plt.title("Image")
        plt.axis("off")

        plt.subplot(1, 4, 2)
        plt.imshow(gt)
        plt.title("Ground Truth")
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.imshow(pred)
        plt.title("Prediction")
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.imshow(img, cmap="gray")
        plt.imshow(pred, alpha=0.4)
        plt.title("Overlay")
        plt.axis("off")

        save_path = f"outputs/figures/sample_{i+1}.png"
        plt.savefig(save_path)
        plt.close()

        print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()