import matplotlib.pyplot as plt
from dataset import build_slice_index, CardiacSliceDataset
import torch


def main():
    samples = build_slice_index(raw_dir="data/raw", skip_empty_masks=True)
    dataset = CardiacSliceDataset(samples)

    img, mask = dataset[0]

    img_np = img.squeeze(0).numpy()
    mask_np = mask.numpy()

    print("Mask labels:", torch.unique(mask))

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(img_np, cmap="gray")
    plt.title("Resized Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask_np)
    plt.title("Resized Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(img_np, cmap="gray")
    plt.imshow(mask_np, alpha=0.4)
    plt.title("Overlay")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()