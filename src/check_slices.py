import random
import SimpleITK as sitk
import matplotlib.pyplot as plt

from dataset import build_slice_index


def load_nifti(path):
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    return array


def main():
    samples = build_slice_index(raw_dir="data/raw", skip_empty_masks=False)
    sample = random.choice(samples)

    print("Random sample:")
    print(sample)

    img = load_nifti(sample["image_path"])
    mask = load_nifti(sample["mask_path"])
    idx = sample["slice_idx"]

    img_slice = img[idx]
    mask_slice = mask[idx]

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(img_slice, cmap="gray")
    plt.title("Image Slice")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask_slice)
    plt.title("Mask Slice")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(img_slice, cmap="gray")
    plt.imshow(mask_slice, alpha=0.4)
    plt.title("Overlay")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()