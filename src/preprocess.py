from pathlib import Path
import SimpleITK as sitk
import matplotlib.pyplot as plt
import numpy as np


def load_nifti(path):
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    return array


def main():
    raw_dir = Path("data/raw")

    # ambil 1 patient
    patients = sorted(raw_dir.glob("patient*"))
    patient = patients[0]

    print("Using patient:", patient.name)

    # ambil image + mask
    image_file = sorted(patient.glob("*frame01.nii.gz"))[0]
    mask_file = sorted(patient.glob("*frame01_gt.nii.gz"))[0]

    print("Image file:", image_file.name)
    print("Mask file :", mask_file.name)

    img = load_nifti(image_file)
    mask = load_nifti(mask_file)

    print("\n=== SHAPE INFO ===")
    print("Image shape:", img.shape)
    print("Mask shape :", mask.shape)

    print("\n=== LABEL CHECK ===")
    print("Unique mask values:", np.unique(mask))

    # ambil slice tengah
    idx = img.shape[0] // 2

    plt.figure(figsize=(12, 4))

    # MRI
    plt.subplot(1, 3, 1)
    plt.imshow(img[idx], cmap="gray")
    plt.title("MRI Image")
    plt.axis("off")

    # Mask
    plt.subplot(1, 3, 2)
    plt.imshow(mask[idx])
    plt.title("Mask")
    plt.axis("off")

    # Overlay
    plt.subplot(1, 3, 3)
    plt.imshow(img[idx], cmap="gray")
    plt.imshow(mask[idx], alpha=0.4)
    plt.title("Overlay")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()