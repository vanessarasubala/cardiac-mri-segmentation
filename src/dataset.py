from pathlib import Path
import SimpleITK as sitk
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F


TARGET_SIZE = (256, 256)


def load_nifti(path):
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    return array


def get_patient_dirs(raw_dir="data/raw"):
    raw_path = Path(raw_dir)
    return sorted([p for p in raw_path.glob("patient*") if p.is_dir()])


def find_image_mask_pairs(patient_dir):
    image_files = sorted(patient_dir.glob("*frame*.nii.gz"))
    pairs = []

    for img_path in image_files:
        if "_gt" in img_path.name:
            continue

        mask_path = img_path.parent / img_path.name.replace(".nii.gz", "_gt.nii.gz")
        if mask_path.exists():
            pairs.append((img_path, mask_path))

    return pairs


def build_slice_index(raw_dir="data/raw", skip_empty_masks=False):
    patients = get_patient_dirs(raw_dir)
    samples = []

    for patient_dir in patients:
        pairs = find_image_mask_pairs(patient_dir)

        for img_path, mask_path in pairs:
            img = load_nifti(img_path)
            mask = load_nifti(mask_path)

            assert img.shape == mask.shape

            for i in range(img.shape[0]):
                mask_slice = mask[i]

                if skip_empty_masks and np.max(mask_slice) == 0:
                    continue

                samples.append({
                    "patient_id": patient_dir.name,
                    "image_path": str(img_path),
                    "mask_path": str(mask_path),
                    "slice_idx": i
                })

    return samples


def split_by_patient(samples, train_ratio=0.8):
    patient_ids = sorted(list(set(s["patient_id"] for s in samples)))

    split = int(len(patient_ids) * train_ratio)
    train_ids = set(patient_ids[:split])
    val_ids = set(patient_ids[split:])

    train_samples = [s for s in samples if s["patient_id"] in train_ids]
    val_samples = [s for s in samples if s["patient_id"] in val_ids]

    return train_samples, val_samples


def normalize_image(x):
    x = x.astype(np.float32)
    if x.max() > x.min():
        x = (x - x.min()) / (x.max() - x.min())
    return x


def resize(img, mask):
    img = torch.tensor(img).unsqueeze(0).unsqueeze(0).float()
    mask = torch.tensor(mask).unsqueeze(0).unsqueeze(0).float()

    img = F.interpolate(img, size=TARGET_SIZE, mode="bilinear", align_corners=False)
    mask = F.interpolate(mask, size=TARGET_SIZE, mode="nearest")

    return img.squeeze(0), mask.squeeze().long()


class CardiacSliceDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        img = load_nifti(s["image_path"])
        mask = load_nifti(s["mask_path"])

        img_slice = normalize_image(img[s["slice_idx"]])
        mask_slice = mask[s["slice_idx"]]

        img, mask = resize(img_slice, mask_slice)

        return img, mask