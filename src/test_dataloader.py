from torch.utils.data import DataLoader
from dataset import build_slice_index, CardiacSliceDataset


def main():
    samples = build_slice_index(raw_dir="data/raw", skip_empty_masks=False)
    dataset = CardiacSliceDataset(samples)

    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    images, masks = next(iter(loader))

    print("Batch image shape:", images.shape)
    print("Batch mask shape :", masks.shape)


if __name__ == "__main__":
    main()