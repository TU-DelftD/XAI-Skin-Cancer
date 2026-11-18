import torch

from dataloader import create_dataloaders


def main():

    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=32,
        num_workers=2,
        augmentation=True
    )

    print("\n===== DATASET SIZES =====")

    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))

    print("\n===== BATCH TEST =====")

    images, labels = next(iter(train_loader))

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

    print("Images dtype:", images.dtype)
    print("Labels dtype:", labels.dtype)

    print("\nFirst batch labels:")
    print(labels)

    assert images.shape == (32, 3, 224, 224)
    assert labels.shape == (32,)

    assert labels.min() >= 0
    assert labels.max() < 7

    assert len(train_loader.dataset) == 7152
    assert len(val_loader.dataset) == 1432
    assert len(test_loader.dataset) == 1431

    print("\n✅ DataLoader test passed!")


if __name__ == "__main__":
    main()