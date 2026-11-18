from pathlib import Path

import torch

from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

if __package__:
    from .dataset import SkinCancerDataset
else:
    from dataset import SkinCancerDataset



DATA_DIR = Path(__file__).resolve().parent / "data"

IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]



def get_transforms(train=False, augmentation=True):

    transform_list = [
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=InterpolationMode.BICUBIC
        )
    ]

    if train and augmentation:

        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15)
        ])

    transform_list.extend([
        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])

    return transforms.Compose(transform_list)



def create_dataloaders(
    batch_size=32,
    num_workers=2,
    augmentation=True,
    train_sampler=None,
    data_dir=DATA_DIR
):

    data_dir = Path(data_dir)

    images_dir = data_dir / "images"
    splits_dir = data_dir / "splits"

    # Datasets
    train_dataset = SkinCancerDataset(
        csv_path=splits_dir / "train.csv",
        images_dir=images_dir,
        transform=get_transforms(
            train=True,
            augmentation=augmentation
        )
    )

    val_dataset = SkinCancerDataset(
        csv_path=splits_dir / "val.csv",
        images_dir=images_dir,
        transform=get_transforms(train=False)
    )

    test_dataset = SkinCancerDataset(
        csv_path=splits_dir / "test.csv",
        images_dir=images_dir,
        transform=get_transforms(train=False)
    )

    # Hardware settings
    pin_memory = torch.cuda.is_available()

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader
