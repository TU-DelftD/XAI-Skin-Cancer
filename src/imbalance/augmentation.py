from torchvision import transforms
from torchvision.transforms import InterpolationMode

from ..dataset.dataloader import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def strong_augmentation():
    """Stronger random transformations for training images only."""
    return transforms.Compose([
        transforms.RandomResizedCrop(
            IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30, interpolation=InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
