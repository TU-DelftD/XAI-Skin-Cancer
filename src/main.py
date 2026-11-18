import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

# Support running this file directly as well as `python -m src.main`.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "src"

from .dataset.dataloader import create_dataloaders
from .dataset.dataset import CLASSES
from .evaluation.evaluation import evaluate
from .models.CNN import SkinCancerCNN, save_cnn
from .imbalance.class_weights import calculate_class_weights
from .imbalance.augmentation import strong_augmentation
from .imbalance.downsampling import DownsamplingSampler
from .train.train import print_metrics, train


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the baseline CNN")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--strong-augmentation", action="store_true")
    parser.add_argument("--downsampling", action="store_true")
    parser.add_argument("--save-checkpoint", type=Path, help="Save CNN weights after training")
    args = parser.parse_args()
    if args.class_weights and args.downsampling:
        parser.error("Choose class weights or downsampling to avoid correcting imbalance twice")

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers,
    )
    class_weights = None
    if args.class_weights:
        class_weights = calculate_class_weights(train_loader.dataset.labels, len(CLASSES))
        print("Class weights:", dict(zip(CLASSES, class_weights.tolist())), flush=True)
    if args.strong_augmentation:
        train_loader.dataset.transform = strong_augmentation()
    if args.downsampling:
        sampler = DownsamplingSampler(train_loader.dataset.labels, len(CLASSES))
        train_loader = DataLoader(
            train_loader.dataset, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.num_workers, pin_memory=device == "cuda",
        )
    print(f"Training samples per epoch: {len(train_loader.sampler)}", flush=True)
    print(f"Device: {device} | Train: {len(train_loader.dataset)} | "
          f"Validation: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}",
          flush=True)
    model = SkinCancerCNN(num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train(model, train_loader, val_loader, optimizer,
          epochs=args.epochs, device=device, num_classes=len(CLASSES),
          class_weights=class_weights)
    if args.save_checkpoint is not None:
        save_cnn(model, args.save_checkpoint)
        print(f"Checkpoint saved to {args.save_checkpoint}", flush=True)
    metrics = evaluate(model, test_loader, torch.nn.CrossEntropyLoss(),
                       device, num_classes=len(CLASSES))
    print_metrics("Test", metrics)


if __name__ == "__main__":
    main()
