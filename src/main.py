import argparse
from pathlib import Path
import sys

import torch

# Support running this file directly as well as `python -m src.main`.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "src"

from .dataset.dataloader import create_dataloaders
from .dataset.dataset import CLASSES
from .evaluation.evaluation import evaluate
from .models.CNN import SkinCancerCNN
from .train.train import print_metrics, train


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the baseline CNN")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers,
    )
    print(f"Device: {device} | Train: {len(train_loader.dataset)} | "
          f"Validation: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}",
          flush=True)
    model = SkinCancerCNN(num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train(model, train_loader, val_loader, optimizer,
          epochs=args.epochs, device=device, num_classes=len(CLASSES))
    metrics = evaluate(model, test_loader, torch.nn.CrossEntropyLoss(),
                       device, num_classes=len(CLASSES))
    print_metrics("Test", metrics)


if __name__ == "__main__":
    main()
