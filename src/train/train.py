import torch

from ..evaluation.evaluation import evaluate
from ..evaluation.metrics import average_loss, calculate_metrics


def train_step(model, dataloader, criterion, optimizer, device, num_classes=7):
    """Train one epoch; criterion must use mean reduction without class weights."""
    model.train()
    total_loss = 0.0
    targets, predictions = [], []

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())

    if not targets:
        raise ValueError("Training dataloader is empty")

    return {
        "loss": average_loss(total_loss, len(targets)),
        **calculate_metrics(targets, predictions, num_classes),
    }


def test_step(model, dataloader, criterion, device, num_classes=7):
    """Run validation or testing for one complete split."""
    return evaluate(model, dataloader, criterion, device, num_classes)


def print_metrics(name, metrics):
    print(
        f"{name}: loss={metrics['loss']:.4f} | "
        f"macro_f1={metrics['macro_f1']:.4f} | "
        f"accuracy={metrics['accuracy']:.4f}",
        flush=True,
    )


def train(model, train_loader, val_loader, optimizer, epochs=1,
          device=None, num_classes=7):
    """Fit a classifier and return per-epoch training and validation metrics."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}", flush=True)
        train_metrics = train_step(
            model, train_loader, criterion, optimizer, device, num_classes,
        )
        val_metrics = test_step(model, val_loader, criterion, device, num_classes)
        history.append({"train": train_metrics, "val": val_metrics})
        print_metrics("Train", train_metrics)
        print_metrics("Validation", val_metrics)

    return history
