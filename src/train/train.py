import torch

from ..evaluation.evaluation import evaluate
from ..evaluation.metrics import average_loss, calculate_metrics, loss_normalizer
from ..dataset.dataset import CLASSES


def train_step(model, dataloader, criterion, optimizer, device, num_classes=7):
    """Train one epoch using CrossEntropyLoss with mean reduction."""
    model.train()
    total_loss = 0.0
    total_weight = 0.0
    targets, predictions = [], []

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        weight = loss_normalizer(criterion, labels)
        total_loss += loss.item() * weight
        total_weight += weight
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())

    if not targets:
        raise ValueError("Training dataloader is empty")

    return {
        "loss": average_loss(total_loss, total_weight),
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
    scores = metrics["per_class_f1"]
    names = CLASSES if len(scores) == len(CLASSES) else list(range(len(scores)))
    print("F1 per class: " + " | ".join(
        f"{label}={score:.4f}" for label, score in zip(names, scores)
    ), flush=True)


def train(model, train_loader, val_loader, optimizer, epochs=1,
          device=None, num_classes=7, class_weights=None):
    """Fit a classifier and return per-epoch training and validation metrics."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    weights = class_weights.to(device) if class_weights is not None else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    val_criterion = torch.nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}", flush=True)
        train_metrics = train_step(
            model, train_loader, criterion, optimizer, device, num_classes,
        )
        val_metrics = test_step(model, val_loader, val_criterion, device, num_classes)
        history.append({"train": train_metrics, "val": val_metrics})
        print_metrics("Train", train_metrics)
        print_metrics("Validation", val_metrics)

    return history
