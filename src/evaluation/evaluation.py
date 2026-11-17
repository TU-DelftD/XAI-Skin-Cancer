import torch

from .metrics import average_loss, calculate_metrics


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, num_classes=7):
    """Evaluate a split; criterion must use mean reduction without class weights."""
    model.eval()
    total_loss = 0.0
    targets, predictions = [], []

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())

    if not targets:
        raise ValueError("Evaluation dataloader is empty")

    return {
        "loss": average_loss(total_loss, len(targets)),
        **calculate_metrics(targets, predictions, num_classes),
    }
