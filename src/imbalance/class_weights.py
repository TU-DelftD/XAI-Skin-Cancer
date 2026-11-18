import torch


def calculate_class_weights(labels, num_classes=7):
    """Inverse class frequencies computed only from the training labels."""
    counts = torch.bincount(torch.as_tensor(labels, dtype=torch.long), minlength=num_classes)
    if (counts == 0).any():
        raise ValueError("Each class must have at least one training sample")
    return counts.sum() / (num_classes * counts.float())
