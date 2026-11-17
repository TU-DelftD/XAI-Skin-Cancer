from sklearn.metrics import accuracy_score, f1_score


def macro_f1(targets, predictions, num_classes):
    """Average F1 over all classes, including classes absent in this split."""
    return float(f1_score(
        targets, predictions, labels=list(range(num_classes)),
        average="macro", zero_division=0,
    ))


def accuracy(targets, predictions):
    return float(accuracy_score(targets, predictions))


def per_class_f1(targets, predictions, num_classes):
    return f1_score(targets, predictions, labels=list(range(num_classes)),
                    average=None, zero_division=0).tolist()


def loss_normalizer(criterion, labels):
    """Denominator of mean CrossEntropyLoss, including optional class weights."""
    if criterion.weight is not None:
        return criterion.weight[labels].sum().item()
    return labels.size(0)


def average_loss(total_loss, num_samples):
    return total_loss / num_samples


def calculate_metrics(targets, predictions, num_classes):
    return {
        "macro_f1": macro_f1(targets, predictions, num_classes),
        "accuracy": accuracy(targets, predictions),
        "per_class_f1": per_class_f1(targets, predictions, num_classes),
    }
