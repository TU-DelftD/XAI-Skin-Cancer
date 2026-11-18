import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import mark_boundaries

from ..evaluation import feature_importance


def _axes(ax):
    return plt.subplots()[1] if ax is None else ax


def _finish(ax, path):
    if path is not None:
        ax.figure.savefig(path, dpi=150, bbox_inches="tight")
    return ax.figure


def _plot_image(image, title, path, ax):
    ax = _axes(ax)
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")
    return _finish(ax, path)


def plot_original(image, path=None, *, ax=None):
    return _plot_image(image, "Original image", path, ax)


def plot_segmentation(explanation, path=None, *, ax=None):
    image = mark_boundaries(explanation.image, explanation.segments)
    return _plot_image(image, "Superpixels", path, ax)


def contribution_mask(explanation, class_index, positive, num_features=5):
    """Select the strongest superpixels of the requested sign."""
    _, mask = explanation.get_image_and_mask(
        class_index, positive_only=positive, negative_only=not positive,
        num_features=num_features,
    )
    return mask.astype(bool)


def plot_contributions(
    explanation, class_index, positive, path=None, *, num_features=5, ax=None
):
    mask = contribution_mask(explanation, class_index, positive, num_features)
    image = explanation.image.astype(float) / 255
    color = np.array([0, 1, 0] if positive else [1, 0, 0])
    image[mask] = 0.6 * image[mask] + 0.4 * color
    title = "Positive contributions" if positive else "Negative contributions"
    return _plot_image(image, title, path, ax)


def plot_feature_importance(explanation, class_index, path=None, *, limit=10, ax=None):
    ax = _axes(ax)
    features = feature_importance(explanation, class_index, limit)
    labels = [str(item["superpixel"]) for item in features]
    weights = [item["coefficient"] for item in features]
    ax.barh(labels, weights, color=["green" if w >= 0 else "red" for w in weights])
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="LIME coefficient", ylabel="Superpixel", title="Feature importance")
    return _finish(ax, path)


def plot_summary(explanation, class_index, class_name, path=None, *, num_features=5):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    fig.suptitle(f"LIME explanation for {class_name}")
    plot_original(explanation.image, ax=axes[0, 0])
    plot_segmentation(explanation, ax=axes[0, 1])
    plot_contributions(explanation, class_index, True, num_features=num_features, ax=axes[0, 2])
    plot_contributions(explanation, class_index, False, num_features=num_features, ax=axes[1, 0])
    plot_feature_importance(explanation, class_index, ax=axes[1, 1])
    axes[1, 2].axis("off")
    return _finish(axes[0, 0], path)
