import json

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from ..evaluation import local_fidelity
from ..explainer import explain_image
from . import plot_original


def _save(fig, path):
    if path is not None:
        fig.savefig(path, dpi=220, bbox_inches="tight")
    return fig


def signed_coefficients(explanation, class_index):
    """Map each pixel to its superpixel's signed LIME coefficient."""
    values = np.zeros(explanation.segments.shape, dtype=float)
    for segment, weight in explanation.local_exp[class_index]:
        values[explanation.segments == segment] = weight
    return values


def _overlay_panels(panels, path, *, original=None, title=None):
    limit = max(np.abs(values).max() for _, values, _ in panels) or 1.0
    norm = Normalize(-limit, limit)
    width = len(panels) + (original is not None)
    fig, axes = plt.subplots(1, width, figsize=(3.4 * width + 0.8, 4), layout="constrained")
    axes = np.atleast_1d(axes)
    if original is not None:
        plot_original(original, ax=axes[0])
        axes = axes[1:]
    for ax, (image, values, label) in zip(axes, panels):
        ax.imshow(image)
        opacity = 0.75 * np.abs(values) / limit
        overlay = ax.imshow(values, cmap="RdBu_r", norm=norm, alpha=opacity)
        ax.set_title(label)
        ax.axis("off")
    fig.colorbar(overlay, ax=list(axes), label="LIME coefficient", shrink=0.8)
    if title is not None:
        fig.suptitle(title)
    return _save(fig, path)


def plot_signed_heatmap(explanation, class_index, class_name, path=None):
    values = signed_coefficients(explanation, class_index)
    return _overlay_panels(
        [(explanation.image, values, f"LIME · {class_name}")],
        path, original=explanation.image,
    )


def plot_class_comparison(explanation, class_indices, classes, probabilities, path=None):
    panels = [
        (explanation.image, signed_coefficients(explanation, index),
         f"LIME · {classes[index]}\nCNN probability {probabilities[index]:.3f}")
        for index in class_indices
    ]
    return _overlay_panels(panels, path)


def plot_cnn_vs_whitebox(explanation, class_index, class_name, cnn_prediction, path=None):
    predictions = explanation.local_pred
    if isinstance(predictions, dict):
        predictions = predictions[class_index]
    elif len(explanation.local_exp) != 1 or class_index not in explanation.local_exp:
        raise ValueError("LIME did not report a separate prediction for this class")
    whitebox = float(np.asarray(predictions).item())
    score = local_fidelity(explanation, class_index)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    bars = ax.bar(["CNN", "White Box"], [cnn_prediction, whitebox], color=["#386a98", "#9e5842"])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.margins(y=0.18)
    ax.set(
        ylabel="Prediction",
        title=f"CNN vs White Box · {class_name}\n"
              f"Absolute difference {abs(cnn_prediction - whitebox):.3f} · Local R² {score:.3f}",
    )
    return _save(fig, path)


def plot_lime_stability(
    explanation, predict_fn, class_index, class_name, num_samples, path=None, *,
    seeds=(10, 20, 30, 40, 50),
):
    def fixed_segmentation(_image):
        return explanation.segments

    panels = []
    for seed in seeds:
        run = explain_image(
            explanation.image, predict_fn, num_samples, seed,
            labels=(class_index,), segmentation_fn=fixed_segmentation,
        )
        panels.append((run.image, signed_coefficients(run, class_index), f"Seed {seed}"))
    return _overlay_panels(panels, path, title=f"LIME stability · {class_name}")


def plot_fidelity_scatter(explanation, class_index, class_name, regressor, path=None):
    cnn = regressor.targets_
    whitebox = regressor.predictions_
    score = local_fidelity(explanation, class_index)
    # The first row is the original image.
    cnn, whitebox = cnn[1:], whitebox[1:]
    bounds = [min(cnn.min(), whitebox.min()), max(cnn.max(), whitebox.max())]
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.scatter(cnn, whitebox, s=16, alpha=0.45)
    ax.plot(bounds, bounds, "--", color="0.35", label="y = x")
    ax.set(
        xlabel="CNN Prediction", ylabel="White Box Prediction",
        title=f"Local fidelity · {class_name}\nWeighted R² {score:.3f} · "
              f"{len(cnn)} perturbations ({len(cnn) + 1} fit samples)",
    )
    ax.legend()
    return _save(fig, path)


def plot_samples_vs_fidelity(
    explanation, predict_fn, class_index, class_name, path=None, *, results_path=None,
    num_samples_list=(100, 250, 500, 1000, 2000), seeds=(10, 20, 30),
):
    def fixed_segmentation(_image):
        return explanation.segments

    results = []
    for num_samples in num_samples_list:
        scores = []
        for seed in seeds:
            run = explain_image(
                explanation.image, predict_fn, num_samples, seed,
                labels=(class_index,), segmentation_fn=fixed_segmentation,
            )
            scores.append(local_fidelity(run, class_index))
        results.append({
            "num_samples": num_samples,
            "r2_by_seed": dict(zip(seeds, scores)),
            "mean_r2": float(np.mean(scores)),
            "std_r2": float(np.std(scores)),
        })

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.errorbar(
        [row["num_samples"] for row in results],
        [row["mean_r2"] for row in results],
        yerr=[row["std_r2"] for row in results],
        fmt="o-", capsize=4, label="Mean ± standard deviation",
    )
    ax.set(
        xlabel="Number of Perturbation Samples", ylabel="Local Fidelity (R²)",
        title=f"Samples vs fidelity · {class_name}",
    )
    ax.legend()
    if results_path is not None:
        data = {"class_name": class_name, "class_index": class_index, "results": results}
        results_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return _save(fig, path)
