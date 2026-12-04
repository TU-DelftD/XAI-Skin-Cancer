"""Evaluation of signed attributions on a shared superpixel map."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from ..segmentation import BLACK_MASK_VALUE

PERTURBATION_SETTINGS = {
    "brightness_multiplier": 1.02,
    "contrast_multiplier": 1.02,
    "gaussian_noise_std": 0.01,
}


def mask_superpixels(image: np.ndarray, segments: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Black out hidden regions in RGB space before CNN preprocessing."""
    return np.where(visible[segments][..., None], image, BLACK_MASK_VALUE)


def faithfulness_curves(image, segments, weights, predict_fn, target, original, black, batch_size):
    """Return area fractions and target probabilities for each ranking prefix."""
    ranking = np.argsort(-weights, kind="stable")
    counts = np.bincount(segments.ravel(), minlength=len(weights))
    fractions = np.r_[0.0, counts[ranking].cumsum() / segments.size]
    deletion = np.empty(len(weights) + 1)
    insertion = np.empty_like(deletion)
    deletion[[0, -1]] = original, black
    insertion[[0, -1]] = black, original
    ranks = np.argsort(ranking)
    for start in range(1, len(weights), batch_size):
        stop = min(start + batch_size, len(weights))
        batch = np.empty((stop - start, *image.shape), dtype=image.dtype)
        for curve, remove in ((deletion, True), (insertion, False)):
            for index, step in enumerate(range(start, stop)):
                visible = ranks >= step
                batch[index] = mask_superpixels(image, segments, visible if remove else ~visible)
            curve[start:stop] = predict_fn(batch)[:, target]
    return fractions, deletion, insertion


def curve_auc(fractions: np.ndarray, probabilities: np.ndarray) -> float:
    """Integrate target probability over the changed pixel fraction."""
    return float(np.trapezoid(probabilities, fractions))


def attribution_similarity(original: np.ndarray, perturbed: np.ndarray):
    """Return cosine and Spearman similarity, with None for undefined cases."""
    norm = np.linalg.norm(original) * np.linalg.norm(perturbed)
    cosine = float(np.clip(np.dot(original, perturbed) / norm, -1, 1)) if norm else None
    spearman = None
    if np.ptp(original) > 0 and np.ptp(perturbed) > 0:
        spearman = float(spearmanr(original, perturbed).statistic)
    return cosine, spearman


def perturb_images(image: np.ndarray, seed: int):
    """Yield three deterministic perturbations in the original RGB representation."""
    rgb = image.astype(float) / 255
    center = rgb.mean(axis=(0, 1), keepdims=True)
    rng = np.random.default_rng(seed)
    for name, perturbed in (
        ("brightness", rgb * PERTURBATION_SETTINGS["brightness_multiplier"]),
        ("contrast", center + (rgb - center) * PERTURBATION_SETTINGS["contrast_multiplier"]),
        ("gaussian_noise", rgb + rng.normal(0, PERTURBATION_SETTINGS["gaussian_noise_std"], rgb.shape)),
    ):
        yield name, np.rint(np.clip(perturbed, 0, 1) * 255).astype(np.uint8)


def load_lesion_mask(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    """Read a binary lesion mask in the attribution map's coordinates."""
    if not path.is_file():
        return None
    with Image.open(path) as source:
        return np.asarray(source.convert("L").resize(shape[::-1], Image.Resampling.NEAREST)) > 0


def attribution_mass_inside_lesion(weights, segments, lesion_mask):
    """Measure positive mass in the lesion, conserving each region's mass."""
    positive = np.maximum(weights, 0)
    total = positive.sum()
    if lesion_mask is None or not total:
        return None
    counts = np.bincount(segments.ravel(), minlength=len(weights))
    lesion_counts = np.bincount(segments[lesion_mask], minlength=len(weights))
    return float(np.clip(np.dot(positive, lesion_counts / counts) / total, 0, 1))
