"""Optional notebook-inspired diagnostics on the project's superpixels."""

import numpy as np
import torch

from .explanation_metrics import mask_superpixels


def localisation_diagnostics(quantus, segments, weights, lesion):
    """Use model-free Quantus metrics on positive attributions and a lesion mask."""
    if quantus is None or lesion is None or not lesion.any() or not (weights > 0).any():
        return {}
    positive = np.maximum(weights, 0)
    counts = np.bincount(segments.ravel(), minlength=len(weights))
    density = (positive / counts)[segments]
    options = dict(abs=False, normalise=False, disable_warnings=True)
    masks = lesion[None, None]
    mass = quantus.RelevanceMassAccuracy(**options).evaluate_batch(
        a_batch=density[None, None], s_batch=masks,
    )
    point = quantus.PointingGame(**options).evaluate_batch(
        a_batch=positive[segments][None, None], s_batch=masks,
    )
    return {"attribution_mass_inside_lesion": float(mass[0]), "pointing_game": float(point[0])}


def coalition_infidelity(infidelity, image, segments, weights, predict, target, original, seed):
    """Measure Captum infidelity in binary superpixel space using black coalitions."""
    if infidelity is None:
        return None
    rng = np.random.default_rng(seed)
    inputs = torch.ones((1, len(weights)), dtype=torch.float64)

    def perturb(visible):
        removed = torch.from_numpy(rng.random(tuple(visible.shape)) < 0.5).to(visible.dtype)
        return removed, visible - removed

    def forward(visible):
        masks = visible.numpy().astype(bool)
        probabilities = np.full(len(masks), original, dtype=np.float64)
        changed = ~masks.all(axis=1)
        if changed.any():
            images = np.stack([mask_superpixels(image, segments, mask) for mask in masks[changed]])
            probabilities[changed] = predict(images)[:, target]
        return torch.from_numpy(probabilities)

    score = infidelity(forward, perturb, inputs, torch.from_numpy(weights[None]),
                       n_perturb_samples=10)
    return float(score.item())
