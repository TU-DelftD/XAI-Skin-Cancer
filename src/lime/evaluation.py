from collections.abc import Mapping

import numpy as np

from .explainer import explain_image


def local_fidelity(explanation, class_index):
    """Return the weighted local surrogate R²."""
    score = explanation.score
    if isinstance(score, Mapping):
        return float(score[class_index])
    # LIME 0.2.0.1 stores only the last explained label's score.
    if len(explanation.local_exp) != 1 or class_index not in explanation.local_exp:
        raise ValueError("LIME did not report a separate score for this class")
    return float(score)


def feature_importance(explanation, class_index, limit=10):
    """Return coefficients ordered by absolute magnitude."""
    features = sorted(
        explanation.local_exp[class_index], key=lambda item: abs(item[1]), reverse=True
    )
    return [
        {"superpixel": int(segment), "coefficient": float(weight)}
        for segment, weight in features[:limit]
    ]


def mask_alignment(positive_mask, lesion_mask):
    """Return the fraction of highlighted pixels within the lesion."""
    highlighted = positive_mask.sum()
    if highlighted == 0:
        return None
    return float((positive_mask & lesion_mask).sum() / highlighted)


def superpixel_attributions(image, segments, predict_fn, target, num_samples, seed, *, with_fidelity=False):
    """Fit LIME on the fixed map and return all signed coefficients by label."""
    num_segments = int(segments.max()) + 1
    explanation = explain_image(
        image, predict_fn, num_samples=num_samples, random_state=seed,
        labels=(target,), segmentation_fn=lambda _: segments,
        num_features=num_segments,
    )
    weights = np.full(num_segments, np.nan)
    for label, coefficient in explanation.local_exp[target]:
        weights[label] = coefficient
    if not np.isfinite(weights).all():
        raise ValueError("LIME did not return a finite coefficient for every superpixel")
    return (weights, local_fidelity(explanation, target)) if with_fidelity else weights
