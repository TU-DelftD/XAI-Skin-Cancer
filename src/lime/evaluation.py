from collections.abc import Mapping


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
