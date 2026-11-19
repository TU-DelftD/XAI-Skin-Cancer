from lime import lime_image
from sklearn.linear_model import Ridge

from ..segmentation import BLACK_MASK_VALUE, generate_superpixels


class RecordingRidge(Ridge):
    """Keep the data and predictions from the most recent LIME fit."""

    def fit(self, X, y, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        self.features_ = X.copy()
        self.targets_ = y.copy()
        self.sample_weights_ = sample_weight.copy() if sample_weight is not None else None
        self.predictions_ = self.predict(X)
        return self


def explain_image(
    image, predict_fn, num_samples=1000, random_state=42, *,
    labels=None, segmentation_fn=None, model_regressor=None, legacy_segmentation=False,
    num_features=100000,
):
    """Explain the top prediction or the specified labels in order."""
    if segmentation_fn is None and not legacy_segmentation:
        segments = generate_superpixels(image)

        def segmentation_fn(_image):
            return segments

    explainer = lime_image.LimeImageExplainer(random_state=random_state)
    explanation = explainer.explain_instance(
        image, predict_fn, labels=labels, top_labels=1 if labels is None else None,
        num_samples=num_samples, num_features=num_features, segmentation_fn=segmentation_fn,
        hide_color=BLACK_MASK_VALUE, model_regressor=model_regressor,
    )
    if labels is not None:
        # LIME 0.2.0.1 retains only the final label's score and prediction.
        if not isinstance(explanation.score, dict):
            explanation.score = {labels[-1]: explanation.score}
        if not isinstance(explanation.local_pred, dict):
            explanation.local_pred = {labels[-1]: explanation.local_pred}
    return explanation
