from lime import lime_image


def explain_image(image, predict_fn, num_samples=1000, random_state=42):
    """Explain the top predicted class using LIME's default segmentation."""
    explainer = lime_image.LimeImageExplainer(random_state=random_state)
    return explainer.explain_instance(
        image, predict_fn, top_labels=1, num_samples=num_samples
    )
