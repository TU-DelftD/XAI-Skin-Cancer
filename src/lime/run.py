import argparse
import json
from pathlib import Path

import matplotlib

from ..dataset.dataloader import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description="Explain a skin cancer CNN prediction")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Saved model checkpoint")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--mask", type=Path, help="Optional binary lesion mask")
    args = parser.parse_args()
    if args.num_samples < 2:
        parser.error("--num-samples must be at least 2")
    if not 0 <= args.random_state < 2**32:
        parser.error("--random-state must be in [0, 2**32)")
    for path in (args.image, args.checkpoint, args.mask):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image

    from .evaluation import feature_importance, local_fidelity, mask_alignment
    from .explainer import explain_image
    from .predictor import load_model, make_predict_fn
    from .visualization import (
        contribution_mask,
        plot_contributions,
        plot_feature_importance,
        plot_segmentation,
        plot_summary,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform, classes = load_model(args.checkpoint, device)
    predict_fn = make_predict_fn(model, device, transform)
    with Image.open(args.image) as source:
        image = np.asarray(source.convert("RGB"))

    probabilities = predict_fn(image[None])[0]
    explanation = explain_image(image, predict_fn, args.num_samples, args.random_state)
    class_index = explanation.top_labels[0]
    class_name = classes[class_index]
    num_features = 5

    metrics = {
        "predicted_class": class_name,
        "class_probabilities": dict(zip(classes, probabilities.tolist())),
        "lime_parameters": {
            "num_samples": args.num_samples,
            "top_labels": 1,
            "random_state": args.random_state,
            "segmentation": "quickshift",
            "highlighted_features_per_sign": num_features,
        },
        "local_surrogate_r2": local_fidelity(explanation, class_index),
        "feature_importance": feature_importance(explanation, class_index),
    }
    mask_path = args.mask or DATA_DIR / "masks" / f"{args.image.stem}_segmentation.png"
    if mask_path.is_file():
        with Image.open(mask_path) as source:
            mask = source.convert("L").resize(
                (image.shape[1], image.shape[0]), Image.Resampling.NEAREST
            )
            lesion_mask = np.asarray(mask) > 0
        positive = contribution_mask(explanation, class_index, True, num_features)
        metrics["positive_region_overlap"] = mask_alignment(positive, lesion_mask)

    output = Path("results") / "lime" / args.image.stem
    output.mkdir(parents=True, exist_ok=True)
    plt.close(plot_segmentation(explanation, output / "segmentation.png"))
    plt.close(plot_contributions(
        explanation, class_index, True, output / "positive_regions.png",
        num_features=num_features,
    ))
    plt.close(plot_contributions(
        explanation, class_index, False, output / "negative_regions.png",
        num_features=num_features,
    ))
    plt.close(plot_feature_importance(explanation, class_index, output / "feature_importance.png"))
    plt.close(plot_summary(
        explanation, class_index, class_name, output / "summary.png", num_features=num_features
    ))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Predicted class: {class_name} ({probabilities[class_index]:.3f})")
    print(f"Local surrogate R²: {metrics['local_surrogate_r2']:.3f}")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
