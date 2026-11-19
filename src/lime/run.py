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
    parser.add_argument(
        "--legacy-segmentation", action="store_true",
        help="Use LIME's default Quickshift settings and write to results/lime_legacy",
    )
    parser.add_argument("--mask", type=Path, help="Optional binary lesion mask")
    parser.add_argument("--target-class", help="Class code to explain (default: CNN top prediction)")
    parser.add_argument("--comparison-class", help="Second class code (default: highest other prediction)")
    parser.add_argument("--stability", action="store_true", help="Run the five-seed stability experiment")
    parser.add_argument("--samples-vs-fidelity", action="store_true", help="Run the sample-count experiment")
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
    from .explainer import RecordingRidge, explain_image
    from .predictor import load_model, make_predict_fn
    from .visualization import (
        contribution_mask,
        plot_contributions,
        plot_feature_importance,
        plot_segmentation,
        plot_summary,
    )
    from .visualization.advanced import (
        plot_class_comparison,
        plot_cnn_vs_whitebox,
        plot_fidelity_scatter,
        plot_lime_stability,
        plot_samples_vs_fidelity,
        plot_signed_heatmap,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform, classes = load_model(args.checkpoint, device)
    predict_fn = make_predict_fn(model, device, transform)
    with Image.open(args.image) as source:
        image = np.asarray(source.convert("RGB"))

    probabilities = predict_fn(image[None])[0]
    predicted_index = int(probabilities.argmax())
    for class_code in (args.target_class, args.comparison_class):
        if class_code is not None and class_code not in classes:
            parser.error(f"Unknown class {class_code!r}. Available classes: {', '.join(classes)}")
    class_index = classes.index(args.target_class) if args.target_class is not None else predicted_index
    other_indices = [index for index in range(len(classes)) if index != class_index]
    comparison_index = (
        classes.index(args.comparison_class) if args.comparison_class is not None
        else max(other_indices, key=probabilities.__getitem__)
    )
    if comparison_index == class_index:
        parser.error("--comparison-class must differ from the target class")

    # Fit the target last so the recorded neighborhood belongs to that class.
    regressor = RecordingRidge(alpha=1, random_state=args.random_state)
    explanation = explain_image(
        image, predict_fn, args.num_samples, args.random_state,
        labels=(comparison_index, class_index), model_regressor=regressor,
        legacy_segmentation=args.legacy_segmentation,
    )
    class_name = classes[class_index]
    num_features = 5

    metrics = {
        "predicted_class": classes[predicted_index],
        "target_class": class_name,
        "comparison_class": classes[comparison_index],
        "class_probabilities": dict(zip(classes, probabilities.tolist())),
        "lime_parameters": {
            "num_samples": args.num_samples,
            "random_state": args.random_state,
            "segmentation": "lime_default_quickshift" if args.legacy_segmentation else "quickshift",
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

    output = Path("results") / ("lime_legacy" if args.legacy_segmentation else "lime") / args.image.stem
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / f"{args.image.stem}_superpixels.npy", explanation.segments)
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
    plt.close(plot_signed_heatmap(explanation, class_index, class_name, output / "signed_heatmap.png"))
    plt.close(plot_class_comparison(
        explanation, (class_index, comparison_index), classes, probabilities,
        output / "class_comparison.png",
    ))
    plt.close(plot_cnn_vs_whitebox(
        explanation, class_index, class_name, probabilities[class_index],
        output / "cnn_vs_whitebox.png",
    ))
    plt.close(plot_fidelity_scatter(
        explanation, class_index, class_name, regressor, output / "fidelity_scatter.png",
    ))
    if args.stability:
        plt.close(plot_lime_stability(
            explanation, predict_fn, class_index, class_name, args.num_samples, output / "stability.png",
        ))
    if args.samples_vs_fidelity:
        plt.close(plot_samples_vs_fidelity(
            explanation, predict_fn, class_index, class_name, output / "samples_vs_fidelity.png",
            results_path=output / "fidelity_experiment.json",
        ))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Predicted class: {classes[predicted_index]} ({probabilities[predicted_index]:.3f})")
    print(f"Explained class: {class_name} ({probabilities[class_index]:.3f})")
    print(f"Local surrogate R²: {metrics['local_surrogate_r2']:.3f}")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
