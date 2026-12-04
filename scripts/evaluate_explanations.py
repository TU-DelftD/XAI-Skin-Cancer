#!/usr/bin/env python3
"""Evaluate signed superpixel explanations on the repository image list."""

import argparse
import csv
import json
import sys
import tempfile
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.dataset.dataloader import DATA_DIR
from src.evaluation.artifacts import save_attributions, save_image_context
from src.evaluation.library_metrics import coalition_infidelity, localisation_diagnostics
from src.evaluation.explanation_metrics import (
    PERTURBATION_SETTINGS,
    attribution_mass_inside_lesion,
    attribution_similarity,
    curve_auc,
    faithfulness_curves,
    load_lesion_mask,
    perturb_images,
)
from src.lime.evaluation import superpixel_attributions
from src.lime.predictor import load_model, make_predict_fn
from src.segmentation import BLACK_MASK_VALUE, QUICKSHIFT_PARAMETERS, generate_superpixels

QUICKSHIFT_EXPERIMENTS = {
    "quickshift_k5_d20_r05": {**QUICKSHIFT_PARAMETERS, "kernel_size": 5, "max_dist": 20},
}

METRICS = {
    "deletion_auc": "Deletion AUC (lower)",
    "insertion_auc": "Insertion AUC (higher)",
    "mean_cosine_similarity": "Cosine similarity (higher)",
    "mean_spearman_correlation": "Spearman correlation (higher)",
    "attribution_mass_inside_lesion": "Lesion attribution mass (%)",
}
METHODS = ("LIME", "SHAP")
DIAGNOSTICS = ("original_predicted_class", "original_confidence", "original_target_probability",
               "black_predicted_class", "black_confidence", "black_target_probability",
               "lime_local_r2", "pointing_game", "captum_infidelity", "lesion_area_percent")
PERTURBATION_FIELDS = (
    "image_id", "method", "perturbation", "target_class", "original_probability",
    "perturbed_probability", "cosine_similarity", "spearman_correlation",
    "predicted_class_changed", "target_probability_change", "substantial_probability_change",
    "perturbed_predicted_class", "lime_local_r2", "changed_pixels_percent",
    "attribution_l2_change", "relative_attribution_l2_change",
    "attributions_identical",
)


def optional_module(name):
    try:
        return import_module(name)
    except ImportError as error:
        print(f"Optional evaluation library {name} unavailable: {error}", flush=True)
        return None


def read_image_ids(path):
    """Read the numbered ISIC table in row order, left to right."""
    image_ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and not fields[0].startswith("#"):
            image_ids.extend(fields[1:] if fields[0].isdigit() else fields)
    return image_ids


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_available(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def evaluate_method(image_id, method, explain, image, segments, lesion, predict, target,
                    classes, original, black, args, folder, quantus=None, infidelity=None):
    """Reuse one original attribution vector for all five metrics."""
    weights, local_r2 = explain(image)
    fits = [(folder, image, weights)]
    print(f"  {method}: evaluating curves for {len(weights)} superpixels", flush=True)
    fractions, deletion, insertion = faithfulness_curves(
        image, segments, weights, predict, target, original[target], black[target], args.batch_size,
    )
    perturbations = []
    norm = np.linalg.norm(weights)
    for name, perturbed in perturb_images(image, args.seed):
        probabilities = predict(perturbed[None])[0]
        perturbed_weights, perturbed_r2 = explain(perturbed)
        perturbation_folder = folder / "perturbations" / name
        fits.append((perturbation_folder, perturbed, perturbed_weights))
        cosine, spearman = attribution_similarity(weights, perturbed_weights)
        change = float(np.linalg.norm(weights - perturbed_weights))
        changed_class = probabilities.argmax() != original.argmax()
        delta = abs(float(probabilities[target]) - float(original[target]))
        perturbations.append({
            "image_id": image_id, "method": method, "perturbation": name,
            "target_class": classes[target], "original_probability": float(original[target]),
            "perturbed_probability": float(probabilities[target]),
            "cosine_similarity": cosine, "spearman_correlation": spearman,
            "predicted_class_changed": bool(changed_class),
            "target_probability_change": delta,
            "substantial_probability_change": delta >= args.probability_threshold,
            "perturbed_predicted_class": classes[probabilities.argmax()],
            "lime_local_r2": perturbed_r2,
            "changed_pixels_percent": float(np.any(perturbed != image, axis=-1).mean() * 100),
            "attribution_l2_change": change,
            "relative_attribution_l2_change": float(change / norm) if norm else None,
            "attributions_identical": bool(np.array_equal(weights, perturbed_weights)),
        })
    limit = max(float(np.max(np.abs(values))) for _, _, values in fits) or 1.0
    for destination, rgb, values in fits:
        save_attributions(destination, rgb, segments, values, limit)
        if destination != folder:
            Image.fromarray(rgb).save(destination / "image.png")

    localisation = localisation_diagnostics(quantus, segments, weights, lesion)
    mass = localisation.get("attribution_mass_inside_lesion")
    if mass is None:
        mass = attribution_mass_inside_lesion(weights, segments, lesion)
    original_class = int(original.argmax())
    black_class = int(black.argmax())
    metrics = {
        "image_id": image_id, "method": method, "target_class": classes[target],
        "num_superpixels": len(weights), "deletion_auc": curve_auc(fractions, deletion),
        "insertion_auc": curve_auc(fractions, insertion),
        "mean_cosine_similarity": mean_available([row["cosine_similarity"] for row in perturbations]),
        "mean_spearman_correlation": mean_available([row["spearman_correlation"] for row in perturbations]),
        "attribution_mass_inside_lesion": mass,
        "lesion_area_percent": float(lesion.mean() * 100) if lesion is not None else None,
        "alignment_status": "missing_mask" if lesion is None else ("no_positive_mass" if mass is None else "ok"),
        "original_predicted_class": classes[original_class],
        "original_confidence": float(original[original_class]),
        "original_target_probability": float(original[target]),
        "black_predicted_class": classes[black_class],
        "black_confidence": float(black[black_class]),
        "black_target_probability": float(black[target]),
        "lime_local_r2": local_r2,
        "pointing_game": localisation.get("pointing_game"),
        "captum_infidelity": coalition_infidelity(
            infidelity, image, segments, weights, predict, target, original[target], args.seed,
        ),
        "status": "ok",
    }
    (folder / "explanation.json").write_text(json.dumps({
        **metrics,
        "heatmap_limit": limit,
        "fits": len(fits),
        "class_probabilities": dict(zip(classes, original.tolist())),
        "black_class_probabilities": dict(zip(classes, black.tolist())),
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(folder / "robustness.csv", PERTURBATION_FIELDS, perturbations)
    return metrics, perturbations, (fractions, deletion, insertion)


def save_curves(output, image_id, target_class, curves):
    for column, name, action in ((1, "deletion", "removed"), (2, "insertion", "restored")):
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        rows = []
        for method, values in curves.items():
            percent = values[0] * 100
            probabilities = values[column]
            ax.plot(percent, probabilities, label=method)
            rows.extend(dict(method=method, changed_pixels_percent=x, target_probability=y)
                        for x, y in zip(percent, probabilities))
        ax.set(xlabel=f"Image pixels {action} (%)", ylabel=f"CNN probability ({target_class})",
               title=f"{image_id} · {name.title()}", xlim=(0, 100), ylim=(0, 1.02))
        ax.legend()
        fig.savefig(output / f"{name}.png", dpi=180)
        plt.close(fig)
        write_csv(output / f"{name}.csv",
                  ("method", "changed_pixels_percent", "target_probability"), rows)


def summarize(output, rows):
    summary = []
    paired = []
    for metric in (*METRICS, "pointing_game", "captum_infidelity", "lime_local_r2"):
        values = {
            method: {row["image_id"]: row[metric] for row in rows
                     if row["method"] == method and row.get(metric) is not None}
            for method in METHODS
        }
        common = values["LIME"].keys() & values["SHAP"].keys()
        for method in METHODS:
            for scope, data in (
                ("all_valid", list(values[method].values())),
                ("paired", [value for key, value in values[method].items() if key in common]),
            ):
                stats = {"method": method, "metric": metric, "scope": scope, "n": len(data),
                         "mean": mean_available(data), "std": float(np.std(data)) if data else None}
                summary.append(stats)
                if scope == "paired":
                    paired.append(stats)
    write_csv(output / "summary.csv", ("method", "metric", "scope", "n", "mean", "std"), summary)
    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 3.6), layout="constrained")
    for ax, (metric, label) in zip(axes, METRICS.items()):
        stats = [row for row in paired if row["metric"] == metric and row["n"]]
        if not stats:
            stats = [row for row in summary if row["metric"] == metric and row["scope"] == "all_valid"]
            if all(row["n"] for row in stats):
                stats = []
        stats_by_method = {row["method"]: row for row in stats if row["n"]}
        factor = 100 if metric == "attribution_mass_inside_lesion" else 1
        for index, method in enumerate(METHODS):
            row = stats_by_method.get(method)
            if row:
                ax.bar(index, row["mean"] * factor, color="tab:blue" if index == 0 else "tab:orange")
                ax.text(index, 0.04, f"n={row['n']}", transform=ax.get_xaxis_transform(),
                        ha="center", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
            else:
                ax.text(index, 0.50, "Unavailable", transform=ax.get_xaxis_transform(), ha="center")
        ax.set_xticks(range(len(METHODS)), METHODS)
        ax.set(title=label, xlim=(-0.55, 1.55),
               ylim=(-1, 1) if "similarity" in metric or "correlation" in metric else (0, factor))
    fig.savefig(output / "plots" / "metric_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "model" / "best.pt")
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "evaluation" / "images.txt")
    parser.add_argument("--experiment", choices=QUICKSHIFT_EXPERIMENTS,
                        help="Use a named Quickshift preset and its results directory")
    parser.add_argument("--output", type=Path,
                        help="Override the parent directory for the new run")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N entries")
    parser.add_argument("--target-class", help="Class code (default: CNN's top class per image)")
    parser.add_argument("--probability-threshold", type=float, default=0.05)
    args = parser.parse_args()
    quickshift_parameters = QUICKSHIFT_EXPERIMENTS.get(args.experiment, QUICKSHIFT_PARAMETERS)
    if args.output is None:
        args.output = ROOT / "results" / (args.experiment or "evaluation")
    if (args.num_samples < 2 or args.batch_size < 1 or (args.limit is not None and args.limit < 1)
            or not 0 <= args.seed < 2**32 or not 0 < args.probability_threshold <= 1):
        parser.error("Invalid sample count, batch size, limit, seed or probability threshold")
    image_ids = read_image_ids(args.images)[:args.limit]
    if not image_ids:
        parser.error("No images listed")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform, classes = load_model(args.checkpoint, device)
    if args.target_class is not None and args.target_class not in classes:
        parser.error(f"Unknown target class. Available classes: {', '.join(classes)}")
    predict_batch = make_predict_fn(model, device, transform)

    def predict(images):
        probabilities = predict_batch(images)
        if not np.isfinite(probabilities).all():
            raise ValueError("CNN returned non-finite probabilities")
        return probabilities

    quantus = optional_module("quantus")
    captum = optional_module("captum.metrics")
    infidelity = captum.infidelity if captum is not None else None
    args.output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(tempfile.mkdtemp(prefix=f"run_{timestamp}_", dir=args.output))
    (output / "plots").mkdir()
    print(f"Writing results to {output}", flush=True)
    config = {
        **{key: str(value.resolve()) if isinstance(value, Path) else value
           for key, value in vars(args).items()},
        "image_ids": image_ids, "device": str(device), "cnn_transform": repr(transform),
        "quickshift": quickshift_parameters, "black_rgb": [BLACK_MASK_VALUE] * 3,
        "perturbations": PERTURBATION_SETTINGS,
        "metric_backends": {
            "faithfulness": "signed superpixel flipping with NumPy trapezoidal AUC",
            "robustness": "NumPy cosine and SciPy Spearman on refitted explanations",
            "localisation": "Quantus RelevanceMassAccuracy and PointingGame" if quantus else "NumPy",
            "infidelity": "Captum binary coalitions (10 samples)" if infidelity else None,
        },
        "optional_versions": {"quantus": version("quantus") if quantus else None,
                              "captum": version("captum") if captum else None},
        "versions": {name: version(name) for name in
                     ("numpy", "scipy", "scikit-image", "scikit-learn", "lime", "torch",
                      "torchvision", "Pillow", "matplotlib")},
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    print(f"Using {device}. SHAP unavailable: no implementation in the repository.", flush=True)
    metrics, perturbations = [], []
    for index, image_id in enumerate(image_ids, 1):
        print(f"Evaluating {index}/{len(image_ids)}: {image_id}", flush=True)
        row = {"image_id": image_id, "method": "LIME"}
        shap_row = {"image_id": image_id, "method": "SHAP", "status": "shap_unavailable"}
        path = DATA_DIR / "images" / f"{image_id}.jpg"
        try:
            with Image.open(path) as source:
                image = np.asarray(source.convert("RGB"))
            segments = generate_superpixels(image, parameters=quickshift_parameters)
            original, black = predict(np.stack((image, np.full_like(image, BLACK_MASK_VALUE))))
            target = int(original.argmax()) if args.target_class is None else classes.index(args.target_class)
            row["target_class"] = shap_row["target_class"] = classes[target]
            row["num_superpixels"] = shap_row["num_superpixels"] = int(segments.max()) + 1
            lesion = load_lesion_mask(DATA_DIR / "masks" / f"{image_id}_segmentation.png", segments.shape)

            image_folder = output / "images" / image_id
            save_image_context(image_folder, image, segments, lesion)
            method_folder = image_folder / "LIME"

            def explain(rgb):
                return superpixel_attributions(
                    rgb, segments, predict, target, args.num_samples, args.seed, with_fidelity=True,
                )

            row, details, curves = evaluate_method(
                image_id, "LIME", explain, image, segments, lesion, predict, target,
                classes, original, black, args, method_folder, quantus, infidelity,
            )
            save_curves(method_folder, image_id, classes[target], {"LIME": curves})
            perturbations.extend(details)
            print("  " + " | ".join(
                f"{name}={row[key]:.3f}" if row[key] is not None else f"{name}=unavailable"
                for key, name in METRICS.items() if key != "attribution_mass_inside_lesion"
            ), flush=True)
            mass = row["attribution_mass_inside_lesion"]
            print(f"  Positive attribution inside lesion: {mass:.1%}" if mass is not None
                  else f"  Lesion alignment unavailable ({row['alignment_status']})", flush=True)
        except (OSError, ValueError, RuntimeError) as error:
            row["status"] = "missing_image" if not path.is_file() else "failed"
            row["error"] = str(error)
            print(f"  {row['status']}: {error}", flush=True)
        metrics.extend((row, shap_row))
    write_csv(output / "metrics.csv",
              ("image_id", "method", "target_class", "num_superpixels", *METRICS,
               *DIAGNOSTICS, "alignment_status", "status", "error"), metrics)
    write_csv(output / "perturbations.csv", PERTURBATION_FIELDS, perturbations)
    summarize(output, metrics)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
