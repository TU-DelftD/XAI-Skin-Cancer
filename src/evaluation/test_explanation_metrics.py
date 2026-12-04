"""Verify metric calculations and RGB masking on small synthetic inputs."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.evaluate_explanations import evaluate_method, read_image_ids, write_csv
from src.evaluation.explanation_metrics import (
    attribution_mass_inside_lesion,
    attribution_similarity,
    curve_auc,
    faithfulness_curves,
    load_lesion_mask,
    mask_superpixels,
    perturb_images,
)

from src.lime.evaluation import superpixel_attributions


class ExplanationMetricTests(unittest.TestCase):
    def test_curves_use_signed_ranking_pixel_area_and_correct_endpoints(self):
        image = np.array([[[100] * 3, [50] * 3, [50] * 3]], dtype=np.uint8)
        labels = np.array([[0, 1, 1]])

        def predict(images):
            return images.mean(axis=(1, 2, 3))[:, None] / 100

        original = predict(image[None])[0, 0]
        fraction, deletion, insertion = faithfulness_curves(
            image, labels, np.array([1.0, -10.0]), predict, 0, original, 0.0, 2,
        )
        np.testing.assert_allclose(fraction, [0, 1 / 3, 1])
        np.testing.assert_allclose(deletion, [2 / 3, 1 / 3, 0])
        np.testing.assert_allclose(insertion, [0, 1 / 3, 2 / 3])
        self.assertAlmostEqual(curve_auc(fraction, deletion), 5 / 18)
        self.assertAlmostEqual(curve_auc(fraction, insertion), 7 / 18)

    def test_similarity_and_undefined_vectors(self):
        weights = np.array([1.0, -3.0, 2.0])
        cosine, spearman = attribution_similarity(weights, weights)
        self.assertAlmostEqual(cosine, 1.0)
        self.assertAlmostEqual(spearman, 1.0)
        self.assertEqual(attribution_similarity(weights, np.zeros(3)), (None, None))
        self.assertIsNone(attribution_similarity(weights, np.ones(3))[1])

    def test_attribution_mass_conserves_superpixel_weights(self):
        labels = np.array([[0, 0, 1], [0, 0, 2]])
        lesion = np.array([[True, False, True], [False, False, True]])
        self.assertAlmostEqual(
            attribution_mass_inside_lesion(np.array([4, 1, -10]), labels, lesion), 2 / 5,
        )
        self.assertIsNone(attribution_mass_inside_lesion(np.zeros(3), labels, lesion))

    def test_missing_and_resized_lesion_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lesion.png"
            mask = load_lesion_mask(path, (2, 4))
            self.assertIsNone(mask)
            self.assertIsNone(attribution_mass_inside_lesion(np.ones(1), np.zeros((2, 4)), mask))
            Image.fromarray(np.array([[255, 0]], dtype=np.uint8)).save(path)
            np.testing.assert_array_equal(
                load_lesion_mask(path, (2, 4)), [[True, True, False, False]] * 2,
            )

    def test_rgb_black_mask_and_deterministic_perturbations(self):
        image = np.full((2, 2, 3), [240, 128, 32], dtype=np.uint8)
        labels = np.array([[0, 1], [0, 1]])
        masked = mask_superpixels(image, labels, np.array([False, True]))
        self.assertEqual(masked.dtype, image.dtype)
        np.testing.assert_array_equal(masked[:, 0], np.zeros((2, 3)))
        np.testing.assert_array_equal(masked[:, 1], image[:, 1])
        first, second = list(perturb_images(image, 42)), list(perturb_images(image, 42))
        for (name, a), (_, b) in zip(first, second):
            self.assertIn(name, ("brightness", "contrast", "gaussian_noise"))
            self.assertEqual(a.dtype, np.uint8)
            np.testing.assert_array_equal(a, b)

    def test_lime_extracts_all_signed_superpixel_weights(self):
        image = np.full((2, 6, 3), 128, dtype=np.uint8)
        labels = np.tile(np.repeat(np.arange(3), 2), (2, 1))
        effects = np.array([0.1, -0.2, 0.3])

        def predict(images):
            visible = images[:, 0, ::2, 0] != 0
            target = 0.4 + visible @ effects
            return np.column_stack((target, 1 - target))

        weights = superpixel_attributions(image, labels, predict, 0, num_samples=100, seed=42)
        self.assertEqual(weights.shape, effects.shape)
        np.testing.assert_array_equal(np.sign(weights), np.sign(effects))

    def test_robustness_refits_each_rgb_and_saves_matching_artifacts(self):
        image = np.full((4, 6, 3), 100, dtype=np.uint8)
        image[:, 3:] = 180
        labels = np.tile(np.repeat(np.arange(3), 2), (4, 1))
        explained = []

        def explain(rgb):
            explained.append(rgb.copy())
            return np.array([1.0, -2.0, len(explained)]), 0.5

        def predict(images):
            return np.tile([0.7, 0.3], (len(images), 1))

        args = SimpleNamespace(batch_size=2, seed=42, probability_threshold=0.05)
        original, black = predict([image, np.zeros_like(image)])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            _, details, _ = evaluate_method(
                "sample", "LIME", explain, image, labels, None, predict, 0,
                ["nv", "mel"], original, black, args, folder,
            )
            self.assertEqual(len(explained), 4)
            np.testing.assert_array_equal(explained[0], image)
            for index, (name, perturbed) in enumerate(perturb_images(image, 42), 1):
                with Image.open(folder / "perturbations" / name / "image.png") as saved:
                    np.testing.assert_array_equal(saved, perturbed)
                np.testing.assert_array_equal(explained[index], perturbed)
                vector = np.load(folder / "perturbations" / name / "attributions.npy")
                np.testing.assert_array_equal(vector, [1.0, -2.0, index + 1])
                self.assertFalse(details[index - 1]["attributions_identical"])

    def test_table_order_and_missing_csv_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "images.txt"
            path.write_text("#\tNV\tMEL\n1\tISIC_2\tISIC_3\n2\tISIC_1\n", encoding="utf-8")
            self.assertEqual(read_image_ids(path), ["ISIC_2", "ISIC_3", "ISIC_1"])
            csv_path = path.with_suffix(".csv")
            write_csv(csv_path, ("method", "value"), [{"method": "SHAP", "value": None}])
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "method,value\nSHAP,\n")


if __name__ == "__main__":
    unittest.main()
