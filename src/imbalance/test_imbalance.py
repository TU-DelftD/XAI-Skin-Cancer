import unittest

import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from .class_weights import calculate_class_weights
from .augmentation import strong_augmentation
from .downsampling import DownsamplingSampler
from ..evaluation.metrics import per_class_f1
from ..evaluation.evaluation import evaluate
from ..models.CNN import SkinCancerCNN
from ..train.train import train


class ImbalanceTests(unittest.TestCase):
    def test_weights_equalize_total_class_contribution(self):
        labels = torch.tensor([0, 0, 0, 1, 2, 2])
        weights = calculate_class_weights(labels, 3)
        self.assertTrue(torch.allclose(weights * torch.bincount(labels), torch.full((3,), 2.)))
        self.assertGreater(weights[1], weights[0])

    def test_sampler_balanced_unique_and_reproducible(self):
        labels = torch.tensor([0] * 20 + [1] * 4 + [2] * 8)
        sampler = DownsamplingSampler(labels, 3)
        indices = list(sampler)
        self.assertEqual(len(set(indices)), 12)
        self.assertEqual(torch.bincount(labels[indices]).tolist(), [4, 4, 4])
        self.assertEqual(indices, list(DownsamplingSampler(labels, 3)))
        self.assertNotEqual(indices, list(sampler))

    def test_missing_class_rejected(self):
        with self.assertRaises(ValueError):
            calculate_class_weights([0, 0], 2)
        with self.assertRaises(ValueError):
            DownsamplingSampler([0, 0], 2)

    def test_per_class_f1(self):
        scores = per_class_f1([0, 0, 1, 1], [0, 1, 1, 1], 3)
        self.assertAlmostEqual(scores[0], 2 / 3)
        self.assertAlmostEqual(scores[1], 4 / 5)
        self.assertEqual(scores[2], 0)

    def test_weighted_loss_matches_whole_split(self):
        model = torch.nn.Linear(2, 3)
        images = torch.randn(5, 2)
        labels = torch.tensor([0, 0, 0, 1, 2])
        criterion = torch.nn.CrossEntropyLoss(weight=calculate_class_weights(labels, 3))
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        metrics = evaluate(model, loader, criterion, 'cpu', 3)
        self.assertAlmostEqual(metrics['loss'], criterion(model(images), labels).item(), places=6)

    def test_one_epoch_with_weights_and_with_downsampling(self):
        torch.manual_seed(42)
        image = Image.new('RGB', (240, 240), color=(140, 100, 80))
        augmented = strong_augmentation()(image)
        self.assertEqual(augmented.shape, (3, 224, 224))
        images = torch.stack([augmented] * 9)
        # Small spatial size keeps the CNN smoke test quick on CPU.
        images = torch.nn.functional.interpolate(images, size=(32, 32))
        labels = torch.tensor([0, 0, 0, 1, 1, 2, 3, 4, 5])
        dataset = TensorDataset(images, labels)
        val_loader = DataLoader(dataset, batch_size=4)
        for method in ('weights', 'downsampling'):
            with self.subTest(method=method):
                model = SkinCancerCNN(num_classes=6)
                sampler = DownsamplingSampler(labels, 6) if method == 'downsampling' else None
                loader = DataLoader(dataset, batch_size=4, sampler=sampler)
                weights = calculate_class_weights(labels, 6) if method == 'weights' else None
                history = train(model, loader, val_loader,
                                torch.optim.Adam(model.parameters()), device='cpu',
                                num_classes=6, class_weights=weights)
                self.assertEqual(len(history[0]['val']['per_class_f1']), 6)
                self.assertTrue(torch.isfinite(torch.tensor(history[0]['train']['loss'])))


if __name__ == '__main__':
    unittest.main()
