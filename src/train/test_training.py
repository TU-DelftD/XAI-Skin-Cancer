import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from ..evaluation.evaluation import evaluate
from ..evaluation.metrics import accuracy, macro_f1
from ..models.CNN import SkinCancerCNN
from .train import train


class TrainingTests(unittest.TestCase):
    def test_known_metrics_include_missing_classes(self):
        # F1 for classes 0, 1, 2: 2/3, 4/5, 0.
        self.assertAlmostEqual(macro_f1([0, 0, 1, 1], [0, 1, 1, 1], 3), 22 / 45)
        self.assertEqual(accuracy([0, 0, 1, 1], [0, 1, 1, 1]), 0.75)

    def test_evaluation_uses_all_samples_and_preserves_parameters(self):
        model = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))
        images = torch.tensor([[4., 0.], [0., 4.], [0., 4.]])
        labels = torch.tensor([0, 0, 1])
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        before = model.weight.detach().clone()
        criterion = torch.nn.CrossEntropyLoss()
        metrics = evaluate(model, loader, criterion, "cpu", num_classes=2)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)
        self.assertAlmostEqual(metrics["loss"], criterion(model(images), labels).item(), places=6)
        self.assertTrue(torch.equal(before, model.weight))
        self.assertIsNone(model.weight.grad)

    def test_one_epoch_updates_cnn_and_returns_statistics(self):
        torch.manual_seed(42)
        model = SkinCancerCNN(num_classes=7)
        loader = DataLoader(TensorDataset(
            torch.randn(3, 3, 32, 32), torch.tensor([0, 1, 2]),
        ), batch_size=2)
        before = model.features[0][0].weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        history = train(model, loader, loader, optimizer, device="cpu")
        self.assertFalse(torch.equal(before, model.features[0][0].weight))
        self.assertEqual(len(history), 1)
        for metrics in history[0].values():
            self.assertGreater(metrics["loss"], 0)
            for name in ("macro_f1", "accuracy"):
                self.assertTrue(0 <= metrics[name] <= 1)


if __name__ == "__main__":
    unittest.main()
