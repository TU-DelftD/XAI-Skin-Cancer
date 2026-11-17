import torch
from torch.utils.data import Sampler


class DownsamplingSampler(Sampler):
    """Draw equally many unique samples per class, resampling each epoch."""

    def __init__(self, labels, num_classes=7, seed=42):
        labels = torch.as_tensor(labels, dtype=torch.long)
        self.class_indices = [torch.where(labels == i)[0] for i in range(num_classes)]
        self.samples_per_class = min(len(indices) for indices in self.class_indices)
        if self.samples_per_class == 0:
            raise ValueError("Each class must have at least one training sample")
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        selected = torch.cat([
            indices[torch.randperm(len(indices), generator=self.generator)[:self.samples_per_class]]
            for indices in self.class_indices
        ])
        order = torch.randperm(len(selected), generator=self.generator)
        return iter(selected[order].tolist())

    def __len__(self):
        return self.samples_per_class * len(self.class_indices)
