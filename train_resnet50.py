from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

CLASSES = ('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc')


class Images(Dataset):
    def __init__(self, rows, paths):
        self.rows = rows.reset_index(drop=True)
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        with Image.open(self.paths[row.image_id]) as img:
            x = self.transform(img.convert('RGB'))
        return x, int(row.target)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, len(CLASSES))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for layer in self.modules():
            if isinstance(layer, nn.ReLU):
                layer.inplace = False

    def forward(self, images):
        return self.backbone((images - self.mean) / self.std)


def find_images(root):
    paths = {}
    for p in root.rglob('*'):
        if p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        if not p.stem.startswith('ISIC_'):
            continue
        if p.stem in paths:
            raise ValueError(f'Multiple images with the same ID: {p.stem}')
        paths[p.stem] = p
    return paths


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def evaluate(model, loader, device):
    model.eval()
    actual, predicted = [], []
    with torch.no_grad():
        for images, labels in loader:
            output = model(images.to(device))
            actual.extend(labels.numpy().tolist())
            predicted.extend(output.argmax(dim=1).cpu().tolist())
    return {
        'accuracy': accuracy_score(actual, predicted),
        'macro_f1': f1_score(actual, predicted, labels=range(7), average='macro', zero_division=0),
        'melanoma_recall': recall_score([y == 4 for y in actual], [y == 4 for y in predicted], zero_division=0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('resnet50_b_replication'))
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--allow-custom-split', action='store_true')
    args = p.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA was requested but is not available')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else
                          'cpu' if args.device == 'auto' else args.device)
    set_seed(args.seed)
    frame = pd.read_csv(args.split, keep_default_na=False)
    needed = {'image_id', 'label', 'split'}
    if not needed.issubset(frame.columns):
        p.error(f'Split needs columns {sorted(needed)}')
    if frame.image_id.duplicated().any():
        p.error('Duplicate image IDs in the split')
    if 'group_id' in frame and frame.groupby('group_id').split.nunique().max() > 1:
        p.error('A known group crosses partitions')
    frame['target'] = frame.label.map({c: i for i, c in enumerate(CLASSES)})
    if frame.target.isna().any():
        p.error('Unknown class label')
    frame['target'] = frame.target.astype(int)
    train = frame.loc[frame.split.eq('train')].reset_index(drop=True)
    valid = frame.loc[frame.split.eq('val')].reset_index(drop=True)
    if not args.allow_custom_split and (len(train) != 7143 or len(valid) != 1433 or len(frame.loc[frame.split.eq('test')]) != 1421):
        p.error('Not the expected Dataset B split; use --allow-custom-split to train on another split')
    if not len(train) or not len(valid) or set(frame.split) - {'train', 'val', 'test'}:
        p.error('Split must have training and validation images, with valid split names')
    if set(train.target) != set(range(7)):
        p.error('All seven classes must appear in the training split')
    paths = find_images(args.data_root)
    missing = sorted(set(frame.image_id) - set(paths))
    if missing:
        p.error(f'Missing {len(missing)} images, e.g. {missing[:5]}')

    model = Model().to(device)
    counts = np.bincount(train.target.to_numpy(), minlength=7)
    weights = 1 / np.sqrt(counts.astype(np.float64))
    weights /= weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    train_data = Images(train, paths)
    valid_data = Images(valid, paths)
    train_loader = DataLoader(train_data, batch_size=args.batch_size,
                              sampler=RandomSampler(train_data, generator=torch.Generator().manual_seed(args.seed + 100)),
                              num_workers=args.workers, worker_init_fn=seed_worker,
                              generator=torch.Generator().manual_seed(args.seed + 200),
                              pin_memory=device.type == 'cuda')
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers)
    head = list(model.backbone.fc.parameters())
    head_ids = {id(x) for x in head}
    body = [x for x in model.parameters() if id(x) not in head_ids]
    opt = torch.optim.AdamW([{'params': body, 'lr': 1e-4},
                              {'params': head, 'lr': 1e-3}], weight_decay=1e-4)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    args.output.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    print('Class counts:', dict(zip(CLASSES, counts.tolist())))
    print('Class weights:', dict(zip(CLASSES, weights.round(5).tolist())))
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, num = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=amp):
                loss = loss_fn(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(labels)
            num += len(labels)
        val = evaluate(model, valid_loader, device)
        history.append({'epoch': epoch, 'train_loss': total / num, **val})
        pd.DataFrame(history).to_csv(args.output / 'history.csv', index=False)
        print(f"Epoch {epoch:02d}: accuracy={val['accuracy']:.4f} macro-F1={val['macro_f1']:.4f} melanoma recall={val['melanoma_recall']:.4f}", flush=True)
        if val['macro_f1'] > best:
            best = val['macro_f1']
            torch.save({'architecture': 'resnet50', 'model': model.state_dict(),
                        'classes': list(CLASSES), 'image_size': 224, 'epoch': epoch,
                        'val_macro_f1': best}, args.output / 'best.pt')
    (args.output / 'settings.json').write_text(json.dumps({
        'split': str(args.split), 'data_root': str(args.data_root),
        'class_order': CLASSES, 'class_counts': counts.tolist(),
        'class_weights': weights.tolist(), 'batch_size': args.batch_size,
        'epochs': args.epochs, 'seed': args.seed, 'amp': amp,
        'optimizer': 'AdamW', 'learning_rates': [1e-4, 1e-3],
        'weight_decay': 1e-4, 'loss': 'inverse_sqrt_weighted_cross_entropy',
        'checkpoint_rule': 'highest_validation_macro_f1',
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
