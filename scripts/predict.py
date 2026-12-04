import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet50
from torchvision.transforms import functional as TF


CLASSES = ('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


class LesionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, len(CLASSES))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        return self.backbone((images - self.mean) / self.std)


def read_image(path):
    with Image.open(path) as opened:
        image = opened.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
    return TF.to_tensor(image)


def main():
    parser = argparse.ArgumentParser(description='Predict one or more images with the trained HAM10000 ResNet-50')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--folder', type=Path)
    parser.add_argument('--weights', type=Path, default=Path(__file__).resolve().parents[1] / 'model' / 'best.pt')
    parser.add_argument('--output', type=Path, help='CSV output (default: predictions.csv for a folder)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--recursive', action='store_true', help='Include images in subfolders')
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error('--batch-size must be at least 1')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Try --device cpu')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)

    if args.image:
        paths = [args.image]
    else:
        if not args.folder.is_dir():
            parser.error(f'Folder not found: {args.folder}')
        finder = args.folder.rglob if args.recursive else args.folder.glob
        paths = sorted(p for p in finder('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        parser.error('No images found')
    for path in paths:
        if not path.is_file():
            parser.error(f'Image not found: {path}')
    if not args.weights.is_file():
        parser.error(f'Weights not found: {args.weights}')

    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True)
    if tuple(checkpoint.get('classes', [])) != CLASSES:
        raise ValueError('Checkpoint class order does not match this script')
    if int(checkpoint.get('image_size', 224)) != 224:
        raise ValueError('Checkpoint requires a different image size')
    model = LesionModel()
    model.load_state_dict(checkpoint['model'], strict=True)
    model = model.to(device).eval()

    rows = []
    for start in range(0, len(paths), args.batch_size):
        batch_paths = paths[start:start + args.batch_size]
        images, valid_paths = [], []
        for path in batch_paths:
            try:
                images.append(read_image(path))
                valid_paths.append(path)
            except (OSError, ValueError) as exc:
                print(f'Skipping {path}: {exc}')
        if not images:
            continue
        batch = torch.stack(images).to(device)
        with torch.inference_mode():
            scores = model(batch).softmax(dim=1).cpu().tolist()
        for path, values in zip(valid_paths, scores):
            winner = max(range(len(CLASSES)), key=lambda i: values[i])
            row = {'image': str(path), 'prediction': CLASSES[winner], 'score': values[winner]}
            row.update({f'p_{name}': score for name, score in zip(CLASSES, values)})
            rows.append(row)
            print(f'{path.name}: {CLASSES[winner]} ({values[winner]:.1%})')
        print(f'Processed {min(start + args.batch_size, len(paths))}/{len(paths)}')

    if not rows:
        raise SystemExit('No readable images were processed')
    output = args.output or (Path('predictions.csv') if args.folder else None)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['image', 'prediction', 'score'] + [f'p_{name}' for name in CLASSES])
            writer.writeheader()
            writer.writerows(rows)
        print(f'Saved {len(rows)} predictions to {output}')
    print('Scores are uncalibrated model outputs, not medical probabilities.')


if __name__ == '__main__':
    main()
