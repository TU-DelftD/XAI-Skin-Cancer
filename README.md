# HAM10000 – ResNet-50 (Dataset B)

ResNet-50 trained on Dataset B, with 18 duplicate training records removed.

- 7,143 train / 1,433 validation / 1,421 test
- ImageNet pretrained, 224 × 224 RGB
- Class-weighted cross-entropy, AdamW, batch size 16
- 50 epochs, no extra augmentation; best checkpoint: epoch 34
- Validation accuracy: 83.6%; macro-F1: 73.5%; melanoma recall: 61.0%

## Files

- `model/best.pt` – trained weights
- `model/config.json` – original settings
- `dataset_B.csv` – original split
- `predict.py` – single-image or batch predictions
- `train_resnet50.py` – optional retraining

Dataset needed for retraining

## Install

Python 3.10+ is needed. Conda and a GPU are optional.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision pillow numpy pandas scikit-learn
```

## Predict (no training)

One image:

```bash
python predict.py --image /path/to/image.jpg
```

All images in a folder:

```bash
python predict.py --folder /path/to/images --batch-size 32 --output predictions.csv
```

To include subfolders, add `--recursive`. To specify weights, add `--weights /path/to/best.pt`. To run without a GPU, add `--device cpu`.

`predictions.csv` contains each image filename, predicted class, top score and scores for all seven classes.

## Retrain (optional)

Download the original HAM10000 images, then run:

```bash
python train_resnet50.py --split dataset_B.csv --data-root /path/to/HAM10000 --output results --device auto
```

This creates new weights at `results/best.pt`. It does not change the supplied model.

For your own split, create a CSV with `image_id`, `label` and `split` columns (`train`, `val`, `test`). Keep images of the same lesion together.

```bash
python train_resnet50_b.py --split my_splits.csv --allow-custom-split --data-root /path/to/HAM10000 --output my_results --device auto
```
