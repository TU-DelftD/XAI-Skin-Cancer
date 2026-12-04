# HAM10000 – ResNet-50 (Dataset B)

ResNet-50 trained on Dataset B, with 18 duplicate training records removed.

- 7,143 train / 1,433 validation / 1,421 test
- ImageNet pretrained, 224 × 224 RGB
- Class-weighted cross-entropy, AdamW, batch size 16
- 50 epochs, no extra augmentation; best checkpoint: epoch 34
- Validation accuracy: 83.6%; macro-F1: 73.5%; melanoma recall: 61.0%

## Repository layout

- `data/splits/dataset_B.csv` contains the original split. `data/evaluation/images.txt` lists the images for explanation evaluation.
- `src/dataset/data/` holds local HAM10000 images, masks, and metadata.
- `model/` holds the local ResNet-50 checkpoint (`best.pt`) and its training settings (`config.json`).
- `scripts/` contains the entry points for prediction, retraining, and explanation evaluation. `src/` contains the reusable code.
- `artifacts/resnet50/` contains the saved validation report, misclassification list, and Grad-CAM image. `artifacts/lime/ISIC_0029830/` contains the saved deletion and insertion curves.
- `results/` holds generated experiment runs. See the [evaluation guide](docs/EVALUATION.md) and [SHAP segmentation settings](docs/SHAP_SEGMENTATION.md).

Run the commands below from the repository root. Prediction and explanation evaluation use the local checkpoint at `model/best.pt` by default.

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
python scripts/predict.py --image /path/to/image.jpg
```

All images in a folder:

```bash
python scripts/predict.py --folder /path/to/images --batch-size 32 --output predictions.csv
```

To include subfolders, add `--recursive`. To specify weights, add `--weights /path/to/best.pt`. To run without a GPU, add `--device cpu`.

`predictions.csv` contains each image filename, predicted class, top score and scores for all seven classes.

## Retrain (optional)

Download the original HAM10000 images, then run:

```bash
python scripts/train_resnet50.py --split data/splits/dataset_B.csv --data-root /path/to/HAM10000 --output results --device auto
```

This creates new weights at `results/best.pt`. It does not change the supplied model.

For your own split, create a CSV with `image_id`, `label` and `split` columns (`train`, `val`, `test`). Keep images of the same lesion together.

```bash
python scripts/train_resnet50.py --split my_splits.csv --allow-custom-split --data-root /path/to/HAM10000 --output my_results --device auto
```
