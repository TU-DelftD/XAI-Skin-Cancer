# Explainable AI for Skin Lesion Classification

**ENHANCE group project · Technische Universität Berlin (TU Berlin)**

We built this project as a team during an ENHANCE study visit to TU Berlin. We trained a **ResNet-50** to classify dermoscopic images into seven skin lesion categories, including melanoma. We then explored which image regions influenced individual predictions and how to test those explanations.

## Model and dataset

We fine-tuned an ImageNet-pretrained ResNet-50 on **HAM10000 (Dataset B)** using 224 × 224 RGB inputs, class-weighted cross-entropy, and AdamW. The split contains 7,143 training, 1,433 validation, and 1,421 test images after removing 18 duplicate training records. The best validation checkpoint was saved at epoch 34 of a 50-epoch run.

| Validation metric | Result |
| --- | ---: |
| Accuracy | 83.6% |
| Macro F1 | 73.5% |
| Melanoma recall | 61.0% |

These are results from the project’s validation split. The model was developed for research and education.

## How we explained predictions

| Method | Role in the project |
| --- | --- |
| **LIME** | Perturbs Quickshift superpixels and fits a local model to estimate which regions support or oppose the selected prediction. The runnable evaluation measures deletion and insertion AUC, stability under image perturbations, and overlap with lesion masks where available. |
| **SHAP** | Explored as a way to attribute the prediction to individual regions. The repository documents how external SHAP code can reuse the same superpixels and evaluation metrics. Running SHAP attribution requires an external implementation. |
| **Grad-CAM** | Uses gradients to highlight spatial regions associated with a class score. The saved experiment compares masking Grad-CAM regions, central regions, and random regions. |

![Grad-CAM occlusion experiment comparing model scores for Grad-CAM, center, and random masking](artifacts/resnet50/grad_cam.png)

*Grad-CAM faithfulness experiment on 257 HAM10000 images. The curves show how the mean score for the model’s original predicted class changes as more pixels are masked.*

## What we learned

- **Evaluate each class.** Overall accuracy can hide weaker performance on classes such as melanoma. Macro F1 and per-class recall gave us a clearer view of where the model struggled.
- **Check the split before training.** Duplicate images and multiple photos of the same lesion can leak information across splits. We learned to track those relationships when preparing the data.
- **Test explanations with controlled comparisons.** Masking highly ranked regions and comparing against baselines gave us a way to measure how much the selected regions affected the prediction.
- **Control the comparison between methods.** Segmentation, the masking baseline, and the target class all affect the result. Sharing these settings makes attribution methods easier to compare.

## Technology

| Area | Tools |
| --- | --- |
| Training and inference | Python, PyTorch, torchvision, ResNet-50 |
| Data and metrics | NumPy, pandas, SciPy, scikit-learn |
| Explanations and plots | LIME, scikit-image (Quickshift), Pillow, Matplotlib |
| Optional diagnostics | Captum, Quantus |

## Run the project

Run commands from the repository root with Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Prediction and explanation evaluation use local weights at `model/best.pt` by default. If you have the checkpoint elsewhere, use `--weights` for prediction or `--checkpoint` for evaluation. You can also train a new checkpoint using the command below.

**Predict one image or a folder**

```bash
python scripts/predict.py --image /path/to/image.jpg
python scripts/predict.py --folder /path/to/images --output predictions.csv
```

For folders, `--recursive` includes subdirectories. The CSV contains the predicted class and scores for all seven classes.

**Evaluate LIME on one image**

Put the HAM10000 images in `src/dataset/data/images/` and any available lesion masks in `src/dataset/data/masks/`. This command takes the first image ID from `data/evaluation/images.txt` and writes the outputs under `results/`.

```bash
python scripts/evaluate_explanations.py --experiment quickshift_k5_d20_r05 --limit 1 --num-samples 16
```

**Retrain ResNet-50**

```bash
python scripts/train_resnet50.py \
  --split data/splits/dataset_B.csv \
  --data-root /path/to/HAM10000 \
  --output results/resnet50 \
  --device auto
```

The run saves its best checkpoint to `results/resnet50/best.pt`. To train on a custom split, pass `--allow-custom-split` and supply a CSV with `image_id`, `label`, and `split` columns. Keep images of the same lesion in a single split.

## Repository map

| Path | Contents |
| --- | --- |
| [`data/`](data/) | Dataset B split and evaluation image IDs |
| [`model/`](model/) | Training configuration and location for local weights |
| [`scripts/`](scripts/) | Prediction, training, and explanation evaluation entry points |
| [`src/`](src/) | Dataset, training, model, and explanation code |
| [`artifacts/`](artifacts/) | Saved Grad-CAM plot, validation report, and LIME curves |
| `results/` | Locally generated experiment runs |
| [`docs/`](docs/) | [Evaluation guide](docs/EVALUATION.md) and [SHAP segmentation settings](docs/SHAP_SEGMENTATION.md) |
