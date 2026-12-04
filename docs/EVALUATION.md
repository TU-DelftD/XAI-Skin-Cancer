# Evaluating LIME and SHAP explanations

Run from the repository root with the project's Python environment:

```bash
venv/bin/python scripts/evaluate_explanations.py --checkpoint model/best.pt
```

The script reads the numbered `data/evaluation/images.txt` table row by row, left to right.
It resolves identifiers to `src/dataset/data/images/<id>.jpg` and reports missing
or failed images. For a quick check, add `--limit 1 --num-samples 16 --output
results/evaluation_smoke`. The default uses all listed images and 1000 samples for
each LIME fit. CUDA is used when available. The seed defaults to 42 and can be
changed with `--seed` without changing the shared Quickshift seed.

Use the following command to select kernel size 5, maximum distance 20,
and ratio 0.5.

```bash
venv/bin/python scripts/evaluate_explanations.py --experiment quickshift_k5_d20_r05
```

Each invocation creates a fresh run under `results/quickshift_k5_d20_r05/`.
The run's `config.json` records the effective Quickshift settings and black
mask value. External SHAP code can load `images/<id>/segments.npy` from that
run to use the exact label map used by LIME.

The target defaults to the CNN's top class on the original image. Use
`--target-class` to select another class from the checkpoint. The target stays
fixed across all perturbations and metrics. Quickshift runs once on the original
RGB image. Both perturbation experiments keep that map fixed and black masking
happens before the existing CNN transform resizes and normalizes the RGB image.
LIME supplies a signed coefficient for every superpixel. The common functions
in `src/evaluation/explanation_metrics.py` can also evaluate SHAP values aligned to the same
superpixel IDs and target. SHAP is currently unavailable in this repository.

| Metric | Calculation | Typical preference |
|---|---|---|
| Deletion AUC | Black out regions in descending signed attribution order and integrate the fixed target probability over the fraction of original pixels removed. | Lower |
| Insertion AUC | Restore regions from a black image in the same order and integrate the fixed target probability over the fraction of original pixels restored. | Higher |
| Cosine similarity | Compare the direction of the original and perturbed signed attribution vectors. | Higher |
| Spearman correlation | Compare the rankings of signed attributions for matching superpixel IDs. | Higher |
| Attribution mass inside lesion | Divide the positive mass in the mask by all positive mass, distributing each superpixel's mass uniformly over its pixels. | Higher spatial alignment |

For robustness, brightness and contrast increase by 2% and Gaussian noise has
standard deviation 0.01 in RGB space scaled to [0, 1]. Each perturbation gets one
explanation and both similarities use it. The report flags prediction class
changes and absolute target probability changes of at least 0.05 by default
(`--probability-threshold`). Per-image means include all defined perturbations,
including flagged cases. Zero vectors, constant rankings, missing masks and zero
positive mass can make metrics undefined. Those values are blank in the CSV.

Lesion masks come from `src/dataset/data/masks/<id>_segmentation.png` and are
resized with nearest-neighbor interpolation when needed.

## Notebook methods

The TU Delft notebook `AP3_XAIEval.ipynb` uses Quantus PixelFlipping and
PointingGame, and demonstrates Captum Infidelity and Sensitivity. To enable
the optional library diagnostics in this project, install the verified versions:

```bash
venv/bin/python -m pip install quantus==0.6.0 captum==0.9.0
```

- Faithfulness follows PixelFlipping's black baseline and progressive removal.
  The existing implementation flips whole Quickshift regions, integrates over
  their actual cumulative pixel area and evaluates insertion on the same ranking.
- Quantus RelevanceMassAccuracy evaluates the positive pixel-wise attribution
  density. Quantus PointingGame adds a hit when any pixel with the largest
  positive superpixel coefficient falls inside the lesion. Without Quantus,
  NumPy computes the same relevance mass and PointingGame is unavailable.
- Captum Infidelity is an extra diagnostic in binary superpixel space.
  It compares the sum of weights for removed regions with the change in target
  probability under ten seeded random black masks. Lower values mean closer
  agreement for these masks.
- Robustness follows the notebook's sensitivity idea using three fixed RGB
  perturbations. The report records Cosine, Spearman and relative L2 change on
  the same three refits. Captum's Monte Carlo `sensitivity_max` is a different
  experiment and would require additional explanations.

## Outputs

By default, each invocation creates a fresh
`results/evaluation/run_<timestamp>_<id>/` directory. `--output` overrides
the parent directory for either experiment.

- `metrics.csv` contains per-image metrics, original and black-image predictions,
  both target probabilities, LIME R², superpixel count and lesion area.
- `perturbations.csv` contains each similarity, the percentage of changed RGB
  pixels, the attribution vector distance and model behavior flags.
- `summary.csv` contains mean, population standard deviation, and count.
  Paired rows use only common valid images.
- `plots/metric_comparison.png` has separate panels for the five main metrics.
- `config.json` records the preprocessing, seed, metric backends and versions.
- `images/<id>/` contains the original image, Quickshift boundaries and
  `segments.npy`, plus the ground truth mask and overlay when available.
- `images/<id>/LIME/` contains signed, positive and negative heatmaps, an RGB
  overlay, and `attributions.npy` indexed by the labels in `segments.npy`.
  It also contains the curve CSVs and plots, `explanation.json`, and
  `robustness.csv`. Each `perturbations/<name>/` contains the actual input image
  and its own explanation artifacts. The original and perturbed heatmaps share
  the scale recorded in `explanation.json`.

## Interpretation

The TU Delft lecture *Counterfactual Examples and Evaluation of XAI* describes
deletion and insertion as faithfulness proxies. Black masking can produce
out-of-distribution images, and the ranking, region sizes and masking baseline
can affect AUC. The curves measure the fixed target's predicted probability
rather than classification accuracy, and the probabilities can move up or down.

Cosine and Spearman measure attribution stability under these particular RGB
changes. A prediction change can explain a change in attributions. These
similarities cover only part of the robustness properties discussed in the
lecture. Lesion alignment measures localisation. A faithful explanation can
highlight background artifacts used by the CNN, and high lesion alignment alone
cannot establish medical correctness or causal faithfulness.

For low AUC, check the original and black-image probabilities and where the
curves rise or fall. For similarity near 1, check the unrounded similarity
scores, changed pixel percentage and L2 difference. Cosine and Spearman
can remain high when attribution magnitudes change but the direction and
ordering remain similar. Check the LIME R² before interpreting the refits.
