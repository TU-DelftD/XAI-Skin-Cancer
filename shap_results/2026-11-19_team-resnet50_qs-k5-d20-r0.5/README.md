# SHAP results: team ResNet-50, shared superpixels (kernel_size=5, max_dist=20, ratio=0.5)

Numerical outputs of the SHAP study on the 35-image list in [`shap_cohort/shap_cohort.csv`](../../shap_cohort/shap_cohort.csv). Use these files to compare LIME, other explainers or other models with SHAP, superpixel by superpixel, without rerunning anything.

| Setting | Value |
|---|---|
| Model | Team ResNet-50 `model/best.pt` (epoch 34, sha256 `c7c43607…`), preprocessing as in `predict.py` |
| Images | Original 600×450 HAM10000 JPEGs, no resizing before segmentation |
| Superpixels | `quickshift(kernel_size=5, max_dist=20, ratio=0.5, sigma=0, convert2lab=True, rng=42)`, scikit-image 0.25.2, labels 0…n−1 (123–180 per image, median 148) |
| Hidden superpixels | Filled black (RGB 0, 0, 0) |
| SHAP | Permutation SHAP (32 random orders + reverses, seed 42), KernelSHAP fitted on the same masks, occlusion |
| Units | Percentage points (pp) of class probability |
| Run | Kaggle T4, 2026-11-19, code in `source_notebook.ipynb` |

## Start here

```python
import numpy as np, pandas as pd
maps = np.load("superpixel_maps.npz")                    # maps["ISIC_0027125"] -> (450, 600) int32 labels
shap = pd.read_csv("native_region_scores_pp.csv.gz")     # one row per image x superpixel x class
cases = pd.read_csv("case_scores.csv")                   # one row per image: predictions, probabilities

# SHAP map for melanoma on one image, as a pixel image:
s = shap[(shap.image_id == "ISIC_0027125") & (shap["class"] == "MEL")].sort_values("region_id")
pixel_map = s["Permutation SHAP"].to_numpy()[maps["ISIC_0027125"]]
```

**Comparing with LIME:** pass `maps[image_id]` to LIME as `segmentation_fn=lambda img: maps[image_id]`, use `hide_color=0`, then join LIME's `local_exp[class_index]` to `native_region_scores_pp.csv.gz` on `region_id` and `class`. `lime_example.py` has an `agreement_with_shap()` helper (Spearman and top-10 overlap). Please **load these maps** rather than recomputing them: recomputing on another operating system can move a handful of boundary pixels. `segmentation_hashes.csv` stores a SHA-256 of every map (`segments_array_sha256`) and of every decoded photo (`rgb_array_sha256`), so you can check that you use identical inputs.

**Which method to use:** Permutation SHAP was the most faithful and the most stable in our evaluation. Our KernelSHAP variant reuses the permutation masks and was unstable (split-half ρ ≈ 0.13), so don't treat its values as standard KernelSHAP.

## Files

| File | One row per | Contents |
|---|---|---|
| `cohort.csv` | image | The image list as used (group, lesion, rank, confirmation type) |
| `case_scores.csv` | image | Model prediction, `correct`, probabilities for all classes (`p_*`), probabilities for the all-black photo (`black_p_*`), number of superpixels and masks scored |
| `superpixel_maps.npz` | image | The superpixel label maps (key = image ID) |
| `segmentation_hashes.csv` | image | Superpixel count and SHA-256 fingerprints of photo and map |
| `native_region_scores_pp.csv.gz` | image × superpixel × class | `KernelSHAP`, `Permutation SHAP`, `Occlusion` (pp), plus superpixel `pixels` and `lesion_fraction` (share inside the expert lesion mask) |
| `evaluation_by_image.csv` | image × explained class × method | All evaluation measures (see below). `role` = `true` (true class) or `predicted` (model's wrong prediction) |
| `evaluation_scorecard.csv` | measure | Medians with bootstrap 95 % CIs, true class, all images |
| `evaluation_kernelshap_by_subset.csv` | subset × role | KernelSHAP measures split by error / correct reference / wrong reference |
| `deletion_insertion_curves.csv.gz` | image × method × curve × step | P(class) as superpixels are removed (`deletion`) or added (`insertion`) in order of importance, by share of photo area. Includes random and least-important-first orders |
| `counterfactual_flips.csv` | image | Area that must be blacked out (most important first) before the prediction changes, and the new class (KernelSHAP order) |
| `robustness_input_perturbations.csv` | image × class × method × perturbation | Map similarity after invisible noise (σ = 4/255) or +5 % brightness, same superpixels and random orders |
| `fill_robustness_by_image.csv` | image × fill | Exact 6-group SHAP with mean-colour or blur fill, or a brighter photo, compared with black fill |
| `group_sampling_by_case.csv`, `sampling_summary.csv` | run / method × budget | Error of the SHAP estimators against exact 6-group SHAP, over 5 seeds |
| `lesion_alignment.csv`, `group_summary.csv` | image × class / group | Share of the strongest evidence inside the lesion |
| `manifest.json` | – | All settings, package versions and hashes. `rgb/` and `segments/` paths in it refer to the original run folder; photos are not included here (get them from the Kaggle HAM10000 dataset) |

### Evaluation columns in `evaluation_by_image.csv`

| Goal | Columns | Better |
|---|---|---|
| Faithfulness | `deletion_auc` (lower), `insertion_auc`, `deletion_gain` / `insertion_gain` (vs random order), `faithfulness_corr` (Bhatt et al., 2020), `lerf_deletion_auc`, `morf_lerf_gap` (least- minus most-important-first) | higher unless noted |
| Robustness | `split_half_spearman`, `split_half_top10_jaccard` (two halves of the random orders), `noise_*` and `bright_*` (`spearman`, `top10_jaccard`, `relative_change` lower) | higher unless noted |
| Sparsity | `gini`, `complexity` (normalised entropy, lower), `share_for_half` (share of superpixels holding 50 % of the evidence, lower), `area_to_halve` (lower) | – |
| Plausibility | `pointing_game`, `lesion_enrichment` | – |
| Counterfactual | `flip_area`, `flip_to`, `flip_lesion_share`, `random_flip_area` (only for the predicted class) | – |
| Errors | `true_vs_NV_spearman` (KernelSHAP true-class map vs NV map) | – |

## Known limits

* Five lesions per class: report medians and single images, not significance tests.
* The black fill is an unusual input. A fully black photo is classified as BKL for every image, and deletion/insertion measures partly test the model's reaction to black patches.
* Deletion/insertion curves use 5 % area steps, so `area_to_halve` and `flip_area` of 0.05 mean "within the first 5 %".
