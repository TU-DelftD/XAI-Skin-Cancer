# SHAP / LIME image list

`shap_cohort.csv` fixes the 35 test images (5 per class) that SHAP and LIME should both explain. All images come from the Dataset B test split, and each one is from a different lesion.

| Group | Rule |
| --- | --- |
| `BCC_misclassified_as_NV`, `MEL_misclassified_as_NV` | The first five distinct lesions in `Cancer_Misclassified_As_Mole.csv`, in file order. ISIC_0026694 is skipped because it shows the same lesion as ISIC_0024313. |
| `AKIEC/BKL/DF/VASC/NV_reference` | Five test images per class, one per lesion. Images confirmed by histopathology come first, ranked by `sha256("42:" + image_id)`. DF has only four histopathology lesions in the test split, so its fifth image is consensus-confirmed. |

The NV references show what real "mole evidence" looks like, which helps when we compare the MEL/BCC errors. Rebuild the list with:

```bash
python shap_cohort/build_shap_cohort.py --dataset-b dataset_B.csv \
    --misclassified Cancer_Misclassified_As_Mole.csv --output shap_cohort/shap_cohort.csv
```

SHA-256 of the committed CSV: `082e32c390e90dc570bb61fbf63aa00d4d106f964663c60f5b6b058e822fc19b`

## Superpixels (shared by SHAP and LIME)

Both methods use the team configuration in `src/segmentation.py` (commit 42a589b) on the **original** 600×450 photo, and fill hidden superpixels with black:

```python
from src.segmentation import generate_superpixels   # scikit-image==0.25.2
segments = generate_superpixels(rgb)  # quickshift(kernel_size=3, max_dist=6, ratio=0.5, sigma=0, convert2lab=True, rng=42)
```

* **Deterministic on one platform, almost identical across platforms.** Quickshift's only random step is a tie-breaking draw from `numpy.random.default_rng(rng)`, so repeated runs on the same machine give bit-identical maps. Between a Windows laptop and Kaggle (Linux), with the same photos, versions and seed, 23 of 35 maps were identical. The other 12 differed in only **388 of 9.45 million pixels (0.004 %)**, with the same number of superpixels. The NumPy version made no difference, so these are platform floating-point differences at tie points. **Load the shared `.npy` maps from the SHAP export instead of recomputing them.**
* **Checked against the SHAP notebook.** For all 35 images, `generate_superpixels()` and the SHAP notebook gave the same maps (762–1302 superpixels, median 907). The SHAP notebook stores a SHA-256 of every map in `segmentation_hashes.csv`.
* **Pin scikit-image to 0.25.2.** `requirements.txt` does not pin it, and another release may segment differently.
* **Don't use `--legacy-segmentation` for the comparison.** LIME's default segmenter (4/200/0.2) produces different maps.
