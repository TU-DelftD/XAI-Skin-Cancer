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

```python
from PIL import Image
import numpy as np
from skimage.segmentation import quickshift   # scikit-image==0.25.2

rgb = np.asarray(Image.open(f"images/{image_id}.jpg").convert("RGB"))  # original 600x450, no resize
segments = quickshift(rgb, kernel_size=4, max_dist=200, ratio=0.2, sigma=0, convert2lab=True, rng=42)
```

* **Deterministic.** Quickshift's only random step is a tie-breaking draw from `numpy.random.default_rng(rng)`. Two separate processes produced the same map bit for bit. Seeds 43 and 102 produce different maps, so the seed must stay at 42.
* **Matches LIME's default today, but only by accident.** `LimeImageExplainer(random_state=42)` draws its own segmentation seed (102). We checked this with `lime` 0.2.0.1 and scikit-image 0.25.2: Quickshift no longer has a `random_seed` argument (it is now `rng`), so LIME silently drops it and Quickshift uses its default `rng=42`. With a scikit-image version that still accepts `random_seed`, LIME would segment with seed 102 instead. Pass the shared map through `segmentation_fn`; don't rely on the default.
* **Resizing changes the map.** Segment the original photo. The model's own 224×224 resize belongs inside `predict_fn`.
