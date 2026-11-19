# SHAP superpixel segmentation

| Parameter | Value | How to use it in SHAP |
|---|---|---|
| Algorithm | Quickshift | Call `generate_superpixels` on the original RGB image. |
| `kernel_size` | `3` | Use this kernel width when generating the map. |
| `max_dist` | `6` | Use this maximum distance between pixels that can be linked. |
| `ratio` | `0.5` | Use this weighting of color relative to spatial proximity. |
| `sigma` | `0` | Use this Gaussian smoothing setting before segmentation. |
| `convert2lab` | `True` | Convert RGB to Lab internally for Quickshift. |
| `rng` | `42` | Use this segmentation seed through the shared function. |
| `channel_axis` | `-1` | Keep RGB channels on the last axis. |
| `return_tree` | `False` | Use the 2D label map returned by Quickshift. |
| Black masking | RGB `[0, 0, 0]` | Fill pixels in hidden superpixels before CNN preprocessing. |

## Generate or load the label map

From the repository root, import `generate_superpixels` from `src.segmentation`
and pass it the original H × W × 3 RGB NumPy array. LIME saves the map it used
to `results/lime/<image_stem>/<image_stem>_superpixels.npy`. Load that file
with `np.load` to reuse the exact labels. To save a map yourself, use
`np.save("example_superpixels.npy", segments)`.

Quickshift produces a variable number of superpixels. Use
`int(segments.max()) + 1` for the current image since labels start at zero
and are consecutive. A binary mask has one entry per superpixel.
`1` keeps the superpixel visible. `0` hides it by replacing its pixels with
RGB `[0, 0, 0]`.

Use `load_model` and `make_predict_fn` from `src.lime.predictor` with the
same checkpoint. Pass the transform returned by `load_model` to
`make_predict_fn` so it applies the same CNN resizing, tensor conversion
and normalization after masking. The callback accepts a batch of uint8
RGB images and returns class probabilities.

Use seed 42 for SHAP's random sampling where applicable.
LIME and SHAP may sample different masks even with the same seed.

## Minimal example

```python
import numpy as np
from PIL import Image

from src.segmentation import BLACK_MASK_VALUE, generate_superpixels

with Image.open("example.jpg") as source:
    image = np.asarray(source.convert("RGB"))

segments = generate_superpixels(image)
# Or load the map produced by LIME for this image:
# segments = np.load("results/lime/example/example_superpixels.npy")

num_superpixels = int(segments.max()) + 1
visible = np.ones(num_superpixels, dtype=bool)
visible[0] = False

masked_image = image.copy()
masked_image[~visible[segments]] = BLACK_MASK_VALUE
# With predict_fn from make_predict_fn:
# probabilities = predict_fn(masked_image[None])[0]
```

## Reproducibility

Use the same original RGB image and dimensions, Quickshift configuration,
segmentation map, and black masking strategy for both methods. Compare
explanations for the same target class using the same CNN model, checkpoint
and preprocessing.
