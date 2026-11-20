"""Save aligned RGB, segmentation and attribution images for evaluation."""

import matplotlib
import matplotlib.image
import numpy as np
from PIL import Image
from skimage.segmentation import mark_boundaries


def save_image_context(folder, image, segments, lesion):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(folder / "original.png")
    np.save(folder / "segments.npy", segments)
    matplotlib.image.imsave(folder / "segmentation.png", mark_boundaries(image, segments))
    if lesion is not None:
        Image.fromarray(lesion).save(folder / "lesion_mask.png")
        overlay = image.copy()
        overlay[lesion] = 0.6 * image[lesion] + 0.4 * np.array([0, 255, 0])
        Image.fromarray(overlay).save(folder / "lesion_overlay.png")


def save_attributions(folder, image, segments, weights, limit):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "attributions.npy", weights)
    values = weights[segments]
    matplotlib.image.imsave(folder / "signed_heatmap.png", values,
                             cmap="RdBu_r", vmin=-limit, vmax=limit)
    matplotlib.image.imsave(folder / "positive_attributions.png", np.maximum(values, 0),
                             cmap="Reds", vmin=0, vmax=limit)
    matplotlib.image.imsave(folder / "negative_attributions.png", np.maximum(-values, 0),
                             cmap="Blues", vmin=0, vmax=limit)
    colors = matplotlib.colormaps["RdBu_r"]((values / limit + 1) / 2)[..., :3]
    opacity = 0.75 * np.abs(values[..., None]) / limit
    overlay = (1 - opacity) * image + opacity * (255 * colors)
    Image.fromarray(np.rint(overlay).astype(np.uint8)).save(folder / "heatmap_overlay.png")
