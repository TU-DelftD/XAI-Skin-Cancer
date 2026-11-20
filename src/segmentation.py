"""Shared superpixel settings for explanations of RGB images."""

import numpy as np
from skimage.segmentation import quickshift

QUICKSHIFT_PARAMETERS = {
    "kernel_size": 3,
    "max_dist": 6,
    "ratio": 0.5,
    "sigma": 0,
    "convert2lab": True,
    "rng": 42,
    "channel_axis": -1,
    "return_tree": False,
}
BLACK_MASK_VALUE = 0


def generate_superpixels(
    image: np.ndarray, *, parameters: dict | None = None,
) -> np.ndarray:
    """Segment the original RGB image into consecutive, zero-based labels."""
    if parameters is None:
        parameters = QUICKSHIFT_PARAMETERS
    segments = quickshift(image, **parameters)
    _, labels = np.unique(segments, return_inverse=True)
    return labels.reshape(segments.shape)
