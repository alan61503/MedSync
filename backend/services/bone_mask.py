"""Heuristic bone mask for knee radiographs.

Used (1) as the XAI-guided "bone-only" model input and (2) as the anatomical reference region for
measuring how much attribution falls on bone. It is a documented heuristic, not a segmentation model:
3-class multi-Otsu on a lightly smoothed image, brightest class = bone, then border removal, removal of
small bright components (side letters, calibration markers), closing, hole filling and a small dilation.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu

BORDER_FRACTION = 0.04    # image border band treated as non-anatomical
MIN_COMPONENT_FRACTION = 0.01  # components smaller than this share of the image are dropped (letters, markers)


def bone_mask(gray: np.ndarray) -> np.ndarray:
    """Boolean bone mask for a 2-D grayscale image (any size, any numeric range)."""
    g = ndi.gaussian_filter(np.asarray(gray, dtype=np.float64), sigma=max(1.0, gray.shape[0] / 256))
    try:
        threshold = threshold_multiotsu(g, classes=3)[-1]
    except ValueError:  # constant image
        return np.zeros(gray.shape, dtype=bool)
    m = g > threshold
    h, w = m.shape
    b = max(1, int(round(BORDER_FRACTION * min(h, w))))
    m[:b] = m[-b:] = False
    m[:, :b] = m[:, -b:] = False
    m = ndi.binary_opening(m, iterations=2)
    labels, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, labels, range(1, n + 1))
        m = np.isin(labels, 1 + np.flatnonzero(sizes >= MIN_COMPONENT_FRACTION * m.size))
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    return ndi.binary_dilation(m, iterations=2)


def apply_bone_mask(gray_uint8: np.ndarray) -> np.ndarray:
    """Zero everything outside the bone mask (uint8 in, uint8 out)."""
    return (np.asarray(gray_uint8) * bone_mask(gray_uint8)).astype(np.uint8)
