"""Operator-only rendering of optical depth aligned with the head image."""

import cv2
import numpy as np

from mug_depth import _depth_mm
from real_projection import D435I_PADDING
from robot_limits import limits

# Keep a fixed color scale across frames so hand motion cannot recolor the
# table. Valid measurements beyond the work area use the endpoint colors.
NEAR_MM = 250
FAR_MM = 850


def depth_rgb(frame):
    """Return a letterboxed RGB view. Warm colors are near and black is invalid."""
    if getattr(frame, "sensor", None) != "D435i":
        raise ValueError("The head camera does not provide D435i depth")
    depth = _depth_mm(getattr(frame, "depth_png", None))
    low, high = limits.depth.range_mm
    valid = (depth > low) & (depth < high)
    if not valid.any():
        raise ValueError("No valid head depth measurements")

    level = (FAR_MM - depth.astype(np.float32)) * (255 / (FAR_MM - NEAR_MM))
    bgr = cv2.applyColorMap(level.clip(0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    return np.pad(rgb, ((D435I_PADDING, D435I_PADDING), (0, 0), (0, 0)))
