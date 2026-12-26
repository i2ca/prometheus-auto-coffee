"""RGB localization. locate() uses the overhead view, locate_gpt() a perspective image.

Use head_vision.measure() for calibrated head-camera XY. coordinates() only
applies to the orthographic overhead camera.
"""

import cv2
import numpy as np

from head_vision import locate_gpt as locate_gpt

cv2.setNumThreads(1)


def locate(frame, kind):
    """Fit circular silhouettes in RGB. No body poses, depth or segmentation."""
    if frame.shape != (720, 960, 3):
        raise ValueError("The overhead camera must use 960 × 720 pixels.")
    r, g, b = frame.astype(np.int16).transpose(2, 0, 1)
    # Observed colours on the top plane. Ignore the floor and the robot base.
    targets = {
        "mug": ((r > 174) & (g > 174) & (b > 174) & (b - r < 12), 40),
        "grounds": ((r > 58) & (r > 1.6 * g) & (b < g) & (g > 23), 30),
        "switch": ((r > 130) & (g < 55) & (b < 55), 15),
        "lid": ((r < 43) & (g < 43) & (b < 43), 46),
    }
    mask, rad = targets[kind]
    mask[:60] = False
    mask[541:] = False
    margin = rad + 4
    a = np.arange(-margin, margin + 1)
    radius = np.hypot(a[None, :], a[:, None])
    core = radius < rad - 0.25
    rim = (radius > rad + 0.75) & (radius < rad + 3.75)
    kernel = core / core.sum() - 0.6 * rim / rim.sum()
    scores = cv2.matchTemplate(mask.astype("f"), kernel.astype("f"), cv2.TM_CCORR)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    if score < 0.46:
        raise ValueError(f"Uncertain contour for {kind} (score {score:.2f})")
    # Average the centre of the near-maximum plateau to reduce pixel bias.
    roi = scores[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3]
    y, x = np.where(roi >= score - 0.012)
    pixel = np.rint([u + margin + x.mean() - 1.5, v + margin + y.mean() - 1.5])
    return pixel.astype(int), score


def coordinates(uv):
    """World XY in metres, calibrated 1 mm/px, +X up and +Y left."""
    u, v = uv
    return np.array([745 - v, 480 - u], float) / 1000


def detect(frame, kind):
    return coordinates(locate(frame, kind)[0])
