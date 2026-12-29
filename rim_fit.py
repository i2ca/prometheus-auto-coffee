"""Local RGB edge alignment for circular features on a known horizontal plane."""

import cv2
import numpy as np

MIN_SUPPORT = 0.80
SHADOW_MIN_SUPPORT = 0.30
SHADOW_MIN_SCORE = 0.20
SHADOW_MIN_SCORE_GAP = 0.04
MIN_SCORE = 0.60
MIN_SCORE_GAP = 0.10


def supported_mug_size(height, diameter, *, shadow):
    """The smaller measured mug is supported for observation and path previews."""
    min_height, min_diameter = (0.083, 0.070) if shadow else (0.085, 0.078)
    return min_height <= height <= 0.095 and min_diameter <= diameter <= 0.082


class WeakRimEdges(ValueError):
    """The image does not provide enough evidence for a metric rim fit."""


class AmbiguousRim(ValueError):
    """Different centers explain the same image almost equally well."""


def refine(frame, seed_xy, radius, project, *, shadow=False, rgbd=False, diagnostics=None):
    """Fit a projected rim near a visual estimate, in meters.

    project maps (..., 2) planar points to (..., 2) image coordinates. Support is
    the fraction of the fitted circumference with a visible edge, not a probability.
    """
    seed = np.asarray(seed_xy, dtype=float)
    if seed.shape != (2,) or not np.isfinite(seed).all() or not 0 < radius < 1:
        raise ValueError("Invalid rim center or radius")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image")

    angles = np.arange(128) * (2 * np.pi / 128)
    radial = np.stack((np.cos(angles), np.sin(angles)), axis=1)

    def sample(points):
        uv = np.asarray(project(points), dtype=np.float32)
        if not np.isfinite(uv).all():
            raise ValueError("Non-finite rim projection")
        return cv2.remap(frame, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def search(center, offsets):
        shifts = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
        candidates = center + shifts
        # Compare both sides of the physical rim so perspective and foreshortening
        # are taken into account. Saturate strong contrasts to favor complete arcs.
        inner = sample(candidates[:, None] + (radius - 0.00072) * radial)
        outer = sample(candidates[:, None] + (radius + 0.00072) * radial)
        edges = cv2.absdiff(inner, outer).max(axis=2).astype(np.float32)
        scores = np.mean(edges**2 / (edges**2 + 12**2), axis=1)
        winner = scores.argmax()
        return candidates[winner], scores[winner], edges[winner], candidates, scores

    # Search locally at 1 mm spacing and then refine to 0.1 mm spacing.
    coarse, _, _, candidates, scores = search(seed, np.arange(-24, 25) * 0.001)
    xy, score, edge, _, _ = search(coarse, np.arange(-12, 13) * 0.0001)
    support = float(np.mean(edge > 9))
    # RGB-D uses the same RGB candidate search as preview. The physical
    # station additionally requires an independent, repeated metric depth fit.
    required = SHADOW_MIN_SUPPORT if shadow or rgbd else MIN_SUPPORT
    required_score = SHADOW_MIN_SCORE if shadow or rgbd else MIN_SCORE
    if support < required or score < required_score:
        raise WeakRimEdges(
            f"Weak rim edges. Visible edge {support:.0%} (minimum {required:.0%}). "
            f"Fit score {score:.3f} (minimum {required_score:.2f})"
        )
    if np.linalg.norm(xy - seed) > 0.024:
        raise ValueError("Rim too far from the visual estimate")
    uv = np.asarray(project(xy + radial * (radius + 0.00072)))
    if not ((uv >= 0) & (uv <= np.array(frame.shape[1::-1]) - 1)).all():
        raise ValueError("Rim extends outside the image")
    # Reject repeated patterns and clutter when a distant center fits almost as well.
    rival = scores[np.linalg.norm(candidates - xy, axis=1) > 0.005].max()
    required_gap = SHADOW_MIN_SCORE_GAP if shadow or rgbd else MIN_SCORE_GAP
    if diagnostics is not None:
        diagnostics.update(score=float(score), support=support, gap=float(score - rival),
                           min_gap=required_gap, min_score=required_score, shadow=shadow)
    if score - rival < required_gap:
        raise AmbiguousRim(
            f"Ambiguous rim alignment. Visible edge {support:.0%}. "
            f"Fit score {score:.3f} (minimum {required_score:.2f}). "
            f"Another center over 5 mm away scores {rival:.3f}. "
            f"Gap {score - rival:.3f} (minimum {required_gap:.2f})"
        )
    return xy, support
