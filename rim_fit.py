"""Local RGB edge alignment for circular features on a known horizontal plane."""

import cv2
import numpy as np


def refine(frame, seed_xy, radius, project):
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
    if support < 0.8 or score < 0.6:
        raise ValueError(f"Weak rim edges (support {support:.2f}, score {score:.2f})")
    if np.linalg.norm(xy - seed) > 0.024:
        raise ValueError("Rim too far from the visual estimate")
    uv = np.asarray(project(xy + radial * (radius + 0.00072)))
    if not ((uv >= 0) & (uv <= np.array(frame.shape[1::-1]) - 1)).all():
        raise ValueError("Rim extends outside the image")
    # Reject repeated patterns and clutter when a distant center fits almost as well.
    rival = scores[np.linalg.norm(candidates - xy, axis=1) > 0.005].max()
    if score - rival < 0.1:
        raise ValueError("Ambiguous rim alignment")
    return xy, support
