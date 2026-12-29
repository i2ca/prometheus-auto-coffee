"""Local RGB edge alignment for circular features on a known horizontal plane."""

import cv2
import numpy as np

from robot_limits import limits as cfg


def supported_mug_size(height, diameter, *, shadow):
    """The smaller measured mug is supported for observation and path previews."""
    mug = cfg.mug
    min_height = mug.shadow_min_height_m if shadow else mug.min_height_m
    min_diameter = mug.shadow_min_diameter_m if shadow else mug.min_diameter_m
    return (
        min_height <= height <= mug.max_height_m
        and min_diameter <= diameter <= mug.max_diameter_m
    )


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
    vision = cfg.vision
    support = float(np.mean(edge > vision.edge_threshold))
    # RGB-D uses the same RGB candidate search as preview. The physical
    # station additionally requires an independent, repeated metric depth fit.
    prefix = "shadow_" if shadow or rgbd else ""
    required = getattr(vision, prefix + "min_support")
    required_score = getattr(vision, prefix + "min_score")
    required_gap = getattr(vision, prefix + "min_score_gap")
    key = "limits.vision." + prefix
    evidence = (
        f"  Visible edge {support:.2%} | {key}min_support = {required:.2%}.\n"
        f"  Fit score {score:.6g} | {key}min_score = {required_score:g}."
    )
    if diagnostics is not None:
        diagnostics.update(
            score=float(score), support=support, min_support=required, min_score=required_score,
            shadow=shadow, rgbd=rgbd, edge_threshold=vision.edge_threshold, failed_limits=[],
        )
    if support < required or score < required_score:
        failures = {}
        if support < required:
            failures[key + "min_support"] = f"short by {100 * (required - support):.3g} percentage points"
        if score < required_score:
            failures[key + "min_score"] = f"short by {required_score - score:.6g}"
        if diagnostics is not None:
            diagnostics["failed_limits"] = list(failures)
        details = "\n".join(f"  Failed {name} | {detail}." for name, detail in failures.items())
        raise WeakRimEdges(f"Weak rim edges.\n{details}\n{evidence}")
    seed_distance = np.linalg.norm(xy - seed)
    if seed_distance > vision.max_seed_delta_m:
        raise ValueError(
            f"Rim too far from the visual estimate. Displacement {1000 * seed_distance:.3f} mm "
            f"> {1000 * vision.max_seed_delta_m:g} mm (limits.vision.max_seed_delta_m)."
        )
    uv = np.asarray(project(xy + radial * (radius + 0.00072)))
    if not ((uv >= 0) & (uv <= np.array(frame.shape[1::-1]) - 1)).all():
        raise ValueError("Rim extends outside the image")
    # Reject repeated patterns and clutter when a distant center fits almost as well.
    distances = np.linalg.norm(candidates - xy, axis=1)
    others = np.flatnonzero(distances > vision.rival_distance_m)
    if not others.size:
        raise ValueError("No RGB center to compare. Check limits.vision.rival_distance_m.")
    index = others[scores[others].argmax()]
    rival = scores[index]
    gap = score - rival
    if diagnostics is not None:
        diagnostics.update(
            gap=float(gap), min_gap=required_gap, rival_score=float(rival),
            rival_distance_m=float(distances[index]), min_rival_distance_m=vision.rival_distance_m,
        )
    if gap < required_gap:
        if diagnostics is not None:
            diagnostics["failed_limits"] = [key + "min_score_gap"]
        raise AmbiguousRim(
            f"Ambiguous rim alignment.\n"
            f"  Failed {key}min_score_gap | gap {gap:.6g} < {required_gap:g} "
            f"| short by {required_gap - gap:.6g}.\n"
            f"  Alternative score {rival:.6g} at {1000 * distances[index]:.3f} mm from the best center "
            f"(limits.vision.rival_distance_m = {vision.rival_distance_m:g} m, "
            f"over {1000 * vision.rival_distance_m:g} mm).\n"
            f"{evidence}"
        )
    return xy, support
