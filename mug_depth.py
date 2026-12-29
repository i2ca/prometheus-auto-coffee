"""Estimate the tabletop and mug geometry from calibrated D435i depth and IMU.

The publisher can repeat a depth PNG with a new RGB timestamp. A single fit
cannot establish synchronization or authorize motion.
"""

import base64
import io

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from real_projection import D435I_HEIGHT, D435I_PADDING, WIDTH, D435iCamera, d435i_matrix
from rim_fit import supported_mug_size
from robot_limits import limits as cfg


def _depth_mm(encoded):
    if not isinstance(encoded, str) or not 0 < len(encoded) <= 1_000_000:
        raise ValueError("Missing or oversized D435i raw depth")
    try:
        payload = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(payload), formats=["PNG"]) as image:
            if image.size != (WIDTH, D435I_HEIGHT) or image.mode != "I;16":
                raise ValueError("Expected 640x360 grayscale depth in millimeters")
            return np.array(image, dtype=np.uint16)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid raw D435i depth PNG") from exc


def _circle(points, seed, radius):
    """Find a unique nearby known-radius wall, then refine its center robustly."""
    depth = cfg.depth
    axes = np.arange(-10, 11) * 0.002
    offsets = np.stack(np.meshgrid(axes, axes), axis=-1).reshape(-1, 2)
    candidates = seed + offsets[np.linalg.norm(offsets, axis=1) <= depth.max_seed_delta_m]
    subset = points[::max(1, len(points) // 2048)]
    error = np.hypot(subset[:, 0] - candidates[:, 0, None],
                     subset[:, 1] - candidates[:, 1, None]) - radius
    scores = np.mean(1 / (1 + (error / 0.002) ** 2), axis=1)
    best = scores.argmax()
    center = candidates[best]
    rival = np.linalg.norm(candidates - center, axis=1) > depth.rival_distance_m
    if not rival.any():
        raise ValueError("No depth center to compare. Check depth.rival_distance_m and depth.max_seed_delta_m.")
    if scores[rival].max() >= depth.rival_score_ratio * scores[best]:
        raise ValueError("Ambiguous depth cylinder centers")
    near = points[np.abs(np.linalg.norm(points - center, axis=1) - radius) < depth.fit_tolerance_m]
    if len(near) < depth.min_samples:
        raise ValueError("Insufficient D435i wall samples")
    fit = least_squares(lambda xy: np.linalg.norm(near - xy, axis=1) - radius,
                        center, loss="soft_l1", f_scale=0.0015, max_nfev=30)
    if not fit.success or np.linalg.norm(fit.x - seed) > depth.max_seed_delta_m:
        raise ValueError("Depth cylinder disagrees with the visual seed")
    return fit.x


def _local_surface(xyz, center, diagnostics, rpy):
    """Fit the surrounding support surface without a configured Z prior."""
    delta = xyz[:, :2] - center
    distance = np.linalg.norm(delta, axis=1)
    ring = (distance > 0.065) & (distance < 0.135)
    # Equal weight per sector so the near side cannot dominate a tilted plane.
    offsets = delta[ring]
    heights = xyz[ring, 2]
    sector = np.floor(np.arctan2(offsets[:, 1], offsets[:, 0]) * (8 / np.pi)).astype(int) % 16
    points = []
    for i in range(16):
        mask = sector == i
        if mask.sum() >= 25:
            points.append([*np.median(offsets[mask], axis=0), np.median(heights[mask])])
    diagnostics["surface_sectors"] = len(points)
    diagnostics["surface_issue"] = "insufficient angular coverage"
    if len(points) < 6:
        return None
    x, y, z = np.asarray(points).T
    # With only one side of the mug visible, a free plane can extrapolate
    # poorly. A level table has its normal along gravity in the pelvis frame.
    if rpy is not None and np.max(np.abs(rpy[:2])) < 0.2:
        roll, pitch = rpy[:2]
        projected = z - x * np.tan(pitch) / np.cos(roll) + y * np.tan(roll)
        median = np.median(projected)
        inliers = np.abs(projected - median) <= 0.006
        diagnostics["level_sectors"] = int(inliers.sum())
        if inliers.sum() >= max(6, 0.75 * len(points)):
            diagnostics["level_table_mm"] = float(1000 * np.median(projected[inliers]))
    if len(points) < 10:
        return None
    matrix = np.column_stack((x, y, np.ones_like(z)))
    fit = least_squares(lambda p: matrix @ p - z, [0, 0, np.median(z)],
                        loss="soft_l1", f_scale=0.003)
    good = np.abs(matrix @ fit.x - z) < 0.005
    if not fit.success or good.sum() < 10 or np.linalg.norm(fit.x[:2]) > 0.20:
        diagnostics["surface_issue"] = "inconsistent surface or excessive slope"
        return None
    diagnostics.pop("surface_issue")
    return float(fit.x[2])


def _cloud(frame, camera):
    if not isinstance(camera, D435iCamera) or not np.array_equal(d435i_matrix(frame), camera.K):
        raise ValueError("Depth diagnostic requires matching D435i intrinsics")
    if camera.nominal_mount:
        raise ValueError("Depth diagnostic requires a measured D435i mount")
    depth = _depth_mm(frame.depth_png)
    low, high = cfg.depth.range_mm
    rows, cols = np.nonzero((depth > low) & (depth < high))
    z = depth[rows, cols] * 0.001
    k = camera.K
    xyz = np.column_stack(((cols - k[0, 2]) * z / k[0, 0],
                           (rows + D435I_PADDING - k[1, 2]) * z / k[1, 1], z))
    return rows, cols, xyz @ camera.rotation.T + camera.position


def _fit_table(xyz, camera, rpy):
    """Fit the dominant depth plane, then align its normal with IMU vertical."""
    table = cfg.table_fit
    attitude = np.asarray(rpy, dtype=float)
    if attitude.shape != (3,) or not np.isfinite(attitude).all():
        raise ValueError("Table estimation requires a valid IMU orientation")
    roll, pitch = attitude[:2]
    up = np.array([-np.sin(pitch), np.cos(pitch)*np.sin(roll), np.cos(pitch)*np.cos(roll)])
    if up[2] < max(table.min_up_z, cfg.workspace.min_table_normal_z):
        raise ValueError("Table normal outside the modeled tilt range")
    x, y, z = xyz.T
    x_min, x_max = table.x_range_m
    z_min, z_max = table.z_range_m
    points = xyz[
        (x > x_min)
        & (x < x_max)
        & (abs(y) < table.max_abs_y_m)
        & (z > z_min)
        & (z < z_max)
    ]
    if len(points) < table.min_samples:
        raise ValueError("Insufficient tabletop depth")
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(12000, len(points)), replace=False)]
    a = np.column_stack((sample[:, :2], np.ones(len(sample))))
    b = sample[:, 2]
    triples = rng.integers(len(sample), size=(128, 3))
    candidates = (np.linalg.pinv(a[triples]) @ b[triples, None])[:, :, 0]
    candidates = candidates[np.linalg.norm(candidates[:, :2], axis=1) < table.max_slope]
    if not len(candidates):
        raise ValueError("No shallow support plane")
    errors = abs(a[:2500] @ candidates.T - b[:2500, None])
    votes = (errors < table.inlier_tolerances_m[-1]).sum(axis=0)
    plane = candidates[votes.argmax()]
    for tol in table.inlier_tolerances_m:
        keep = abs(a @ plane - b) < tol
        if keep.mean() < table.min_inlier_fraction:
            raise ValueError("No dominant tabletop")
        plane, _, rank, _ = np.linalg.lstsq(a[keep], b[keep], rcond=None)
        if rank < 3 or np.linalg.norm(plane[:2]) > table.max_slope:
            raise ValueError("Unreliable tabletop slope")
    normal = np.r_[-plane[:2], 1.]
    unit = normal / np.linalg.norm(normal)
    angle = np.arccos(np.clip(unit @ up, -1., 1.))
    # Rotate about the optical center, preserving the measured normal distance.
    correction = Rotation.align_vectors(up[None, :], unit[None, :])[0].as_matrix()
    distance = (plane[2] - normal @ camera.position) / np.linalg.norm(normal)
    offset = up @ camera.position + distance
    if not np.isfinite(offset) or not distance < 0:
        raise ValueError("Invalid camera-to-table distance")
    return dict(
        plane=plane.tolist(), correction=correction.tolist(), up=up.tolist(),
        distance_m=float(distance), offset_m=float(offset),
        tilt_difference_deg=float(np.degrees(angle)), coverage=float(keep.mean()),
        median_error_mm=float(1000 * np.median(abs(a[keep] @ plane - b[keep]))),
    )


def table_height(surface, xy):
    """Pelvis-frame Z on the IMU-aligned plane at a given horizontal location."""
    up = np.asarray(surface["up"])
    z = (surface["offset_m"] - up[:2] @ xy) / up[2]
    low, high = cfg.workspace.level_table_z_m
    if not low <= z <= high:
        raise ValueError("Estimated table outside the modeled height range")
    return float(z)


def estimate_support_plane(frame, camera, rpy):
    """Estimate the table before a mug has been localized, without a height prior."""
    _, _, xyz = _cloud(frame, camera)
    surface = _fit_table(xyz, camera, rpy)
    surface["origin_z_m"] = table_height(surface, (0., 0.))
    return surface


def observe_mug_height(frame, camera, rpy, rim_seed, bench):
    """Estimate visible mug height from a new exposure, off the servo thread.

    The earlier rim is a horizontal search seed only. Estimate the top edge
    sector by sector to avoid treating a few high returns as the top of the
    mug. This diagnostic cannot establish load or authorize finger release.
    """
    _, _, cloud = _cloud(frame, camera)
    surface = _fit_table(cloud, camera, rpy)
    table_height(surface, (0., 0.))
    basis = Rotation.align_vectors([surface["up"]], [[0., 0., 1.]])[0].as_matrix()
    camera_center = camera.position @ basis
    xyz = (cloud - camera.position) @ np.asarray(surface["correction"]).T @ basis + camera_center
    xyz[:, 2] -= surface["offset_m"]
    seed = (np.asarray(rim_seed) @ basis)[:2]
    depth = cfg.depth
    radius, height = bench.mug_diameter_m / 2, bench.mug_height_m
    xy = xyz[:, :2]
    keep = (
        (xyz[:, 2] > cfg.table_fit.support_tolerance_m)
        & (np.abs(np.linalg.norm(xy - seed, axis=1) - radius) < depth.seed_wall_tolerance_m)
        & (np.sum((xy - seed) * (camera_center[:2] - xy), axis=1) > 0)
    )
    points = xyz[keep]
    if len(points) < depth.min_samples:
        raise ValueError("Insufficient visible mug wall")
    center = _circle(points[:, :2], seed, radius)
    offsets = points[:, :2] - center
    residual = np.linalg.norm(offsets, axis=1) - radius
    valid = np.abs(residual) < depth.inlier_tolerance_m
    if valid.sum() < depth.min_samples or valid.mean() < depth.min_inlier_fraction:
        raise ValueError("Unreliable visible mug cylinder")
    bearing = np.arctan2(*(camera_center[:2] - center)[::-1])
    angle = np.arctan2(*offsets[valid].T[::-1]) - bearing
    angles = np.degrees(np.angle(np.exp(1j * angle)))
    _check_wall_fit(angles, residual[valid], None)
    heights = points[valid, 2]
    bins = np.floor((angles + 90) / 10).astype(int)
    tops = []
    for sector in range(18):
        samples = heights[bins == sector]
        if len(samples) >= depth.min_samples_per_bin:
            tops.append(np.percentile(samples, 98))
    if not tops or len(tops) < depth.min_occupied_bins:
        raise ValueError("Too few visible mug rim sectors")
    top = float(np.median(tops))
    if np.count_nonzero(abs(np.asarray(tops) - top) <= depth.fit_tolerance_m) < depth.min_occupied_bins:
        raise ValueError("Mug rim height is inconsistent across sectors")
    bands = np.histogram((heights - top + height) / height, bins=depth.height_bands)[0]
    if min(bands) < depth.min_samples_per_band:
        raise ValueError("Too little visible wall below the mug rim")
    return dict(
        timestamp=frame.timestamp, center_xy_mm=(1000 * center).round(2).tolist(),
        rim_above_table_mm=round(1000 * top, 2),
        estimated_base_above_table_mm=round(1000 * (top - height), 2),
        visible_sectors=len(tops),
    )


def estimate_table(frame, camera, uv, height, rpy):
    """Exclude the mug from the fit, then check support around its projected rim."""
    table = cfg.table_fit
    rows, cols, xyz = _cloud(frame, camera)
    outside = np.hypot(cols - uv[0], rows + D435I_PADDING - uv[1]) > table.exclude_radius_px
    surface = _fit_table(xyz[outside], camera, rpy)
    plane = np.asarray(surface["plane"])
    normal = np.r_[-plane[:2], 1.]
    ray = camera.rotation @ np.linalg.solve(camera.K, np.r_[uv, 1.])
    if normal @ ray >= -table.min_ray_descent:
        raise ValueError("Unreliable table intersection")
    rim = camera.position + ray * ((plane[2] + height - normal @ camera.position) / (normal @ ray))
    gap = np.linalg.norm(xyz[:, :2] - rim[:2], axis=1)
    inner, outer = table.support_ring_m
    ring = xyz[(gap > inner) & (gap < outer)]
    supported = ring[abs(ring @ normal - plane[2]) < table.support_tolerance_m]
    if len(supported) < max(table.min_support_samples, len(ring) * table.min_support_fraction):
        raise ValueError("Table plane lacks support near the mug")
    offsets = supported[:, :2] - rim[:2]
    sectors = np.unique(np.floor(np.arctan2(offsets[:, 1], offsets[:, 0]) * 8 / np.pi) % 16)
    if len(sectors) < table.min_support_sectors:
        raise ValueError("Table support covers too little of the mug perimeter")
    return dict(surface, z_m=float(rim[2] - height), sectors=int(len(sectors)))


def level_rim(surface, camera, uv, height):
    """Map an observed rim pixel into the pelvis frame for level-table planning."""
    table = cfg.table_fit
    up = np.asarray(surface["up"])
    ray = np.asarray(surface["correction"]) @ camera.rotation @ np.linalg.solve(camera.K, np.r_[uv, 1.])
    if (
        up @ ray >= -table.min_ray_descent
        or surface["distance_m"] + height >= 0
        or up[2] < table.min_up_z
    ):
        raise ValueError("Invalid level-table projection")
    xyz = camera.position + ray * ((surface["distance_m"] + height) / (up @ ray))
    return xyz, table_height(surface, xyz[:2])


class WallFitError(ValueError):
    """Retain the rejected depth sample's metrics, including on a later recheck."""

    def __init__(self, fit, failures):
        self.fit = fit
        lines = [f"  limits.depth.{key} | {detail}" for key, detail in failures.items()]
        super().__init__("D435i side-wall fit rejected.\n" + "\n".join(lines))


def _check_wall_fit(angles, residual, diagnostics):
    """Check angular support and radial error independently before returning a center."""
    depth = cfg.depth
    arc = float(np.diff(np.percentile(angles, [5, 95]))[0])
    counts, edges = np.histogram(angles, bins=np.arange(-90, 91, 10))
    occupied = int(np.count_nonzero(counts >= depth.min_samples_per_bin))
    rms = float(np.sqrt(np.mean(residual ** 2)) * 1000)
    failures = {}
    if arc < depth.min_arc_deg:
        failures["min_arc_deg"] = (
            f"arc {arc:.6g}° < {depth.min_arc_deg:g}° | short by {depth.min_arc_deg - arc:.6g}°."
        )
    if occupied < depth.min_occupied_bins:
        failures["min_occupied_bins"] = (
            f"{occupied}/{len(counts)} occupied sectors, minimum {depth.min_occupied_bins} "
            f"(10° each, limits.depth.min_samples_per_bin = {depth.min_samples_per_bin})."
        )
    if rms > depth.max_rms_mm:
        failures["max_rms_mm"] = (
            f"wall RMS {rms:.6g} mm > {depth.max_rms_mm:g} mm | excess {rms - depth.max_rms_mm:.6g} mm."
        )
    if diagnostics is not None or failures:
        fit = dict(
            arc_deg=arc, min_arc_deg=depth.min_arc_deg,
            bin_edges_deg=edges.tolist(), samples_per_bin=counts.tolist(),
            min_samples_per_bin=depth.min_samples_per_bin,
            occupied_bins=occupied, min_occupied_bins=depth.min_occupied_bins,
            residual_mm=rms, max_rms_mm=depth.max_rms_mm,
            failed_limits=[f"limits.depth.{key}" for key in failures],
        )
        if diagnostics is not None:
            diagnostics["wall_fit"] = fit
        if failures:
            raise WallFitError(fit, failures)
    return arc, rms


def depth_rim(frame, camera, bench, uv, *, diagnostics=None, rpy=None):
    """Estimate XY using the exterior wall. Z is the measured table plus mug height.

    uv uses the padded RGB frame. Raw depth uses optical-axis millimeters in
    the unpadded 640x360 image. The camera pose maps optical axes to the pelvis.
    """
    table, height, diameter = bench.table_z_m, bench.mug_height_m, bench.mug_diameter_m
    if (not all(type(v) in (int, float) and np.isfinite(v) for v in (table, height, diameter))
            or not supported_mug_size(height, diameter, shadow=True)):
        raise ValueError("Invalid measured bench geometry")
    radius, top = diameter / 2, table + height
    seed = camera.unproject(uv, top)
    rows, cols, xyz = _cloud(frame, camera)
    if diagnostics is not None:
        surface = _local_surface(xyz, seed, diagnostics, rpy)
        if surface is not None:
            diagnostics.update(local_table_mm=1000 * surface,
                               table_delta_mm=1000 * (surface - table))
        # A broad ring outside the mug can reveal a height discrepancy even
        # when the wall fit fails. Never use this surface as a replacement bench.
        distance_px = np.hypot(cols - uv[0], rows + D435I_PADDING - uv[1])
        nearby_z = xyz[(distance_px >= 80) & (distance_px <= 130), 2]
        if nearby_z.size >= 200:
            low, median, high = np.percentile(nearby_z, [25, 50, 75]) * 1000
            diagnostics.update(nearby_z_mm=float(median), nearby_iqr_mm=float(high - low),
                               table_z_mm=1000 * table)
    # Exclude the table, rim, interior wall and unrelated objects.
    depth = cfg.depth
    xy = xyz[:, :2]
    level = (xyz[:, 2] - table) / height
    keep = (
        (level > depth.height_bands[0])
        & (level < depth.height_bands[-1])
        & (np.abs(np.linalg.norm(xy - seed, axis=1) - radius) < depth.seed_wall_tolerance_m)
        & (np.sum((xy - seed) * (camera.position[:2] - xy), axis=1) > 0)
    )
    xy, level = xy[keep], level[keep]
    if len(xy) < depth.min_samples:
        raise ValueError("Insufficient D435i wall samples")
    center = _circle(xy, seed, radius)
    delta = xy - center
    residual = np.linalg.norm(delta, axis=1) - radius
    inward = np.sum(delta * (camera.position[:2] - xy), axis=1) > 0
    valid = (np.abs(residual) < depth.inlier_tolerance_m) & inward
    bands = np.histogram(level[valid], bins=depth.height_bands)[0]
    samples = int(valid.sum())
    fraction = float(valid.mean())
    if diagnostics is not None:
        diagnostics["wall_coverage"] = dict(
            candidates=len(valid), samples=samples, min_samples=depth.min_samples,
            inlier_fraction=fraction, min_inlier_fraction=depth.min_inlier_fraction,
            band_edges_mm=[1000 * (table + height * edge) for edge in depth.height_bands],
            samples_per_band=bands.tolist(), min_samples_per_band=depth.min_samples_per_band,
        )
    failures = []
    if samples < depth.min_samples:
        failures.append(f"{samples} valid points (minimum {depth.min_samples})")
    if fraction < depth.min_inlier_fraction:
        failures.append(f"{fraction:.1%} valid points (minimum {depth.min_inlier_fraction:.1%})")
    if bands.min() < depth.min_samples_per_band:
        failures.append(
            f"Valid points per band from bottom to top {bands.tolist()} "
            f"(minimum {depth.min_samples_per_band} each)"
        )
    if failures:
        details = ". ".join(failures)
        raise ValueError(f"Insufficient D435i side-wall coverage across heights. {details}.")
    # Front-facing angles relative to the viewing direction avoid the ±π seam.
    a = np.arctan2(*delta[valid].T[::-1])
    bearing = np.arctan2(*(camera.position[:2] - center)[::-1])
    angles = np.degrees(np.angle(np.exp(1j * (a - bearing))))
    arc, rms = _check_wall_fit(angles, residual[valid], diagnostics)
    return dict(xyz_m=[*center.tolist(), float(top)], samples=samples,
                residual_mm=rms, arc_deg=arc)
