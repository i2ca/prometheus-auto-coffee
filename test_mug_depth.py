"""Synthetic optical-depth fixtures for tabletop and cylinder fitting."""

import base64
import io
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mug_depth import (
    WallFitError, _check_wall_fit, _circle, depth_rim, estimate_support_plane, estimate_table, level_rim,
)
from real_camera import Frame
from real_projection import D435iCamera
from robot_limits import session_limits


def png(array):
    data = io.BytesIO()
    Image.fromarray(array).save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode()


@pytest.fixture
def cylinder():
    bench = SimpleNamespace(table_z_m=-0.01, mug_height_m=0.09, mug_diameter_m=0.08)
    center = np.array([0.31, -0.16])
    k = np.array([[446., 0, 324], [0, 448, 244], [0, 0, 1]])
    camera = D435iCamera(k, np.array([0.04, -0.05, 0.48]),
                         np.array([[0., -0.8, 0.6], [-1., 0., 0.], [0., -0.6, -0.8]]))
    # Intersect individual RGB rays with an upright cylinder using the nearer root.
    v, u = np.mgrid[:360, :640]
    rays = np.stack(((u - 324) / 446, (v - 184) / 448, np.ones_like(v)), axis=-1)
    rays = rays @ camera.rotation.T
    offset = camera.position[:2] - center
    a = np.sum(rays[..., :2] ** 2, axis=-1)
    b = rays[..., :2] @ offset
    discriminant = b ** 2 - a * (offset @ offset - 0.04 ** 2)
    z = (-b - np.sqrt(np.maximum(0., discriminant))) / a
    world_z = camera.position[2] + z * rays[..., 2]
    side = (discriminant >= 0) & (world_z > -0.01) & (world_z < 0.08)
    depth = np.where(side, np.rint(1000 * z), 0).astype(np.uint16)
    config = dict(zed=False, cabeca_realsense_como_zed=True, cabeca_realsense_enquadramento="largo")
    intr = dict(largura=640, altura=360, fx=446., fy=448., cx=324., cy=184.,
                distorcao=[0.] * 5, modelo="distortion.inverse_brown_conrady")
    frame = Frame(np.zeros((480, 640, 3), np.uint8), 1., 1., config=config,
                  intrinsics=intr, depth_png=png(depth))
    return frame, camera, bench, camera.project(center, 0.08), depth, world_z


def test_plane_before_and_after_mug_localization_uses_depth_and_imu(cylinder):
    frame, camera, bench, uv, depth, _ = cylinder
    # Fill the background with optical-axis distances to a horizontal plane.
    # Simulate a small discrepancy between the camera mount and IMU pitch.
    rows = np.arange(360)[:, None]
    ray_z = -0.6 * (rows - 184) / 448 - 0.8
    distance = (bench.table_z_m - camera.position[2]) / ray_z
    depth = np.where(depth, depth, np.rint(distance * 1000)).astype(np.uint16)
    frame = replace(frame, depth_png=png(depth))
    pitch = 0.035
    attitude = [0, pitch, 0]
    up = np.array([-np.sin(pitch), 0, np.cos(pitch)])
    offset = up @ camera.position + bench.table_z_m - camera.position[2]
    before = estimate_support_plane(frame, camera, attitude)
    surface = estimate_table(frame, camera, uv, bench.mug_height_m, attitude)
    for fit in (before, surface):
        assert fit["offset_m"] == pytest.approx(offset, abs=0.0001)
        assert fit["tilt_difference_deg"] == pytest.approx(np.degrees(pitch), abs=0.02)
    assert surface["z_m"] == pytest.approx(bench.table_z_m, abs=0.0001)
    rim, local_z = level_rim(surface, camera, uv, bench.mug_height_m)
    assert up @ rim == pytest.approx(offset + bench.mug_height_m, abs=0.0001)
    assert up @ [*rim[:2], local_z] == pytest.approx(offset, abs=0.0001)
    assert abs(local_z - surface["z_m"]) > 0.005


@pytest.mark.parametrize("attitude", [None, [0, 0], [0, np.nan, 0], [0, 0.3, 0]])
def test_no_plane_without_valid_imu(cylinder, attitude):
    frame, camera, bench, uv, *_ = cylinder
    with pytest.raises(ValueError, match="IMU|tilt"):
        estimate_support_plane(frame, camera, attitude)
    with pytest.raises(ValueError, match="IMU|tilt"):
        estimate_table(frame, camera, uv, bench.mug_height_m, attitude)


def test_depth_fit_with_padding_quantization_and_dropouts(cylinder):
    frame, camera, bench, uv, depth, _ = cylinder
    depth[::5] = 0
    depth[::11, ::3] = 1800
    diagnostics = {}
    result = depth_rim(replace(frame, depth_png=png(depth)), camera, bench, uv + [5., -3.],
                       diagnostics=diagnostics)
    np.testing.assert_allclose(result["xyz_m"], [0.31, -0.16, 0.08], atol=0.001)
    assert result["samples"] >= 48 and result["arc_deg"] >= 60
    assert result["residual_mm"] < 1
    fit = diagnostics["wall_fit"]
    assert fit["arc_deg"] == result["arc_deg"] and fit["residual_mm"] == result["residual_mm"]
    assert len(fit["samples_per_bin"]) == 18 and fit["failed_limits"] == []
    coverage = diagnostics["wall_coverage"]
    assert sum(coverage["samples_per_band"]) == result["samples"] == coverage["samples"]
    assert min(coverage["samples_per_band"]) >= coverage["min_samples_per_band"]
    json.dumps(diagnostics, allow_nan=False)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("changes", [
    {"min_arc_deg": 75.0},
    {"min_occupied_bins": 9},
    {"max_rms_mm": 1.0},
    {"min_arc_deg": 75.0, "min_occupied_bins": 9, "max_rms_mm": 1.0},
])
def test_wall_rejection_reports_all_and_only_failed_limits(changes):
    # Eight 10-degree sectors, each with exactly three inliers.
    angles = np.repeat(np.arange(-35., 36., 10.), 3)
    errors = np.full(len(angles), 0.0015)
    diagnostic = {}
    with session_limits({"depth": changes}), pytest.raises(WallFitError) as rejected:
        _check_wall_fit(angles, errors, diagnostic)
    fit = diagnostic["wall_fit"]
    assert fit == rejected.value.fit
    assert fit["failed_limits"] == [f"limits.depth.{key}" for key in changes]
    assert fit["arc_deg"] == 70 and fit["occupied_bins"] == 8
    assert fit["residual_mm"] == pytest.approx(1.5)
    assert sum(fit["samples_per_bin"]) == len(angles)
    for key in ("min_arc_deg", "min_occupied_bins", "max_rms_mm"):
        assert (f"limits.depth.{key}" in str(rejected.value)) == (key in changes)
    json.dumps(diagnostic, allow_nan=False)


def test_wall_thresholds_are_inclusive_and_rechecks_report_sparse_bins():
    angles = np.repeat(np.arange(-35., 36., 10.), 3)
    errors = np.full(len(angles), 0.002)
    with session_limits({"depth": {"min_arc_deg": 70.0, "min_occupied_bins": 8}}):
        assert _check_wall_fit(angles, errors, None) == pytest.approx((70, 2))
    with session_limits({"depth": {"min_samples_per_bin": 4}}), pytest.raises(WallFitError) as issue:
        _check_wall_fit(angles, errors, None)
    assert "0/18 occupied sectors" in str(issue.value)
    assert "limits.depth.min_samples_per_bin = 4" in str(issue.value)


@pytest.mark.parametrize("problem", ["missing", "invalid", "8bit", "padded", "empty", "band", "arc"])
def test_reject_invalid_depth_or_sparse_walls(cylinder, problem):
    frame, camera, bench, uv, depth, height = cylinder
    payload = {
        "missing": None,
        "invalid": "??",
        "8bit": png(depth.astype(np.uint8)),
        "padded": png(np.pad(depth, ((60, 60), (0, 0)))),
        "empty": png(np.zeros_like(depth)),
        "band": png(np.where(np.abs(height - 0.035) < 0.009, depth, 0)),
        "arc": png(np.where(np.abs(np.arange(640) - uv[0]) < 5, depth, 0)),
    }[problem]
    diagnostics = {}
    with pytest.raises(ValueError) as error:
        depth_rim(replace(frame, depth_png=payload), camera, bench, uv, diagnostics=diagnostics)
    if problem == "band":
        coverage = diagnostics["wall_coverage"]
        low, middle, high = coverage["samples_per_band"]
        assert low == high == 0 and middle >= coverage["min_samples"]
        assert "bottom to top" in str(error.value)
        json.dumps(diagnostics, allow_nan=False)


def test_reject_bad_target_or_calibration(cylinder):
    frame, camera, bench, uv, *_ = cylinder
    for point in ([320, 30], uv + [150, 0]):
        with pytest.raises(ValueError):
            depth_rim(frame, camera, bench, point)
    with pytest.raises(ValueError):
        depth_rim(frame, replace(camera, nominal_mount=True), bench, uv)


def test_reject_competing_centers():
    angle = np.linspace(-1.2, 1.2, 250)
    wall = 0.04 * np.column_stack((np.cos(angle), np.sin(angle)))
    both = np.vstack([wall + [0, 0.014], wall - [0, 0.014]])
    with pytest.raises(ValueError, match="Ambiguous"):
        _circle(both, np.zeros(2), 0.04)
