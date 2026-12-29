"""Synthetic optical-depth fixtures for the read-only cylinder diagnostic."""

import base64
import io
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mug_depth import _circle, depth_rim
from real_camera import Frame
from real_projection import D435iCamera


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


def test_depth_fit_with_padding_quantization_and_dropouts(cylinder):
    frame, camera, bench, uv, depth, _ = cylinder
    depth[::5] = 0
    depth[::11, ::3] = 1800
    result = depth_rim(replace(frame, depth_png=png(depth)), camera, bench, uv + [5., -3.])
    np.testing.assert_allclose(result["xyz_m"], [0.31, -0.16, 0.08], atol=0.001)
    assert result["samples"] >= 48 and result["arc_deg"] >= 60
    assert result["residual_mm"] < 1
    json.dumps(result, allow_nan=False)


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
    with pytest.raises(ValueError):
        depth_rim(replace(frame, depth_png=payload), camera, bench, uv)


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
