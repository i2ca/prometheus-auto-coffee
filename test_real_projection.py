"""Synthetic ZED geometry tests. No camera, model calls or robot connection."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real_projection import load_camera


@pytest.fixture
def inputs(tmp_path):
    frame = SimpleNamespace(
        rgb=np.zeros((480, 640, 3), np.uint8),
        key="head_stereo_left",
        config=dict(
            zed=True,
            zed_modo="vga",
            zed_enquadramento="largo",
            zed_invertida=True,
            cabeca_realsense_como_zed=False,
        ),
    )
    # An optical frame looking down and forward from a synthetic mount.
    optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    r_ct = (Rotation.from_euler("y", 0.86).as_matrix() @ optical).T
    cfg = dict(
        largura=640,
        altura=480,
        focal_px=336.0,
        cx=327.5,
        cy=249.0,
        R_camera_tronco=r_ct.tolist(),
        t_camera_tronco=(-r_ct @ [0.06, 0.03, 0.42]).tolist(),
        distorcao=[-0.17, 0.025, 0.001, -0.002, 0.003],
    )
    path = tmp_path / "servo_camera.json"
    path.write_text(json.dumps(cfg))
    q = np.zeros(43)
    q[12:15] = [0.16, -0.08, 0.04]
    return path, q, frame


def test_distorted_round_trip_and_measured_waist(inputs):
    path, q, frame = inputs
    cam = load_camera(path, q, frame)
    cfg = json.loads(path.read_text())
    # Independent forward chain from WLA's g1_body29_hand14.urdf.
    yaw, roll, pitch = [
        Rotation.from_euler(axis, angle).as_matrix() for axis, angle in zip("zxy", q[12:15])
    ]
    pelvis_to_camera = cfg["R_camera_tronco"] @ (yaw @ roll @ pitch).T
    offset = cfg["t_camera_tronco"] - pelvis_to_camera @ yaw @ [-0.0039635, 0, 0.044]
    pts = np.array([[0.33, -0.19], [0.36, -0.10], [0.30, -0.27], [0.38, 0.08]])
    z = 0.078
    uv, _ = cv2.projectPoints(
        np.column_stack((pts, np.full(4, z))),
        cv2.Rodrigues(pelvis_to_camera)[0],
        offset,
        np.array([[336, 0, 327.5], [0, 336, 249], [0, 0, 1]]),
        np.array(cfg["distorcao"]),
    )
    np.testing.assert_allclose(cam.project(pts.reshape(2, 2, 2), z), uv.reshape(2, 2, 2))
    for target, pixel in zip(pts, uv[:, 0]):
        np.testing.assert_allclose(cam.unproject(pixel, z), target, atol=1e-8)


@pytest.mark.parametrize(
    "change",
    [
        {"zed": False},
        {"zed_invertida": False},
        {"zed_modo": "hd"},
        {"zed_enquadramento": "4x3"},
        {"cabeca_realsense_como_zed": True},
    ],
)
def test_refuse_mismatched_camera(inputs, change):
    path, q, frame = inputs
    frame.config.update(change)
    with pytest.raises(ValueError, match="ZED"):
        load_camera(path, q, frame)


def test_no_fallback_to_sim_camera(inputs):
    path, q, frame = inputs
    frame.key = "head_stereo_right"
    with pytest.raises(ValueError, match="head_stereo_left"):
        load_camera(path, q, frame)
    frame.key = "head_stereo_left"
    with pytest.raises(ValueError, match="calibration"):
        load_camera(path.with_name("absent.json"), q, frame)
    q[12] = np.nan
    with pytest.raises(ValueError, match="waist"):
        load_camera(path, q, frame)


@pytest.mark.parametrize(
    "changes",
    [
        {"distorcao": []},
        {"largura": 672},
        {"R_camera_tronco": np.diag([1, 1, -1]).tolist()},
        {"t_camera_tronco": [20, 10, 400]},
        {"cx": float("nan")},
        {"focal_px": 0},
    ],
)
def test_refuse_bad_calibration(inputs, changes):
    path, q, frame = inputs
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))
    with pytest.raises(ValueError, match="calibration"):
        load_camera(path, q, frame)


def test_refuse_padding_and_behind_camera(inputs):
    cam = load_camera(*inputs)
    for uv in ((-1, 100), (190, 60), (301, 419)):
        with pytest.raises(ValueError, match="active ZED"):
            cam.unproject(uv, 0)
    with pytest.raises(ValueError, match="forward"):
        cam.unproject([320, 200], 1.5)
