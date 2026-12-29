"""Synthetic WLA geometry tests. No camera, model calls or robot connection."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real_projection import d435i_template, load_camera, load_d435i, read_d435i, read_zed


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
        {"focal_px": float("inf")},
        {"sensor": "D435i"},
    ],
)
def test_refuse_bad_calibration(inputs, changes):
    path, q, frame = inputs
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))
    with pytest.raises(ValueError, match="calibration"):
        read_zed(path)
    with pytest.raises(ValueError, match="calibration"):
        load_camera(path, q, frame)


def test_refuse_padding_and_behind_camera(inputs):
    cam = load_camera(*inputs)
    for uv in ((-1, 100), (190, 60), (301, 419)):
        with pytest.raises(ValueError, match="active ZED"):
            cam.unproject(uv, 0)
    with pytest.raises(ValueError, match="forward"):
        cam.unproject([320, 200], 1.5)


@pytest.fixture
def d435i(inputs):
    path, q, frame = inputs
    frame.config.update(
        zed=False, cabeca_realsense_como_zed=True, cabeca_realsense_enquadramento="largo"
    )
    frame.intrinsics = dict(
        largura=640, altura=360, fx=414.0, fy=416.0, cx=319.0, cy=182.5,
        distorcao=[0.0] * 5, modelo="distortion.inverse_brown_conrady",
    )
    # Use the synthetic mount above with independent RealSense optics.
    mount = json.loads(path.read_text())
    cfg = dict(
        sensor="D435i",
        intrinsics=frame.intrinsics,
        R_camera_tronco=mount["R_camera_tronco"],
        t_camera_tronco=mount["t_camera_tronco"],
    )
    path = path.with_name("d435i.json")
    path.write_text(json.dumps(cfg))
    return path, q, frame


def test_d435i_projection_and_waist(d435i):
    path, q, frame = d435i
    cam = load_d435i(path, q, frame)
    np.testing.assert_array_equal(cam.K, [[414, 0, 319], [0, 416, 242.5], [0, 0, 1]])
    yaw, roll, pitch = [
        Rotation.from_euler(axis, angle).as_matrix() for axis, angle in zip("zxy", q[12:15])
    ]
    expected = yaw @ [-0.0039635, 0, 0.044] + yaw @ roll @ pitch @ [0.06, 0.03, 0.42]
    np.testing.assert_allclose(cam.position, expected)
    for uv in ([310, 60], [405, 419], [320, 237]):
        np.testing.assert_allclose(cam.project(cam.unproject(uv, 0), 0), uv)
    for uv in ([310, 59], [405, 420], [640, 223], [-1, 213]):
        with pytest.raises(ValueError, match="active D435i"):
            cam.unproject(uv, 0)
    with pytest.raises(ValueError, match="ZED"):
        load_camera(path, q, frame)
    q[14] = np.nan
    with pytest.raises(ValueError, match="waist"):
        load_d435i(path, q, frame)


def test_d435i_template_requires_measured_mount(d435i):
    path, q, frame = d435i
    template = d435i_template(frame)
    assert template == dict(
        sensor="D435i", intrinsics=frame.intrinsics, R_camera_tronco=None, t_camera_tronco=None
    )
    path.write_text(json.dumps(template))
    with pytest.raises(ValueError, match="Missing D435i camera-to-torso calibration"):
        load_d435i(path, q, frame)
    frame.intrinsics["fx"] += 1
    with pytest.raises(ValueError, match="match live intrinsics"):
        read_d435i(path, frame)


@pytest.mark.parametrize(
    "change",
    [
        {"zed": True},
        {"cabeca_realsense_como_zed": False},
        {"cabeca_realsense_enquadramento": "escala"},
    ],
)
def test_d435i_rejects_unsupported_profile(d435i, change):
    path, _, frame = d435i
    frame.config.update(change)
    with pytest.raises(ValueError, match="D435i"):
        read_d435i(path, frame)


@pytest.mark.parametrize(
    "change",
    [
        {"fx": 0}, {"fy": -1}, {"cx": 640}, {"cy": 360}, {"cy": float("nan")},
        {"modelo": "other"}, {"distorcao": []}, {"distorcao": [0, 0, 0, 0, 0.01]},
        {"altura": 480}, {"largura": 1280},
    ],
)
def test_d435i_template_rejects_bad_intrinsics(d435i, change):
    _, _, frame = d435i
    frame.intrinsics.update(change)
    with pytest.raises(ValueError, match="intrinsics"):
        d435i_template(frame)


@pytest.mark.parametrize(
    "change",
    [
        {"sensor": "ZED"},
        {"intrinsics": None},
        {"R_camera_tronco": np.diag([1, 1, -1]).tolist()},
        {"R_camera_tronco": np.diag([1, 2, 0.5]).tolist()},
        {"t_camera_tronco": [0, 0, 0]},
        {"t_camera_tronco": [60, 30, 420]},
    ],
)
def test_d435i_preflight_rejects_invalid_calibration(d435i, change):
    path, _, frame = d435i
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError, match="D435i"):
        read_d435i(path, frame)
