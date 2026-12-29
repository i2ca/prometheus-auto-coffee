"""Offline station setup with synthetic calibration and a mock camera."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import setup_station as setup
from real_config import planning_issues, projector
from real_projection import d435i_template, load_d435i


@pytest.fixture
def local(monkeypatch, tmp_path):
    folder = tmp_path / "config/local"
    monkeypatch.setattr(setup, "LOCAL_CONFIG", folder)
    monkeypatch.setattr(setup, "RealCamera", MagicMock())
    return folder


def test_default_is_private_offline_and_idempotent(local):
    setup.main([])
    bench = local / "bench.json"
    assert list(local.iterdir()) == [bench]
    values = json.loads(bench.read_text())
    assert values == json.loads(setup.BENCH_TEMPLATE.read_text())
    assert list(values.values()) == [None] * 4
    assert local.stat().st_mode & 0o777 == 0o700
    assert bench.stat().st_mode & 0o777 == 0o600
    bench.write_text("work in progress")
    setup.main([])
    assert bench.read_text() == "work in progress"
    setup.RealCamera.assert_not_called()


def test_import_measured_files_and_protect_existing_data(tmp_path, local):
    bench = tmp_path / "measured.json"
    values = dict(table_z_m=-0.04, mug_height_m=0.089, mug_diameter_m=0.08, contact_kpa=3)
    bench.write_text(json.dumps(values))
    zed = tmp_path / "servo_camera.json"
    calibration = dict(
        largura=640,
        altura=480,
        focal_px=336,
        cx=324,
        cy=248,
        distorcao=[-0.17, 0.025, 0.001, -0.002, 0.003],
        R_camera_tronco=np.eye(3).tolist(),
        t_camera_tronco=[0.02, 0.03, -0.40],
        origem="synthetic test",
    )
    zed.write_text(json.dumps(calibration))
    setup.main(["--bench", str(bench), "--zed", str(zed)])
    assert json.loads((local / "head-zed.json").read_text()) == calibration
    assert json.loads((local / "bench.json").read_text()) == values
    bench.write_text(json.dumps(values | {"contact_kpa": 0}))
    with pytest.raises(SystemExit):
        setup.main(["--bench", str(bench), "--replace"])
    assert json.loads((local / "bench.json").read_text()) == values
    zed.write_text(json.dumps(calibration | {"R_camera_tronco": None}))
    with pytest.raises(SystemExit):
        setup.main(["--zed", str(zed), "--replace"])
    assert json.loads((local / "head-zed.json").read_text()) == calibration
    setup.RealCamera.assert_not_called()


def test_read_d435i_saves_only_intrinsics_and_cannot_erase_mount_by_default(local):
    info = dict(
        largura=640,
        altura=360,
        fx=425,
        fy=424,
        cx=321,
        cy=179,
        modelo="distortion.inverse_brown_conrady",
        distorcao=[0] * 5,
    )
    frame = SimpleNamespace(
        rgb=np.zeros((480, 640, 3), np.uint8),
        key="head_stereo_left",
        config=dict(
            zed=False, cabeca_realsense_como_zed=True, cabeca_realsense_enquadramento="largo"
        ),
        intrinsics=info,
    )
    camera = setup.RealCamera.return_value.__enter__.return_value
    camera.wait.return_value = frame
    setup.main(["--read-d435i"])
    setup.RealCamera.assert_called_once_with("192.168.123.164")
    camera.wait.assert_called_once_with()
    path = local / "head-d435i.json"
    assert set(local.iterdir()) == {path, local / "bench.json"}
    assert json.loads(path.read_text()) == dict(
        sensor="D435i", intrinsics=info, R_camera_tronco=None, t_camera_tronco=None
    )
    path.write_text("measured mount")
    with pytest.raises(SystemExit):
        setup.main(["--read-d435i"])
    assert path.read_text() == "measured mount"
    camera.wait.assert_called_once_with()
    (local / "bench.json").write_text("keep")
    setup.main(["--read-d435i", "--robot-host", "192.0.2.17", "--replace"])
    setup.RealCamera.assert_called_with("192.0.2.17")
    assert json.loads(path.read_text())["R_camera_tronco"] is None
    assert (local / "bench.json").read_text() == "keep"


def test_failed_capture_preserves_calibration(local):
    local.mkdir(parents=True)
    path = local / "head-d435i.json"
    path.write_text("measured mount")
    receiver = setup.RealCamera.return_value
    receiver.__enter__.return_value.wait.side_effect = RuntimeError("Stale frame")
    with pytest.raises(SystemExit):
        setup.main(["--read-d435i", "--replace"])
    receiver.__exit__.assert_called_once()
    assert path.read_text() == "measured mount"


@pytest.mark.parametrize("args", [["--replace"], ["--read-d435i", "--robot-host", "0.0.0.0"]])
def test_invalid_options_fail_before_connecting(local, args):
    with pytest.raises(SystemExit):
        setup.main(args)
    assert not local.exists()
    setup.RealCamera.assert_not_called()


@pytest.fixture
def head_mount(tmp_path, local):
    local.mkdir(parents=True)
    frame = SimpleNamespace(
        sensor="D435i",
        rgb=np.zeros((480, 640, 3), np.uint8),
        key="head_stereo_left",
        config=dict(
            zed=False, cabeca_realsense_como_zed=True, cabeca_realsense_enquadramento="largo"
        ),
        intrinsics=dict(
            largura=640, altura=360, fx=425, fy=424, cx=320, cy=180,
            distorcao=[0] * 5, modelo="distortion.inverse_brown_conrady",
        ),
    )
    profile = local / "head-d435i.json"
    profile.write_text(json.dumps(d435i_template(frame)))
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        '<robot name="g1"><joint name="d435_joint" type="fixed">'
        '<parent link="torso_link"/><child link="d435_link"/>'
        '<origin xyz="0.06 0.015 0.42" rpy="0 0.8 0"/></joint></robot>'
    )
    return frame, profile, urdf


def test_import_nominal_d435i_mount_offline(head_mount):
    frame, profile, urdf = head_mount
    flags = ["--d435i-urdf", str(urdf)]
    with pytest.raises(SystemExit):
        setup.main(flags)
    setup.main([*flags, "--replace"])
    setup.RealCamera.assert_not_called()
    data = json.loads(profile.read_text())
    assert data["intrinsics"] == frame.intrinsics
    assert data["mount_reference"] == "robot.urdf#d435_joint"
    args = SimpleNamespace(calibration=profile, execute=False, bench=object())
    assert planning_issues(args, frame, telemetry=True) == []
    assert planning_issues(args, frame, telemetry=False) == ["Missing v3 telemetry"]
    q = np.zeros(43)
    cam = projector(args, q, frame)
    assert cam.nominal_mount
    np.testing.assert_allclose(cam.position, [0.06 - 0.0039635, 0.015, 0.42 + 0.044])
    np.testing.assert_allclose(cam.rotation[:, 0], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(cam.rotation[:, 2], [np.cos(0.8), 0, -np.sin(0.8)])
    z = 0.07
    x = cam.position[0] + (cam.position[2] - z) / np.tan(0.8)
    np.testing.assert_allclose(cam.unproject([320, 240], z), [x, 0.015])
    args.execute = True
    assert "raw depth" in planning_issues(args, frame, telemetry=True)[0]
    frame.depth_png = "available"
    assert "measured camera mount" in planning_issues(args, frame, telemetry=True)[0]
    with pytest.raises(ValueError, match="measured camera mount"):
        projector(args, q, frame)
    frame.intrinsics["cx"] += 1
    with pytest.raises(ValueError, match="match live intrinsics"):
        load_d435i(profile, q, frame)


@pytest.mark.parametrize("old,new", [
    ("fixed", "revolute"), ("torso_link", "head_link"), ("d435_link", "wrist"),
    ("d435_joint", "head_joint"), ("0 0.8 0", "0 nan 0"), ("0 0.8 0", "0 0"),
    ("0.06 0.015 0.42", "60 15 420"), ("</robot>", ""),
])
def test_bad_urdf_keeps_saved_profile(head_mount, old, new):
    _, profile, urdf = head_mount
    previous = profile.read_bytes()
    urdf.write_text(urdf.read_text().replace(old, new))
    with pytest.raises(SystemExit):
        setup.main(["--d435i-urdf", str(urdf), "--replace"])
    assert profile.read_bytes() == previous
    setup.RealCamera.assert_not_called()
