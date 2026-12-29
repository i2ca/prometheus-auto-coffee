"""Offline execution requires the same validated bench and camera on both ports."""

import json
from dataclasses import replace

import numpy as np
import pytest

import real_config
import robot_io
import sim_camera
from cli_config import DEFAULTS
from robot_signals import Frame
from sim_body import BENCH


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(real_config, "LOCAL_CONFIG", tmp_path)
    bench = {k: getattr(BENCH, k) for k in real_config.BENCH_FIELDS}
    hand = dict(bench, hand="right Dex3", passive_joint=20, validated_for_lifting=True)
    camera = dict(
        sim_camera.CALIBRATION,
        serial="327122071538",
        mount_source="operator_calibration",
    )
    for name, profile in (("bench", bench), ("dex3-contact", hand), ("head-d435i", camera)):
        (tmp_path / f"{name}.json").write_text(json.dumps(profile))
    return tmp_path


@pytest.fixture
def frame():
    return Frame(
        rgb=np.zeros((480, 640, 3), np.uint8),
        timestamp=1,
        received=1,
        config=dict(zed=False, cabeca_realsense_como_zed=True, cabeca_realsense_enquadramento="largo"),
        intrinsics=sim_camera.CALIBRATION["intrinsics"].copy(),
        depth_png="depth",
    )


@pytest.mark.parametrize("physical", [True, False])
def test_same_feedback_checks_before_execution(profiles, frame, physical):
    options = DEFAULTS | {"real_robot": physical}
    args = robot_io.settings(options, execute=True)
    adapter = robot_io.PrometheusIO if physical else robot_io.MuJoCoIO
    device = adapter(None, None, args)
    assert args.bench == BENCH
    assert not device.planning_issues(frame, True)
    assert device.planning_issues(frame, False) == ["Missing v3 telemetry"]
    assert "raw depth" in device.planning_issues(replace(frame, depth_png=None), True)[0]
    wrong = replace(frame, intrinsics=dict(frame.intrinsics, fx=1000.0))
    assert "intrinsics" in device.planning_issues(wrong, True)[0]
    with pytest.raises(ValueError, match="intrinsics"):
        device.projector(np.zeros(43), wrong)
    wrong = replace(frame, intrinsics=dict(frame.intrinsics, serial="another-camera"))
    assert "serial" in device.planning_issues(wrong, True)[0]
    with pytest.raises(ValueError, match="serial"):
        device.projector(np.zeros(43), wrong)
    q = np.zeros(43)
    q[13] = 0.01
    expected = sim_camera.projector(q, frame)
    measured = device.projector(q, frame)
    np.testing.assert_array_equal(expected.K, measured.K)
    np.testing.assert_array_equal(expected.rotation, measured.rotation)
    np.testing.assert_array_equal(expected.position, measured.position)
    assert not measured.nominal_mount


@pytest.mark.parametrize(
    "override",
    [
        dict(mount_source="urdf"),
        dict(serial="synthetic"),
        dict(sensor="ZED"),
        dict(depth_aligned_to_color=False),
        dict(depth_scale_m=0.1),
    ],
)
def test_measured_profile_required_for_execution(profiles, override):
    path = profiles / "head-d435i.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | override))
    with pytest.raises(ValueError, match="D435i profile"):
        robot_io.settings(DEFAULTS | {"real_robot": True}, execute=True)
    with pytest.raises(ValueError, match="D435i profile"):
        robot_io.settings(DEFAULTS | {"real_robot": True, "enable-poses": True}, execute=False)


def test_pose_only_does_not_require_finger_approval(profiles):
    (profiles / "dex3-contact.json").unlink()
    args = robot_io.settings(DEFAULTS | {"real_robot": True, "enable-poses": True}, execute=False)
    assert args.bench == BENCH and args.enable_poses and not args.execute


def test_no_fallback_to_zed_for_supervised_motion(profiles, frame):
    options = DEFAULTS | {"real_robot": True}
    args = robot_io.settings(options, execute=True)
    zed = replace(frame, config={"zed": True})
    assert "D435i" in real_config.planning_issues(args, zed, True)[0]
    with pytest.raises(ValueError, match="D435i"):
        real_config.projector(args, np.zeros(43), zed)


def test_read_only_profiles_remain_available_without_lift_confirmation(profiles, frame):
    (profiles / "dex3-contact.json").unlink()
    config = {
        "real_robot": True,
        "calibration": str(profiles / "head-d435i.json"),
        "bench": str(profiles / "bench.json"),
        "scene": {"cup": [0.3, -0.2], "filter-xy": [0.3, 0.0], "kettle": [0.3, 0.2]},
    }
    args = robot_io.settings(DEFAULTS | config, execute=False)
    assert args.cup is args.filter_xy is args.kettle is None
    assert args.bench == BENCH
    assert not real_config.planning_issues(args, frame, True)
    with pytest.raises(FileNotFoundError, match="dex3-contact"):
        robot_io.settings(DEFAULTS | {"real_robot": True}, execute=True)
