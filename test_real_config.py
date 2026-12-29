"""Offline execution requires the same validated bench and camera on both ports."""

import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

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


def _commissioned_profile():
    return {
        "schema": "prometheus-station-io/1",
        "robot_host": "192.168.123.164",
        "head_serial": "327122071538",
        "passive_joint": 20,
        "left_dex3_hold_verified": True,
        "bench_instruments_verified": True,
        "sequence_validated_on_hardware": True,
        "source": {"station_id": "fixture", "endpoint": "ipc:///tmp/fixture-test"},
    }


@pytest.mark.parametrize("change", [
    {"left_dex3_hold_verified": 1},
    {"bench_instruments_verified": False},
    {"sequence_validated_on_hardware": False},
    {"head_serial": "synthetic"},
    {"robot_host": "127.0.0.1"},
    {"passive_joint": 19},
    {"source": {}},
    {"missing_support_is_ok": True},
])
def test_unverified_instruments_cannot_enable_a_sequence(profiles, change):
    (profiles / "bench-io.json").write_text(json.dumps(_commissioned_profile() | change))
    options = DEFAULTS | {"real_robot": True}
    with pytest.raises(ValueError):
        robot_io.settings(options, execute=True, needs_sequence=True)
    assert robot_io.settings(options, execute=True, needs_sequence=False).instrument_source is None
    assert robot_io.settings(options, execute=False, needs_sequence=True).instrument_source is None


@pytest.mark.parametrize("installed", [False, True])
def test_physical_acquisition_keeps_review_and_needs_fresh_instruments(
    profiles, frame, monkeypatch, installed
):
    import real_bench
    from task_machine import TASKS
    from workflow import Workflow

    if installed:
        (profiles / "bench-io.json").write_text(json.dumps(_commissioned_profile()))
    options = DEFAULTS | {"real_robot": True}
    args = robot_io.settings(options, execute=True, needs_sequence=True)
    source = object()
    receiver = Mock(return_value=nullcontext(source))
    body = SimpleNamespace(bench_ready=False, left_hand=lambda: np.zeros(7))
    bridge = Mock(return_value=nullcontext(body))
    monkeypatch.setattr(real_bench, "BenchReceiver", receiver)
    monkeypatch.setattr(robot_io, "Bridge", bridge)
    monkeypatch.setattr(robot_io, "RealCamera", lambda host: nullcontext(None))
    with robot_io.open_robot(args) as robot:
        app = Workflow(robot, robot_io.controller_settings(args), profiles, TASKS[:2])
        assert app.review_enabled
        assert robot.diagnostics()["left_rad"] == [0.] * 7
        if installed:
            receiver.assert_called_once_with(_commissioned_profile()["source"])
            assert robot.bench_port is body and bridge.call_args.kwargs["bench"] is source
            assert "fresh bench instruments" in robot.planning_issues(frame, True)[0]
            body.bench_ready = True
            assert not robot.planning_issues(frame, True)
            assert robot.diagnostics()["bench_status"] == "Live"
        else:
            receiver.assert_not_called()
            assert robot.bench_port is None and bridge.call_args.kwargs["bench"] is None
            assert not robot.planning_issues(frame, True)
            assert "Further motion is blocked" in app.info["sequence_notice"]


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
