"""Profile propagation through the station and its workers, entirely offline."""

import json
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import head_vision
import launcher
import pickup_primitives
import real
import real_config
import real_motion
import robot_io
import workflow
from cli_config import DEFAULT_FILE, DEFAULTS, load
from real_thermal import Temperatures
from robot_limits import limits, session_limits
from robot_signals import bounded_gravity, bounded_targets


def test_shipped_limits_cover_every_setting():
    # Check the file itself, since profiles may omit groups and individual fields.
    assert yaml.safe_load(DEFAULT_FILE.read_text())["limits"] == DEFAULTS["limits"]


@pytest.mark.parametrize(
    "fragment",
    [
        "posture: {waist_rad: true}",
        "posture: {base_tilt_rad: .nan}",
        "posture: {initial_right_rad: [0.1]}",
        "workspace: {table_z_m: [0.02, -0.1]}",
        "contact: {baseline_samples: 3.5}",
        "vision: {max_observations: 0}",
        "motion: {hand_speed_rad_s: 0}",
        "motion: {pose_seconds: [0, 1.0]}",
        "motor: {handle_closure_fraction: 1.01}",
        "motor: {gravity_nm: [10, 10, 10, .inf, 3, 3, 3]}",
        "thermal: {winding_limit: 75}",
        "telemetry: {camera_age_s: 0}",
        "unknown: {}",
        "depth: null",
        "station: {height_agreement_mm: 1, height_agreement_mm: 2}",
    ],
)
def test_invalid_limits_fail_at_load(tmp_path, fragment):
    profile = tmp_path / "bad.yaml"
    profile.write_text("limits:\n  " + fragment + "\n")
    with pytest.raises(ValueError, match=r"limits|duplicate key"):
        load(profile)


@pytest.mark.parametrize(
    "args", [["--sim"], ["--real_robot"], ["--real_robot", "--only-task", "1"]]
)
def test_limits_reach_setup_and_console_without_leaking(tmp_path, monkeypatch, args):
    profile = tmp_path / "station.yaml"
    profile.write_text("""limits:
  posture:
    base_tilt_rad: 0.04
  station:
    height_agreement_mm: 2
    measured_height_mm: [-100, 100]
  vision:
    max_observations: 2
  console:
    state_age_ms: 450
""")
    observed = []

    def configure(args):
        observed.append(limits.posture.base_tilt_rad)
        assert limits.posture.waist_rad == 0.055

    def run(options, selected):
        args = robot_io.settings(options, execute=False)
        worker = Thread(target=lambda: observed.append(limits.posture.base_tilt_rad))
        worker.start()
        worker.join()
        robot = SimpleNamespace(
            backend=args.backend, label="test", camera=None, body=None, presets=None
        )
        station = real.Station(robot, robot_io.controller_settings(args), tmp_path)
        ui = station.info["control_limits"]
        assert ui["max_observations"] == 2 and ui["state_age_ms"] == 450
        assert ui["measured_height_mm"] == (-100, 100)
        assert ui["height_agreement_mm"] == 2
        real.check_height({"table_offset_mm": 58}, 60)
        with pytest.raises(RuntimeError, match="within 2 mm"):
            real.check_height({"table_offset_mm": 58}, 61)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(robot_io, "configure_robot", configure)
    monkeypatch.setattr(workflow, "run", run)
    launcher.main([*args, "--config", str(profile)])
    assert observed[:2] == [0.04, 0.04]
    assert limits.posture.base_tilt_rad == 0.075


def test_handle_range_is_specific_to_the_narrow_grip():
    angles = np.zeros(7)
    curled = np.array([0, -0.62, -1.74, 1.55, 1.73, 1.56, 1.74])
    args = (angles, curled, angles, curled, curled, 0.02)
    with pytest.raises(RuntimeError, match="mug grip"):
        bounded_targets(*args)
    np.testing.assert_array_equal(bounded_targets(*args, handle=True)[1], curled)
    with session_limits({"motor": {"handle_closure_fraction": 0.9}}):
        with pytest.raises(RuntimeError, match="handle grip"):
            bounded_targets(*args, handle=True)


def test_overrides_apply_to_measurements_and_targets():
    state = SimpleNamespace(q=np.zeros(43), dq=np.zeros(43), rpy=np.array([0.05, 0, 0]))
    frame = np.zeros((8, 8, 3), np.uint8)
    reply = {"mug": dict(visible=True, confidence=80, u=4, v=2)}
    setup = {
        "posture": {"base_tilt_rad": 0.045},
        "motion": {"pose_seconds": [0.95, 1.02]},
        "vision": {"min_confidence": 85},
        "motor": {"arm_speed_rad_s": 0.12, "gravity_nm": [2] * 7},
        "thermal": {"casing_limit_c": 65},
    }
    temperatures = Temperatures(np.full((17, 2), 66.0), expires=10)
    averages = np.full(17, 66.0)
    with session_limits(setup):
        assert "base tilt" in real_motion.start_pose_issues(state, shadow=True)[0]
        assert pickup_primitives.limits(0.07)["pose_seconds_range"] == [0.95, 1.02]
        with pytest.raises(ValueError, match="uncertain"):
            head_vision.pixel(frame, "mug", reply)
        zero = np.zeros(7)
        target, _ = bounded_targets(np.full(7, 0.1), zero, zero, zero, zero, 0.01)
        np.testing.assert_allclose(target, 0.12 * 0.01)
        gravity = bounded_gravity(np.full(14, 5.0))
        assert gravity.max() == 2 and gravity[5] == 0
        assert "65" in temperatures.block(averages, 0)
    assert not temperatures.block(averages, 0)
    assert head_vision.pixel(frame, "mug", reply)[1] == 0.8


def test_contact_setting_cannot_replace_signed_off_local_measurements(tmp_path, monkeypatch):
    monkeypatch.setattr(real_config, "LOCAL_CONFIG", tmp_path)
    bench = dict(table_z_m=0.058, mug_height_m=0.083, mug_diameter_m=0.07, contact_kpa=2.1)
    hand = dict(bench, hand="right Dex3", passive_joint=20, validated_for_lifting=True)
    camera = dict(
        sensor="D435i",
        serial="327122071538",
        mount_source="operator_calibration",
        depth_aligned_to_color=True,
        depth_scale_m=0.001,
    )
    for name, data in [("bench", bench), ("dex3-contact", hand), ("head-d435i", camera)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="confirmation"):
        real_config.trial_bench()
    with session_limits({"contact": {"validated_kpa": 2.1}}):
        assert real_config.trial_bench().contact_kpa == 2.1
        (tmp_path / "dex3-contact.json").write_text(
            json.dumps(dict(hand, validated_for_lifting=False))
        )
        with pytest.raises(ValueError, match="confirmation"):
            real_config.trial_bench()
