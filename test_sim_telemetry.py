"""Exercise the simulated bridge offline, including sensor and stop-channel faults."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import numpy as np
import pytest

from engine import HAND, OPEN
from real_motion import RIGHT
from robot_limits import limits, session_limits
from sim_body import SimBody
from sim_telemetry import MOTORS, MotorHeat


class Clock:
    """Accelerate only the actuator clock. Sensor receipt times stay local."""

    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_independent_winding_and_casing_energy():
    model = MotorHeat()
    zeros = np.zeros(len(MOTORS))
    torque = zeros.copy()
    velocity = zeros.copy()
    torque[10:13] = [5, 5, -5]
    velocity[11:13] = [2, 2]
    model.advance(5, torque, velocity)
    case, winding = model.pairs[10]
    assert model.ambient_c < case < winding < model.pairs[11, 1]
    np.testing.assert_allclose(model.pairs[11], model.pairs[12])
    np.testing.assert_allclose(model.pairs[:10], model.ambient_c)
    model.advance(1, zeros, zeros)
    assert case < model.pairs[10, 0] < model.pairs[10, 1] < winding
    model.advance(10_000, zeros, zeros)
    np.testing.assert_allclose(model.pairs, model.ambient_c)


def next_sample(body):
    """Wait for the independent physics worker without requesting a command."""
    with body._samples:
        stamp = body.sensors.stamps["hand"]
        assert body._samples.wait_for(lambda: body.sensors.stamps["hand"] > stamp, timeout=1)
        return body.telemetry()


def test_measurements_continue_before_arm_and_after_positive_stop():
    with SimBody(writable=True) as body:
        first = body.read()
        assert first.thermal.pairs.shape == (17, 2)
        assert first.temperature == pytest.approx(first.thermal.pairs.mean(axis=1).max())
        assert 0 <= monotonic() - first.hand_time < limits.telemetry.hand_age_s
        second = next_sample(body)
        assert second.hand_time > first.hand_time
        assert second.temperature > first.temperature
        with body._samples:
            assert body._samples.wait_for(
                lambda: body.sensors.panel is not first.thermal, timeout=1
            )
            assert body.read().thermal.pairs[10, 1] > first.thermal.pairs[10, 1]
        # Passive left wrist pitch stays cold even during gravity compensation.
        assert second.thermal.pairs[20 - 12, 1] == pytest.approx(MotorHeat.ambient_c)
        state = body.arm()
        body.send(state.q[RIGHT], OPEN)
        assert body.stop()
        stopped = body.telemetry()
        measured = next_sample(body)
        assert measured.panic and measured.hand_time > stopped.hand_time
        assert not np.array_equal(measured.q[RIGHT], stopped.q[RIGHT])
        with pytest.raises(RuntimeError, match="Stopped"):
            body.read()


@pytest.mark.parametrize("channel", ["casing", "winding"])
def test_configured_cutoff_blocks_an_actual_mujoco_load(channel):
    with session_limits({"thermal": {f"{channel}_limit_c": 25.0}}), SimBody(writable=True) as body:
        state = body.read()
        assert not state.ready and channel in state.thermal_block
        with pytest.raises(RuntimeError, match="stationary"):
            body.arm()
        assert not body.armed


@pytest.mark.parametrize("channel", ["body", "hand", "mode", "panic"])
def test_silent_streams_cannot_be_refreshed_by_polling(channel):
    with SimBody(writable=True) as body:
        with body.lock:
            body.sensors.silent.add(channel)
            body.sensors.stamps[channel] -= getattr(limits.telemetry, f"{channel}_age_s")
        with pytest.raises(RuntimeError, match="stale"):
            body.read(timeout=0.03)
        with pytest.raises(RuntimeError, match="stale"):
            body.arm()
        with body.lock:
            body.sensors.silent.clear()
        assert body.read(timeout=1).ready


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("hand", "stale"),
        ("gpio", "interlock"),
        ("mode", "interlock"),
        ("machine", "interlock"),
        ("right", "Right arm tracking"),
        ("left", "Left arm moved"),
        ("hot", "Joint 22 reached the winding"),
        ("stale", "Stale motor temperatures"),
        ("disagreement", "panel disagree"),
    ],
)
def test_live_interlocks_stop_an_armed_servo_before_next_target(fault, error):
    with SimBody(writable=True, clock=Clock()) as body:
        start = body.arm()
        with body.lock:
            inputs = body.sensors
            if fault == "hand":
                inputs.silent.add("hand")
                inputs.stamps["hand"] -= limits.telemetry.hand_age_s
            if fault == "gpio":
                inputs.gpio_ok = False
            if fault == "mode":
                inputs.mode = "debug"
            if fault == "machine":
                inputs.mode_machine += 1
            if fault == "right":
                body.sim.d.qpos[29] += limits.bridge.right_arm_tracking_rad + 0.01
            if fault == "left":
                body.sim.d.qpos[15] += limits.motion.left_arm_drift_rad + 0.01
            if fault == "hot":
                inputs.heat.pairs[10, 1] = limits.thermal.winding_limit_c
                inputs.sample_panel(monotonic())
            if fault == "stale":
                inputs.silent.add("thermal")
                inputs.sample_panel(monotonic() - limits.thermal.max_age_s)
            if fault == "disagreement":
                inputs.silent.add("thermal")
                inputs.heat.pairs[5, 1] += 2 * limits.thermal.average_error_c + 1
            inputs.sample(body.sim.d, body._pressure(), monotonic())
        with pytest.raises(RuntimeError, match=error):
            body.send(start.q[RIGHT], OPEN)
        assert body.stop() and not body.stop_connected
        with pytest.raises(RuntimeError):
            body.arm()


def test_watchdog_stops_a_stalled_caller_without_read_or_send():
    clock = Clock()
    with session_limits({"bridge": {"command_silence_s": 0.04}}):
        with SimBody(writable=True, clock=clock) as body:
            body.arm()
            clock.sleep(0.04)
            assert body._ack.wait(1)
            with pytest.raises(RuntimeError, match="watchdog"):
                body.read()
            assert body.stop() and body.telemetry().panic


def test_latch_freezes_only_previously_commanded_channels_and_keeps_drive_gains():
    clock = Clock()
    with SimBody(writable=True, clock=clock) as body, body.lock:
        state = body.arm()
        clock.sleep(0.02)
        body.send(state.q[RIGHT], OPEN, gravity=np.ones(14))
        sim = body.sim
        assert np.all(sim.kp[HAND["right"]] == body.drives["right"].kp)
        np.testing.assert_array_equal(sim.kd[HAND["right"]], body.drives["right"].kd)
        # The measured pose differs from several commanded targets at stop.
        sim.d.qpos[12:43] += 0.001
        expected = sim.q.copy()
        for group in (12, slice(15, 22), RIGHT, HAND["right"]):
            expected[group] = sim.d.qpos[group]
        body.request_stop()
        assert body.stop()
        np.testing.assert_array_equal(sim.q, expected)
        np.testing.assert_array_equal(body._torque, np.zeros(14))
        np.testing.assert_array_equal(sim.kp[HAND["right"]], body.drives["right"].kp)


def test_command_rate_uses_elapsed_time_and_fingers_have_no_hidden_feedforward():
    clock = Clock()
    with SimBody(writable=True, clock=clock) as body:
        start = body.arm()
        clock.sleep(0.005)
        body.send(start.q[RIGHT] + 0.1, OPEN)
        with body.lock:
            sim = body.sim
            delta = sim.q[RIGHT] - start.q[RIGHT]
            np.testing.assert_allclose(delta, limits.motor.arm_speed_rad_s * 0.005)
            before = sim.d.qpos[:43].copy()
            sim.step(arm_gravity=np.zeros(14))
            for joints in (12, slice(22, 29), slice(36, 43)):
                target = sim.kp[joints] * (sim.q[joints] - before[joints])
                np.testing.assert_allclose(sim.d.ctrl[joints], target)


@pytest.mark.parametrize("loss", ["request", "status", "clock"])
def test_stop_requires_independent_fresh_confirmation(loss):
    with session_limits({"bridge": {"stop_ack_s": 0.03}}):
        with SimBody(writable=True) as body:
            body.arm()
            with body.lock:
                if loss == "request":
                    body.sensors.panic_connected = False
                if loss == "status":
                    body.sensors.silent.add("panic")
                if loss == "clock":
                    body.sensors.clock_offset_s = limits.telemetry.clock_lead_s + 1
                body.request_stop()
            assert not body.stop()
            with body.lock:
                body.sensors.panic_connected = True
                body.sensors.silent.clear()
                body.sensors.clock_offset_s = 0
            assert body._ack.wait(1)
            assert body.stop() and body.telemetry().panic


@pytest.mark.parametrize("panic_only", [False, True])
def test_observers_never_get_pose_control(panic_only):
    with SimBody(panic_only=panic_only) as body:
        with pytest.raises(RuntimeError, match="Read-only"):
            body.begin_pose()
        assert not body.pose_active and not body.armed and not body.telemetry().panic


def _arms(state):
    return np.r_[state.q[15:22], state.q[RIGHT]]


def test_bilateral_pose_has_bounded_commands_and_no_finger_or_passive_control():
    clock = Clock()
    with SimBody(poses=True, clock=clock) as body:
        before = body.sim.q.copy()
        start = body.begin_pose()
        assert body.pose_active and not body.armed
        np.testing.assert_array_equal(body.sim.q, before)
        with pytest.raises(RuntimeError, match="Read-only"):
            body.arm()
        clock.sleep(0.02)
        expected = _arms(start) + limits.motor.arm_speed_rad_s * 0.02
        expected[5] = start.q[20]
        body.send_pose(_arms(start) + 0.1, gravity=np.ones(14))
        np.testing.assert_allclose(_arms(body.sim), expected)
        np.testing.assert_array_equal(body.sim.q[12:15], start.q[12:15])
        assert body._torque[5] == 0
        clock.sleep(0.02)
        body.read()
        assert body.sim.d.actuator_force[20] == 0
        assert body.stop() and body.telemetry().panic
        for joints in HAND.values():
            np.testing.assert_array_equal(body.sim.q[joints], before[joints])
        with pytest.raises(RuntimeError):
            body.send_pose(_arms(start), gravity=np.zeros(14))
        body.release_pose()
        with pytest.raises(RuntimeError):
            body.begin_pose()


def test_pose_owner_must_release_before_explicit_pickup_handoff(initial_arm_fixture):
    with SimBody(writable=True, clock=Clock()) as body, ThreadPoolExecutor(1) as owner:
        start = owner.submit(body.begin_pose).result()
        with pytest.raises(RuntimeError, match="thread"):
            body.send_pose(_arms(start), gravity=np.zeros(14))
        with pytest.raises(RuntimeError, match="owner"):
            body.release_pose()
        with pytest.raises(RuntimeError, match="released"):
            body.arm()
        owner.submit(body.send_pose, _arms(start), gravity=np.zeros(14)).result()
        owner.submit(body.release_pose).result()
        assert body.pose_active and not body.armed and not body.telemetry().panic
        with pytest.raises(RuntimeError):
            owner.submit(body.send_pose, _arms(start), gravity=np.zeros(14)).result()
        state = body.arm()
        assert body.armed and not body.pose_active
        body.send(state.q[RIGHT], OPEN)
        assert body.stop()


@pytest.mark.parametrize("released", [False, True])
def test_pose_watchdog_covers_hold_and_idle_handoff(released):
    clock = Clock()
    with SimBody(writable=True, clock=clock) as body:
        start = body.begin_pose()
        body.send_pose(_arms(start), gravity=np.zeros(14))
        if released:
            body.release_pose()
        clock.sleep(limits.bridge.command_silence_s)
        assert body._ack.wait(1) and body.telemetry().panic
        body.release_pose()
        with pytest.raises(RuntimeError, match="watchdog"):
            body.arm()


def test_pickup_handoff_never_renews_a_posture_command(initial_arm_fixture):
    clock = Clock()
    with SimBody(writable=True, clock=clock) as body:
        state = body.begin_pose()
        gravity = body.sim.d.qfrc_bias[MOTORS[3:]]
        body.send_pose(_arms(state), gravity=gravity)
        body.release_pose()
        clock.sleep(limits.bridge.command_silence_s / 2)
        body.arm()
        clock.sleep(limits.bridge.command_silence_s / 2)
        assert body._ack.wait(1) and body.telemetry().panic


@pytest.mark.parametrize("fault", ["left", "right", "thermal", "base", "bounds"])
def test_pose_fault_latches_before_next_command(fault):
    with SimBody(poses=True, clock=Clock()) as body:
        start = body.begin_pose()
        target = _arms(start)
        with body.lock:
            if fault in ("left", "right"):
                joint = 15 if fault == "left" else 29
                body.sim.d.qpos[joint] += limits.bridge.right_arm_tracking_rad + 0.01
            if fault == "base":
                body.sim.d.qpos[12] += limits.motion.waist_drift_rad + 0.01
            if fault == "thermal":
                body.sensors.heat.pairs[0, 1] = limits.thermal.winding_limit_c
                body.sensors.sample_panel(monotonic())
            if fault == "bounds":
                target[0] = limits.motor.arm_max_rad[0] + 0.01
            body.sensors.sample(body.sim.d, body._pressure(), monotonic())
        with pytest.raises(RuntimeError):
            body.send_pose(target, gravity=np.zeros(14))
        assert body.stop() and body.telemetry().panic
        body.release_pose()
