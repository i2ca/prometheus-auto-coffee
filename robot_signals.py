"""Shared RGB-D, proprioception, contact, and motor limits. No I/O or simulation."""

import time
from dataclasses import dataclass, field
from time import monotonic

import numpy as np

from real_thermal import Temperatures
from robot_limits import limits

ARM_KP = (80, 80, 80, 80, 40, 40, 40)
ARM_KD = (3, 3, 3, 3, 1.5, 1.5, 1.5)
HAND_KP = 0.5
HAND_KD = 0.1
THERMAL_POLL_S = 0.25

_IMU_AXES = ("IMU roll", "IMU pitch", "IMU yaw")
_WAIST_JOINTS = ("waist yaw (SDK 12)", "waist roll (SDK 13)", "waist pitch (SDK 14)")
_DEX3_JOINTS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
_LEG_JOINTS = tuple(
    f"{side} {joint} (SDK {offset + index})"
    for side, offset in (("left", 0), ("right", 6))
    for index, joint in enumerate(
        ("hip pitch", "hip roll", "hip yaw", "knee", "ankle pitch", "ankle roll")
    )
)


def hand_bounds(*, handle=False):
    """Use the same Dex3 closing range for planning and both command adapters."""
    motor = limits.motor
    fraction = motor.handle_closure_fraction if handle else motor.hand_closure_fraction
    lo = np.asarray(motor.hand_min_rad, float) * fraction
    hi = np.asarray(motor.hand_max_rad, float) * fraction
    hi[1] = motor.hand_max_rad[1]  # The open thumb does not use the closing scale.
    return lo, hi


class CameraError(RuntimeError):
    """No trustworthy current observation is available."""


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    timestamp: float  # Unix seconds from the selected sensor
    received: float  # local monotonic time
    config: dict = field(default_factory=dict)
    key: str = "head_stereo_left"
    intrinsics: dict | None = None
    depth_png: str | None = field(default=None, repr=False)

    @property
    def sensor(self):
        # The publisher uses the same head_stereo_left key for two cameras.
        if self.config.get("cabeca_realsense_como_zed") is True:
            return "D435i"
        if self.config.get("zed") is True:
            return "ZED"
        return "Unknown"

    def age(self, clock=time):
        # A clock correction must not make an old, disconnected stream appear live.
        return max(clock.time() - self.timestamp, clock.monotonic() - self.received)


def finite_array(values, shape):
    a = np.asarray(values, float)
    if a.shape != shape or not np.isfinite(a).all():
        raise RuntimeError(f"Expected finite values with shape {shape}")
    return a


def contact_kpa(reference, pressure):
    """Right Dex3 pad sums above unloaded reference, with unpopulated channels excluded.

    Pairs of pads for thumb, middle and index, followed by three palm pads.
    This is contact evidence, not a load or slip measurement.
    """
    base = finite_array(reference, (9, 12))
    current = finite_array(pressure, (9, 12))
    minimum = limits.contact.channel_min_pa
    valid = (base > minimum) & (current > minimum)
    if not valid[:2].any() or not valid[2:6].any():
        raise RuntimeError("Missing thumb or opposing finger pressure channels")
    return (np.maximum(current - base, 0) * valid).sum(axis=1) / 1000


@dataclass(frozen=True)
class State:
    """Positions and velocities in engine order. Unused left hand indices are zero."""

    q: np.ndarray
    dq: np.ndarray
    mode: str
    mode_machine: int
    panic: bool
    gpio_ok: bool
    reason: str
    rpy: np.ndarray
    temperature: float
    pressure: np.ndarray | None
    hand_time: float
    thermal: Temperatures | None = None
    thermal_block: str = "Motor temperatures unavailable."

    @property
    def ready(self):
        return (
            self.mode == "loco"
            and not self.panic
            and self.gpio_ok
            and self.thermal is not None
            and monotonic() < self.thermal.expires
            and not self.thermal_block
        )


def check_streams(stamps, now):
    """Validate receipt times in body, hand, mode and stop-channel order."""
    timing = limits.telemetry
    ages = timing.body_age_s, timing.hand_age_s, timing.mode_age_s, timing.panic_age_s
    for (key, stamp), limit in zip(stamps, ages, strict=True):
        if stamp is None or now - stamp >= limit:
            raise RuntimeError(f"Missing or stale bridge data on port {key}")


def fresh_panic(age):
    return -limits.telemetry.clock_lead_s <= age < limits.telemetry.panic_age_s


def sensed_state(*, now, mode_machine, averages, thermal, **signals):
    """Reconcile body thermometers with the independent diagnostic panel."""
    if type(mode_machine) is not int or not 0 <= mode_machine <= 255:
        raise RuntimeError("Invalid G1 mode_machine")
    averages = finite_array(averages, (17,))
    block = thermal.block(averages, now) if thermal else "Motor temperatures unavailable."
    return State(
        **signals,
        mode_machine=mode_machine,
        temperature=float(averages.max()),
        thermal=thermal if thermal and now < thermal.expires else None,
        thermal_block=block,
    )


def check_armable(state):
    if not state.ready or np.max(np.abs(state.dq[12:36])) > limits.posture.upper_body_speed_rad_s:
        raise RuntimeError("Need a stationary G1, loco, cool joints and a released GPIO stop")


def _check_servo(state, start, elapsed, panic_connected):
    """Continuous interlocks for either stream that can own the G1 arms."""
    if not 0 <= elapsed < limits.bridge.command_silence_s:
        raise RuntimeError("G1 command watchdog expired")
    if not panic_connected:
        raise RuntimeError("Lost panic channel")
    if not state.ready or state.mode_machine != start.mode_machine:
        reason = state.thermal_block or state.reason or state.mode
        raise RuntimeError(f"G1 interlock changed: {reason}")


def check_control(state, start, arm, elapsed, panic_connected):
    """During a lift, the left arm must stay at the measured start pose."""
    _check_servo(state, start, elapsed, panic_connected)
    tracking = limits.bridge.right_arm_tracking_rad
    if np.max(np.abs(state.q[29:36] - arm)) > tracking:
        raise RuntimeError(f"Right arm tracking error exceeds {tracking:g} rad")
    if np.max(np.abs(state.q[15:22] - start.q[15:22])) > limits.motion.left_arm_drift_rad:
        raise RuntimeError("Left arm moved during pickup")


def check_base_limits(state, start, *, positioning):
    """Report every exceeded limit from the same sample that triggered the stop."""
    violations = []

    def check(key, limit, labels, initial, measured, *, drift):
        values = np.abs(measured - initial) if drift else np.abs(measured)
        if values.max() <= limit:
            return
        for i in np.flatnonzero(values > limit):
            violations.append(
                f"  limits.{key} | {labels[i]} | {'drift' if drift else 'absolute'} "
                f"{values[i]:.6f} rad > {limit} rad\n"
                f"    start {initial[i]:+.6f} rad | measured {measured[i]:+.6f} rad | "
                f"excess {values[i] - limit:.6g} rad"
            )

    waist_start, waist = start.q[12:15], state.q[12:15]
    if positioning:
        check("posture.base_tilt_rad", limits.posture.base_tilt_rad, _IMU_AXES,
              start.rpy[:2], state.rpy[:2], drift=False)
        check("posture.waist_rad", limits.posture.waist_rad, _WAIST_JOINTS,
              waist_start, waist, drift=False)
    motion = limits.motion
    check("motion.waist_drift_rad", motion.waist_drift_rad, _WAIST_JOINTS,
          waist_start, waist, drift=True)
    check("motion.imu_drift_rad", motion.imu_drift_rad, _IMU_AXES,
          start.rpy, state.rpy, drift=True)
    check("motion.leg_drift_rad", motion.leg_drift_rad, _LEG_JOINTS,
          start.q[:12], state.q[:12], drift=True)
    if violations:
        reason = (
            "Base or waist outside posture limits" if positioning else "Base or waist moved during pickup"
        )
        raise RuntimeError(reason + ".\n" + "\n".join(violations))


def check_pose_control(state, start, arms, elapsed, panic_connected):
    """Apply the same tracking envelope to both sides during posture moves and holds."""
    _check_servo(state, start, elapsed, panic_connected)
    check_base_limits(state, start, positioning=True)
    motion = limits.motion
    drift = abs(state.q[20] - start.q[20])
    if drift > motion.left_arm_drift_rad:
        raise RuntimeError(
            f"Passive left wrist moved during posture control (SDK joint 20). "
            f"Start {start.q[20]:.5f} rad, measured {state.q[20]:.5f} rad, "
            f"drift {drift:.5f} rad exceeds {motion.left_arm_drift_rad:g} rad."
        )
    targets = finite_array(arms, (14,))
    tracking = limits.bridge.right_arm_tracking_rad
    for side, measured, target in (
        ("Left", state.q[15:22], targets[:7]),
        ("Right", state.q[29:36], targets[7:]),
    ):
        error = np.abs(measured - target)
        if side == "Left":
            error[5] = 0  # SDK 20 is checked for drift, never driven.
        if error.max() > tracking:
            raise RuntimeError(f"{side} arm tracking error exceeds {tracking:g} rad")


def bounded_pose(arms, previous, dt):
    """Validate and slew-limit arm targets in SDK order (left 15–21, right 22–28)."""
    if not np.isfinite(dt) or dt < 0:
        raise RuntimeError("Invalid posture command interval")
    motor = limits.motor
    arms = finite_array(arms, (14,)).copy()
    previous = finite_array(previous, (14,))
    arms[5] = previous[5]
    lo, hi = np.tile(motor.arm_min_rad, 2), np.tile(motor.arm_max_rad, 2)
    # Only the shoulder roll joint has an asymmetric range across sides.
    lo[1], hi[1] = -hi[1], -lo[1]
    if np.any((arms < lo) | (arms > hi) | (previous < lo) | (previous > hi)):
        raise RuntimeError("Posture target outside arm joint limits")
    step = motor.arm_speed_rad_s * min(dt, motor.max_step_s)
    return previous + np.clip(arms - previous, -step, step)


def bounded_targets(arm, hand, previous_arm, previous_hand, measured_hand, dt, *, handle=False):
    """Apply the G1 and Dex3 limits before either adapter consumes a target."""
    arm, hand = finite_array(arm, (7,)), finite_array(hand, (7,))
    motor = limits.motor
    if np.any((arm < motor.arm_min_rad) | (arm > motor.arm_max_rad)):
        raise RuntimeError("Arm target outside joint limits")
    hand_min, hand_max = hand_bounds(handle=handle)
    if np.any((hand < hand_min) | (hand > hand_max)):
        grip = "handle" if handle else "mug"
        raise RuntimeError(f"Dex3 target outside {grip} grip limits")
    credited_dt = min(dt, motor.max_step_s)
    arm_step = motor.arm_speed_rad_s * credited_dt
    hand_step = motor.hand_speed_rad_s * credited_dt
    arm = previous_arm + np.clip(arm - previous_arm, -arm_step, arm_step)
    lo = np.maximum(previous_hand - hand_step, measured_hand - motor.hand_tracking_rad)
    hi = np.minimum(previous_hand + hand_step, measured_hand + motor.hand_tracking_rad)
    if np.any(lo > hi):
        # A blocked finger can be far from the requested grip. The conflict is
        # between the last bounded command's slew range and the encoder range.
        lines = [
            "Dex3 moved outside the target envelope. No command satisfies both limits.",
            f"  limits.motor.hand_tracking_rad = {motor.hand_tracking_rad:g} rad | "
            f"limits.motor.hand_speed_rad_s = {motor.hand_speed_rad_s:g} rad/s",
            f"  dt {dt:.6g} s | limits.motor.max_step_s = {motor.max_step_s:g} s | "
            f"credited {credited_dt:.6g} s | available slew {hand_step:.6g} rad",
        ]
        for i in np.flatnonzero(lo > hi):
            error = abs(previous_hand[i] - measured_hand[i])
            lines.append(
                f"  right_hand_{_DEX3_JOINTS[i]}_joint (hand[{i}], model q[{36 + i}])\n"
                f"    last bounded {previous_hand[i]:+.6f} rad | requested {hand[i]:+.6f} rad | "
                f"measured {measured_hand[i]:+.6f} rad\n"
                f"    tracking error {error:.6g} rad | deficit {lo[i] - hi[i]:.6g} rad"
            )
        raise RuntimeError("\n".join(lines))
    return arm, np.clip(hand, lo, hi)


def bounded_gravity(gravity):
    if gravity is None:
        return np.zeros(14)
    caps = np.tile(np.asarray(limits.motor.gravity_nm, float), 2)
    tau = np.clip(finite_array(gravity, (14,)), -caps, caps)
    tau[5] = 0.0  # passive left wrist pitch, SDK joint 20
    return tau
