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


def hand_bounds():
    """Use the same Dex3 closing range for planning and both command adapters."""
    motor = limits.motor
    lo = np.asarray(motor.hand_min_rad, float) * motor.hand_closure_fraction
    hi = np.asarray(motor.hand_max_rad, float) * motor.hand_closure_fraction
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


def bounded_targets(arm, hand, previous_arm, previous_hand, measured_hand, dt):
    """Apply the G1 and Dex3 limits before either adapter consumes a target."""
    arm, hand = finite_array(arm, (7,)), finite_array(hand, (7,))
    motor = limits.motor
    if np.any((arm < motor.arm_min_rad) | (arm > motor.arm_max_rad)):
        raise RuntimeError("Arm target outside joint limits")
    hand_min, hand_max = hand_bounds()
    if np.any((hand < hand_min) | (hand > hand_max)):
        raise RuntimeError("Dex3 target outside mug grip limits")
    dt = min(dt, motor.max_step_s)
    arm_step = motor.arm_speed_rad_s * dt
    hand_step = motor.hand_speed_rad_s * dt
    arm = previous_arm + np.clip(arm - previous_arm, -arm_step, arm_step)
    lo = np.maximum(previous_hand - hand_step, measured_hand - motor.hand_tracking_rad)
    hi = np.minimum(previous_hand + hand_step, measured_hand + motor.hand_tracking_rad)
    if np.any(lo > hi):
        raise RuntimeError("Dex3 moved outside the target envelope")
    return arm, np.clip(hand, lo, hi)


def bounded_gravity(gravity):
    if gravity is None:
        return np.zeros(14)
    caps = np.tile(np.asarray(limits.motor.gravity_nm, float), 2)
    tau = np.clip(finite_array(gravity, (14,)), -caps, caps)
    tau[5] = 0.0  # passive left wrist pitch, SDK joint 20
    return tau
