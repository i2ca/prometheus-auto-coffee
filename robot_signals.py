"""Shared RGB-D, proprioception, contact, and motor limits. No I/O or simulation."""

import time
from dataclasses import dataclass, field
from time import monotonic

import numpy as np

from real_thermal import Temperatures

_ARM_MIN = np.array([-3.0892, -2.2515, -2.618, -1.0472, -1.97222, -1.61443, -1.61443])
_ARM_MAX = np.array([2.6704, 1.5882, 2.618, 2.0944, 1.97222, 1.61443, 1.61443])
ARM_SPEED = 0.25  # rad/s
HAND_SPEED = 1.0
ARM_KP = (80, 80, 80, 80, 40, 40, 40)
ARM_KD = (3, 3, 3, 3, 1.5, 1.5, 1.5)
HAND_KP = 0.5
HAND_KD = 0.1
# Thumb rotation fixed. Same 85% closure cap as the WLA executor.
HAND_MIN = np.array([0, -0.92, -1.74, 0, 0, 0, 0]) * 0.85
HAND_MAX = np.array([0, 0, 0, 1.57, 1.74, 1.57, 1.74]) * 0.85
HAND_MAX[1] = 0.724312  # open thumb
_TAU = np.tile([10, 10, 10, 10, 3, 3, 3], 2)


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
    valid = (base > 50_000) & (current > 50_000)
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
    if np.any((arm < _ARM_MIN) | (arm > _ARM_MAX)):
        raise RuntimeError("Arm target outside joint limits")
    if np.any((hand < HAND_MIN) | (hand > HAND_MAX)):
        raise RuntimeError("Dex3 target outside mug grip limits")
    dt = min(dt, 0.05)
    arm = previous_arm + np.clip(arm - previous_arm, -ARM_SPEED * dt, ARM_SPEED * dt)
    lo = np.maximum(previous_hand - HAND_SPEED * dt, measured_hand - 0.25)
    hi = np.minimum(previous_hand + HAND_SPEED * dt, measured_hand + 0.25)
    if np.any(lo > hi):
        raise RuntimeError("Dex3 moved outside the target envelope")
    return arm, np.clip(hand, lo, hi)


def bounded_gravity(gravity):
    if gravity is None:
        return np.zeros(14)
    tau = np.clip(finite_array(gravity, (14,)), -_TAU, _TAU)
    tau[5] = 0.0  # passive left wrist pitch, SDK joint 20
    return tau
