"""Simulate one hand's local v3 grip regulation after the PC rate limiter.

Firmware settings come from lerobot-ext/robo_g1/init_prometheus-vla.sh and
dex3_g1_server_v3_panico.py (filtra_mao and _aperto_firme). The measured
station configuration can differ. This adapter never sends motor commands.
"""

import math

import numpy as np

from robot_signals import finite_array
from sim_telemetry import MotorHeat


class Dex3Drive:
    """Per-motor grip effort and heat state, in the adapter's joint order."""

    kp = 1.5
    kd = 0.2
    _peak_nm = 0.6
    _hold_nm = 0.4
    _peak_s = 4.0
    _warm_c = 50.0

    def __init__(self):
        self._at_limit_s = np.zeros(7)
        self._heat = MotorHeat(7)

    @property
    def pairs(self):
        """Seven synthetic casing/winding pairs in °C, local to this hand."""
        return self._heat.pairs

    def target(self, desired_q, measured_q, dt):
        """Constrain proportional effort relative to each measured angle.

        The caller retains its pre-regulation target for rate limiting. On a
        stop the Jetson holds measured angles directly without another update.
        """
        desired_q = finite_array(desired_q, (7,))
        measured_q = finite_array(measured_q, (7,))
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Invalid hand command interval")
        dt = min(dt, 0.05)
        ceiling = np.where(self._at_limit_s > self._peak_s, self._hold_nm, self._peak_nm)
        hottest = finite_array(self.pairs, (7, 2)).max(axis=1)
        ceiling *= np.clip(1 - 0.7 * (hottest - self._warm_c) / 15.0, 0.3, 1.0)
        gap = ceiling / self.kp
        # The bridge measures time near the current limit before clipping
        # the target. Time recovers at twice the loading rate when relieved.
        loaded = np.abs(desired_q - measured_q) >= 0.9 * gap
        self._at_limit_s = np.maximum(0, self._at_limit_s + np.where(loaded, dt, -2 * dt))
        return np.clip(desired_q, measured_q - gap, measured_q + gap)

    def advance(self, seconds, torque, velocity):
        """Integrate synthetic temperatures from actual actuator load and speed."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid hand integration interval")
        self._heat.advance(seconds, finite_array(torque, (7,)), finite_array(velocity, (7,)))
