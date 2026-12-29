"""Synthetic G1 motor sensors for the simulator adapters.

The thermal constants are illustrative. These readings exercise the diagnostic
and control paths and have no predictive value for a particular physical motor.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from real_thermal import Temperatures
from robot_limits import limits
from robot_signals import THERMAL_POLL_S, check_streams, finite_array, fresh_panic, sensed_state

# SDK joints 12..28: three waist motors, left arm, right arm. In the
# simulator the seven left finger channels interrupt that sequence.
MOTORS = np.r_[12:22, 29:36]


class MotorHeat:
    """Independent winding and casing energy balance for each monitored motor."""

    ambient_c = 25.0

    def __init__(self, count=len(MOTORS)):
        self.pairs = np.full((count, 2), self.ambient_c)
        # Thermal conductances in W/K and heat capacities in J/K. Integrate
        # exactly for constant input power so an idle interval can be long.
        air, link = 0.6, 1.2
        case, winding = 180.0, 30.0
        scale = np.sqrt([case, winding])
        conductance = np.array([[-air - link, link], [link, -link]])
        self._rates, modes = np.linalg.eigh(conductance / np.outer(scale, scale))
        self._basis = modes / scale[:, None]
        self._inverse = modes.T * scale
        self._rise_per_watt = np.array([1 / air, 1 / air + 1 / link])

    def advance(self, seconds, torque, velocity):
        """Use actual actuator effort (Nm) and joint velocity (rad/s)."""
        # Copper loss scales with torque squared, including when stationary.
        # Attribute a fraction of both driving and braking power to losses.
        watts = 0.10 * np.square(torque) + 0.08 * np.abs(torque * velocity)
        equilibrium = self.ambient_c + watts[:, None] * self._rise_per_watt
        transition = (self._basis * np.exp(self._rates * seconds)) @ self._inverse
        self.pairs[:] = equilibrium + (self.pairs - equilibrium) @ transition.T


class SimTelemetry:
    """Latest sensor samples, independent of consumer reads and stop requests.

    For fault injection, change inputs or suspend selected streams under
    SimBody.lock. A suspended stream retains its last sample and timestamp.
    """

    def __init__(self):
        self.heat = MotorHeat()
        self.silent = set()
        self.stamps = dict.fromkeys(("body", "hand", "mode", "panic"))
        self.mode = "loco"
        self.mode_machine = 5
        self.gpio_ok = True
        self.panic = False
        self.reason = ""
        self.panic_connected = True
        self.clock_offset_s = 0.0
        self.panel = None
        self._next_panel = 0.0

    def sample_stop(self, now):
        """Only an independent, fresh positive status can acknowledge a stop."""
        if "panic" in self.silent:
            return False
        self.stamps["panic"] = now
        self._panic_time = now + self.clock_offset_s
        self._stop = self.panic, self.gpio_ok, self.reason
        return self.panic and fresh_panic(now - self._panic_time)

    def sample(self, data, pressure, now):
        return self.sample_joints(
            data.qpos, data.qvel, data.sensor("base_imu").data, pressure, data.time, now
        )

    def sample_joints(self, q, dq, imu_wxyz, pressure, plant_time, now):
        """Publish one exposure with an independent host receipt deadline."""
        if "body" not in self.silent:
            self.stamps["body"] = now
            self._q = q[:43].copy()
            self._dq = dq[:43].copy()
            # G1 lowstate has no left Dex3 telemetry.
            self._q[22:29] = self._dq[22:29] = 0
            self._rpy = Rotation.from_quat(imu_wxyz, scalar_first=True).as_euler("xyz")
            self._machine = self.mode_machine
            self._averages = self.heat.pairs.mean(axis=1)
        if "hand" not in self.silent:
            self.stamps["hand"] = now
            self._hand = q[36:43].copy(), dq[36:43].copy(), pressure
        if "mode" not in self.silent:
            self.stamps["mode"] = now
            self._mode = self.mode
        # Poll in plant time, with receipt timestamps on the host clock like
        # the other streams. Accelerated trials keep the same sampling ratio.
        if "thermal" not in self.silent and plant_time >= self._next_panel:
            self.sample_panel(now)
            self._next_panel = plant_time + THERMAL_POLL_S
        return self.sample_stop(now)

    def sample_panel(self, now):
        """The diagnostic panel updates more slowly than lowstate averages."""
        pairs = self.heat.pairs.copy()
        pairs.flags.writeable = False
        self.panel = (
            Temperatures(pairs, now + limits.thermal.max_age_s)
            if np.all(np.isfinite(pairs) & (pairs > 0))
            else None
        )

    def state(self, now):
        check_streams(self.stamps.items(), now)
        if not fresh_panic(now - self._panic_time):
            raise RuntimeError("Stale panic status or simulated clock offset")
        q, dq = self._q.copy(), self._dq.copy()
        q[36:43], dq[36:43], pressure = self._hand
        panic, gpio_ok, reason = self._stop
        return sensed_state(
            now=now,
            q=finite_array(q, (43,)),
            dq=finite_array(dq, (43,)),
            mode=self._mode,
            mode_machine=self._machine,
            panic=panic,
            gpio_ok=gpio_ok,
            reason=reason,
            rpy=finite_array(self._rpy.copy(), (3,)),
            averages=self._averages,
            thermal=self.panel,
            pressure=finite_array(pressure.copy(), (9, 12)),
            hand_time=self.stamps["hand"],
        )
