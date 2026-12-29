"""Preflight continuous arm and finger targets on a detached robot/bench model."""

import numpy as np
from scipy.spatial.transform import Rotation

from arm_ik import ArmIK, arm_bounds
from engine import ARM, HAND, min_jerk, mj
from real_motion import PERIOD, arm_gravity, arm_kinematics
from robot_limits import limits
from robot_signals import finite_array, hand_bounds


class SequenceIK:
    """Use table-relative wrist coordinates and the same joints as the body port.

    A compiled path starts one servo period after the previous endpoint. The
    solver has no access to objects, actuators, transport or the physics clock.
    """

    def __init__(self, state, table_z_m, *, table_basis=None):
        """Use the signed plane offset along the measured normal from the pelvis."""
        basis = np.eye(3) if table_basis is None else finite_array(table_basis, (3, 3)).copy()
        up = basis[:, 2]
        if (
            not np.allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-8)
            or np.linalg.det(basis) <= 0
            or up[2] < limits.workspace.min_table_normal_z
        ):
            raise ValueError("Invalid tabletop orientation")
        if not np.isfinite(table_z_m):
            raise ValueError("Invalid tabletop height")
        self.table_basis = basis
        self.model = arm_kinematics()
        self.ik = ArmIK(self.model, tuple(ARM))
        self.q = finite_array(state.q, (43,)).copy()
        self.passive = self.q[20]
        m = self.model.m
        self.table = m.geom("tampo").id
        self.origin = m.body("pelvis").pos + up * table_z_m
        # Keep the modeled footprint centered and put its top face on the measured plane.
        table = m.body("mesa")
        table.quat[:] = np.roll(Rotation.from_matrix(basis).as_quat(), 1)
        top = table.pos + up * m.geom_size[self.table, 2]
        table.pos[2] += up @ (self.origin - top) / up[2]
        mj.mj_setConst(m, self.model.d)
        self.lo, self.hi = m.jnt_range[:43].T.copy()
        for side in ARM:
            self.lo[ARM[side]], self.hi[ARM[side]] = arm_bounds(self.model, side)
        self.set_handle_grip(False)

    def set_handle_grip(self, enabled):
        """Keep both grip profiles within the calibrated and modeled joint ranges."""
        joints = HAND["right"]
        lower, upper = self.model.m.jnt_range[joints].T
        lo, hi = hand_bounds(handle=enabled)
        self.lo[joints], self.hi[joints] = np.maximum(lower, lo), np.minimum(upper, hi)

    def wrist(self, side):
        self.model.q[:] = self.q
        pos, rot = self.model.pose(side)
        return self.table_basis.T @ (pos - self.origin), self.table_basis.T @ rot

    def gravity(self, state, q):
        return arm_gravity(self.model, state, q[ARM["left"]], q[ARM["right"]])

    def check(self, q, margin=None, *, planning=False):
        """Check FK from the commanded path or current joint encoders."""
        if margin is None:
            margin = limits.workspace.measured_clearance_m
        m, d = self.model.m, self.model.d
        d.qpos[:43] = finite_array(q, (43,))
        mj.mj_fwdPosition(m, d)
        self.ik.geometry.check(d, margin, planning=planning)

    def _solve(self, side, point, rotation):
        self.ik.solve(side, self.origin + self.table_basis @ point, self.table_basis @ rotation)

    def compile(self, side, position=None, rotation=None, hand=None, seconds=1.0, trajectory=None):
        """Compile an eased command. Advance q only after all checks succeed."""
        if side not in ARM or not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid side or duration")
        if self.q[20] != self.passive:
            raise ValueError("Left wrist pitch must remain passive")
        start = finite_array(self.q, (43,))[15:]
        if np.any(start < self.lo[15:]) or np.any(start > self.hi[15:]):
            raise ValueError("Starting target outside arm or hand joint limits")
        p0, r0 = self.wrist(side)
        joints = HAND[side]
        h0 = self.q[joints]
        if hand is not None:
            hand = finite_array(hand, (7,))
            if np.any(hand < self.lo[joints]) or np.any(hand > self.hi[joints]):
                raise ValueError(f"Unsafe {side} hand target")
        if position is not None:
            position = finite_array(position, (3,))
        elif rotation is not None:
            position = p0
        if rotation is None:
            rotation = r0
        delta = Rotation.from_matrix(finite_array(rotation, (3, 3)) @ r0.T).as_rotvec()
        k = self.model
        self.check(self.q, limits.workspace.preflight_clearance_m, planning=True)
        samples = [self.q.copy()]
        for t in min_jerk(np.linspace(0, 1, 81)[1:]):
            if hand is not None:
                k.q[joints] = h0 + t * (hand - h0)
            if trajectory is not None:
                p, r = trajectory(t)
                self._solve(side, finite_array(p, (3,)), finite_array(r, (3, 3)))
            elif position is not None:
                self._solve(
                    side, p0 + t * (position - p0), Rotation.from_rotvec(t * delta).as_matrix() @ r0
                )
            self.check(k.q, limits.workspace.preflight_clearance_m, planning=True)
            samples.append(k.q.copy())
        samples = np.asarray(samples)

        # Retime every knot before sampling at the shared servo frequency.
        # The interpolation never exceeds either motion or transport rates.
        def rates(group):
            # A profile may credit less than one full period per update.
            fraction = min(PERIOD, group.max_step_s) / PERIOD
            return np.array([group.arm_speed_rad_s, group.hand_speed_rad_s]) * fraction

        speeds = np.repeat(np.minimum(rates(limits.motion), rates(limits.motor)), 7)
        if np.any(speeds <= 0):
            raise ValueError("Profile permits no trajectory advance")
        required = np.max(
            np.abs(np.diff(samples[:, ARM[side].start : joints.stop], axis=0)) / speeds, axis=1
        )
        durations = np.maximum(
            required,
            max(seconds / len(required), limits.motion.reach_interval_fraction * required.max()),
        )
        times = np.r_[0, np.cumsum(durations)]
        count = max(1, int(np.ceil(times[-1] / PERIOD)))
        if count * PERIOD > limits.motion.duration_s:
            raise ValueError("Motion exceeds the duration budget")
        ts = np.linspace(0, times[-1], count + 1)[1:]
        path = np.column_stack([np.interp(ts, times, column) for column in samples.T])
        self.q[:] = path[-1]
        return path
