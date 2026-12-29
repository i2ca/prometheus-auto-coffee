"""Preflight continuous arm and finger targets on a detached robot/bench model."""

import numpy as np
from scipy.spatial.transform import Rotation

from engine import ARM, HAND, min_jerk, mj
from real_motion import PERIOD, arm_gravity, arm_kinematics
from robot_limits import limits
from robot_signals import finite_array, hand_bounds


class SequenceIK:
    """Use table-relative wrist coordinates and the same joints as the body port.

    A compiled path starts one servo period after the previous endpoint. The
    solver has no access to objects, actuators, transport or the physics clock.
    """

    def __init__(self, state, table_z_m):
        self.model = arm_kinematics()
        self.q = finite_array(state.q, (43,)).copy()
        self.passive = self.q[20]
        m = self.model.m
        self.table = m.geom("tampo").id
        self.origin = m.body("pelvis").pos + [0, 0, table_z_m]
        if not np.isfinite(self.origin).all():
            raise ValueError("Invalid tabletop height")
        m.body("mesa").pos[2] = self.origin[2] - m.geom_size[self.table, 2]
        mj.mj_setConst(m, self.model.d)
        prefixes = tuple(f"{s}_{link}" for s in ARM for link in ("elbow", "wrist", "hand"))
        self.geoms = {
            i
            for i, b in enumerate(m.geom_bodyid)
            if m.geom_contype[i] and m.body(b).name.startswith(prefixes)
        }
        self.robot = set(np.flatnonzero(m.body_rootid[m.geom_bodyid] == m.body("pelvis").id))
        self.lo, self.hi = m.jnt_range[:43].T.copy()
        for side in ARM:
            lo, hi = np.array(limits.motor.arm_min_rad), np.array(limits.motor.arm_max_rad)
            if side == "left":
                lo[1], hi[1] = -hi[1], -lo[1]
            self.lo[ARM[side]] = np.maximum(self.lo[ARM[side]], lo)
            self.hi[ARM[side]] = np.minimum(self.hi[ARM[side]], hi)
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
        return pos - self.origin, rot

    def gravity(self, state, q):
        return arm_gravity(self.model, state, q[ARM["left"]], q[ARM["right"]])

    def check(self, q, margin=None):
        """Check FK from the commanded path or current joint encoders."""
        if margin is None:
            margin = limits.workspace.measured_clearance_m
        m, d = self.model.m, self.model.d
        d.qpos[:43] = finite_array(q, (43,))
        mj.mj_fwdPosition(m, d)
        for i, j in d.contact.geom:
            if (i in self.geoms and j in self.robot) or (j in self.geoms and i in self.robot):
                a, b = (m.body(m.geom_bodyid[g]).name for g in (i, j))
                raise ValueError(f"Robot self-contact between {a} and {b}")
        for i in self.geoms:
            gap = mj.mj_geomDistance(m, d, i, self.table, margin + 0.01, None)
            if gap < margin:
                link = m.body(m.geom_bodyid[i]).name
                raise ValueError(f"Insufficient table clearance for {link} ({gap * 1000:.2f} mm)")

    def _solve(self, side, point, rotation):
        """Damped differential IK excluding the passive left wrist pitch."""
        k = self.model
        m, d = k.m, k.ik
        body = m.body(side + "_wrist_yaw_link").id
        joints = np.arange(43)[ARM[side]]
        joints = joints[joints != 20]
        lo, hi = self.lo[joints], self.hi[joints]
        d.qpos[:43] = k.q
        for _ in range(45):
            mj.mj_kinematics(m, d)
            pos = point + self.origin - d.xpos[body]
            rot = Rotation.from_matrix(rotation @ d.xmat[body].reshape(3, 3).T).as_rotvec()
            if pos @ pos < 1e-10 and rot @ rot < 1e-9:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, k.jp, k.jr, body)
            jac = np.vstack([k.jp[:, joints], 0.23 * k.jr[:, joints]])
            delta = jac.T @ np.linalg.solve(
                jac @ jac.T + 0.000016 * np.eye(6), np.r_[pos, 0.23 * rot]
            )
            d.qpos[joints] = np.clip(d.qpos[joints] + np.clip(delta, -0.15, 0.15), lo, hi)
        k.q[joints] = d.qpos[joints]
        actual, orient = k.pose(side)
        dp = np.linalg.norm(actual - self.origin - point)
        dr = np.linalg.norm(orient - rotation)
        if dp > limits.motion.ik_position_error_m or dr > limits.motion.ik_rotation_error:
            raise ValueError(
                f"Unreachable {side} wrist at {np.round(point * 1000, 1)} mm "
                f"(position error {dp * 1000:.2f} mm, rotation error {dr:.4f})"
            )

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
        samples = [self.q.copy()]
        for t in min_jerk(np.linspace(0, 1, 81)[1:]):
            if trajectory is not None:
                p, r = trajectory(t)
                self._solve(side, finite_array(p, (3,)), finite_array(r, (3, 3)))
            elif position is not None:
                self._solve(
                    side, p0 + t * (position - p0), Rotation.from_rotvec(t * delta).as_matrix() @ r0
                )
            if hand is not None:
                k.q[joints] = h0 + t * (hand - h0)
            self.check(k.q, limits.workspace.planned_clearance_m)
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
