"""Shared collision-aware wrist IK for the operator's detached robot model."""

import numpy as np

from arm_geometry import ArmGeometry
from engine import ARM, mj
from robot_limits import limits
from robot_signals import finite_array


def arm_bounds(model, side):
    """Intersect the kinematic and motor ranges for each arm."""
    lo, hi = np.array(limits.motor.arm_min_rad), np.array(limits.motor.arm_max_rad)
    if side == "left":
        lo[1], hi[1] = -hi[1], -lo[1]
    lower, upper = model.m.jnt_range[ARM[side]].T
    return np.maximum(lo, lower), np.minimum(hi, upper)


class ArmIK:
    """Track a wrist target using only active joints of the selected arm.

    A free arm direction can improve separation without changing the wrist
    objective. A candidate is accepted only after solving the original pose
    again and checking the nonlinear geometry, never on the gradient alone.
    """

    def __init__(self, model, sides):
        self.model = model
        self.geometry = ArmGeometry(model, sides)
        self.active = {}
        self.bounds = {}
        self.wrists = {}
        for side in sides:
            joints = np.arange(43)[ARM[side]]
            driven = joints != 20  # SDK 20 is measured but never commanded.
            self.active[side] = joints[driven]
            self.bounds[side] = tuple(v[driven] for v in arm_bounds(model, side))
            self.wrists[side] = model.m.body(side + "_wrist_yaw_link").id

    def _refine(self, side, candidate, violations):
        """Intersect the local separation constraints in the wrist null space."""
        k = self.model
        m, d, joints = k.m, k.ik, self.active[side]
        if len(joints) <= 6 or any(pair.gap <= 0 for pair in violations):
            return None
        mj.mj_jacBody(m, d, k.jp, k.jr, self.wrists[side])
        jac = np.vstack((k.jp[:, joints], k.jr[:, joints]))
        _, singular, vh = np.linalg.svd(jac)
        if singular[-1] < 1e-8:
            return None
        # The G1 has at most seven driven joints for a six-axis wrist pose.
        free = vh[-1]
        lower, upper = -np.inf, np.inf
        for a, b, gap, points, margin in violations:
            mj.mj_jac(m, d, k.jp, None, points[:3], m.geom_bodyid[a])
            mj.mj_jac(m, d, k.jr, None, points[3:], m.geom_bodyid[b])
            normal = (points[3:] - points[:3]) / gap
            slope = normal @ (k.jr[:, joints] - k.jp[:, joints]) @ free
            if not np.isfinite(slope) or abs(slope) < 1e-6:
                return None
            # A small buffer keeps the iterations away from the boundary.
            distance = (margin + 0.0002 - gap) / slope
            if slope > 0:
                lower = max(lower, distance)
            else:
                upper = min(upper, distance)
        if lower > upper:
            return None
        step = np.clip(np.clip(0., lower, upper), -0.03, 0.03)
        return candidate + step * free

    def solve(self, side, point, rotation):
        """Solve one sample transactionally. The caller checks the full trajectory."""
        point = finite_array(point, (3,))
        rotation = finite_array(rotation, (3, 3))
        k = self.model
        m, d = k.m, k.ik
        margin = limits.workspace.preflight_clearance_m
        joints = self.active[side]
        lo, hi = self.bounds[side]
        previous = k.q[joints].copy()
        seed = previous
        for _ in range(8):
            try:
                k.q[joints] = seed
                candidate, _ = k.solve(side, point, rotation, joints=joints, bounds=(lo, hi))
            finally:
                k.q[joints] = previous
            if not np.all((lo <= candidate) & (candidate <= hi)):
                raise ValueError(f"IK solution outside {side} arm joint limits")
            d.qpos[:43] = k.q
            d.qpos[joints] = candidate
            mj.mj_fwdPosition(m, d)
            wrist = self.wrists[side]
            dp = np.linalg.norm(d.xpos[wrist] - point)
            dr = np.linalg.norm(d.xmat[wrist].reshape(3, 3) - rotation)
            if not (dp <= limits.motion.ik_position_error_m and dr <= limits.motion.ik_rotation_error):
                raise ValueError(
                    f"Unreachable {side} wrist pose (position error {dp * 1000:.2f} mm, "
                    f"rotation error {dr:.4f})."
                )
            failures = self.geometry.violations(d, margin, side=side)
            if not failures:
                k.q[joints] = candidate
                return
            seed = self._refine(side, candidate, failures)
            if seed is None or not np.all((lo <= seed) & (seed <= hi)):
                break
        self.geometry.require_clearance(failures, planning=True)
