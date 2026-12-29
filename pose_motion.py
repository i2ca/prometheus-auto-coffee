"""A reversible bilateral path for empty hands in the pelvis frame.

Plan from encoders and a calibrated head observation. The local FK model has
only the G1 and a conservative bench envelope. No device routines are called.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from engine import ARM, HAND, OPEN, min_jerk, mj
from mug_depth import _depth_mm
from real_motion import (
    INITIAL_LEFT,
    INITIAL_RIGHT,
    PERIOD,
    REST_LEFT,
    REST_RIGHT,
    arm_gravity,
    arm_kinematics,
)
from robot_limits import limits
from robot_signals import bounded_pose

ARMS = np.r_[15:22, 29:36]


def _symmetric(pitch, roll, yaw, elbow, passive):
    # Shoulder roll and yaw change sign across the sagittal plane.
    return np.array(
        [
            pitch,
            roll,
            yaw,
            elbow,
            0,
            passive,
            0,
            pitch,
            -roll,
            -yaw,
            elbow,
            0,
            0.065,
            0,
        ]
    )


@dataclass(frozen=True)
class PoseSegment:
    label: str
    start: np.ndarray
    end: np.ndarray
    duration: float

    def target(self, seconds):
        t = min_jerk(np.clip(seconds / self.duration, 0, 1))
        return self.start + t * (self.end - self.start)


class PosePlan:
    def __init__(self, state, destination, bench):
        if destination not in ("initial", "rest"):
            raise ValueError("Unknown arm posture")
        if bench is None or not np.isfinite(bench.table_z_m):
            raise ValueError("Posture control needs a measured bench height.")
        self.start = state
        self.destination = destination
        self.model = arm_kinematics()
        m, d = self.model.m, self.model.d
        self.pelvis = m.body("pelvis").pos.copy()
        self.table = m.geom("tampo").id
        # Cover the blind strip near the body and both lateral sweeps.
        # Keep the nearest face 120 mm ahead of the pelvis. The operator
        # verifies this clearance independently, including outside the FOV.
        m.geom_size[self.table, :2] = [0.45, 0.80]
        up = Rotation.from_euler("xy", state.rpy[:2]).as_matrix()[2]
        rot = Rotation.align_vectors(up[None], np.array([[0.0, 0.0, 1.0]]))[0]
        m.body("mesa").quat[:] = np.roll(rot.as_quat(), 1)
        top = self.pelvis + [0, 0, bench.table_z_m]
        m.body("mesa").pos[:] = top + rot.apply([0.57, 0, -m.geom_size[self.table, 2]])
        mj.mj_setConst(m, d)
        prefixes = tuple(
            f"{side}_{part}" for side in ARM for part in ("shoulder", "elbow", "wrist", "hand")
        )
        self.geoms = np.array(
            [
                i
                for i, b in enumerate(m.geom_bodyid)
                if m.geom_contype[i] and m.body(b).name.startswith(prefixes)
            ]
        )
        self.arm_set = set(self.geoms)
        self.robot = set(np.flatnonzero(m.body_rootid[m.geom_bodyid] == m.body("pelvis").id))
        self.obstacles = None
        self._position(state.q)
        passive = state.q[20]
        # Locate the centers of the open palms at x = z = 0 with the arms
        # separated laterally. Compensate for measured waist and passive wrist.
        middle = _symmetric(0.38, 0.82, 0, 0.98, passive)
        axes = [0, 1, 7, 8]

        def residual(values):
            middle[axes] = values
            d.qpos[ARMS] = middle
            mj.mj_kinematics(m, d)
            return self.palms()[:, (0, 2)].ravel()

        lo, hi = m.jnt_range[ARMS[axes]].T
        fit = least_squares(residual, middle[axes], bounds=(lo, hi), max_nfev=25)
        if not fit.success or np.max(np.abs(residual(fit.x))) > limits.motion.ik_position_error_m:
            raise ValueError("Cannot align both palms with the pelvis.")
        self.middle = middle
        self.middle_palms = self.palms()
        # Elevate out to the sides before crossing the front edge. A straight
        # interpolation from the pelvis waypoint to initial intersects the table.
        high = _symmetric(0.69, 1.29, 0.70, 0.72, passive)
        initial = np.r_[INITIAL_LEFT, INITIAL_RIGHT]
        rest = np.r_[REST_LEFT, REST_RIGHT]
        rest[5] = initial[5] = passive
        via = [("Align palms with pelvis", middle), ("Raise clear of table", high)]
        if destination == "initial":
            steps = [*via, ("Move to initial pose", initial)]
        else:
            steps = [("Withdraw above table", high), via[0], ("Return to rest pose", rest)]
        previous = state.q[ARMS]
        self.legs = []
        speed = min(limits.motion.arm_speed_rad_s, limits.motor.arm_speed_rad_s)
        for label, point in steps:
            bounded_pose(point, previous, 0)
            # The peak slope of the minimum-jerk polynomial is 15/8.
            duration = max(PERIOD, (15 / 8) * np.max(np.abs(point - previous)) / speed)
            self.legs.append(PoseSegment(label, previous, point, float(duration)))
            previous = point
        self.duration = sum(leg.duration for leg in self.legs)
        if self.duration > limits.posture.preset_timeout_s:
            raise ValueError("Arm transition exceeds the posture time budget")

    def _position(self, q):
        m, d = self.model.m, self.model.d
        d.qpos[:43] = q
        # No left finger encoder stream is available. The operator confirms
        # an empty open hand. Use an extended thumb in the clearance model.
        d.qpos[HAND["left"]] = -OPEN
        mj.mj_fwdPosition(m, d)

    def palms(self):
        d = self.model.d

        def center(side):
            wrist, index, middle = [
                d.body(f"{side}_{link}_link").xpos
                for link in ("wrist_yaw", "hand_index_0", "hand_middle_0")
            ]
            return (2 * wrist + index + middle) / 4 - self.pelvis

        return np.stack([center(side) for side in ARM])

    def observe(self, state, frame, camera):
        """Retain measured obstacle surfaces outside the robot's own silhouette."""
        if camera.nominal_mount:
            raise ValueError("A measured D435i mount is required for posture control.")
        depth = _depth_mm(frame.depth_png)[::4, ::4]
        near, far = limits.depth.range_mm
        v, u = np.nonzero((depth > near) & (depth < far))
        k = frame.intrinsics
        rays = np.column_stack(
            ((4 * u - k["cx"]) / k["fx"], (4 * v - k["cy"]) / k["fy"], np.ones_like(u))
        )
        xyz = (rays * (depth[v, u, None] / 1000)) @ camera.rotation.T + camera.position
        xyz = xyz[(xyz[:, 0] > 0) & (xyz[:, 0] < 1) & (abs(xyz[:, 1]) < 0.8)]
        xyz += self.pelvis
        self._position(state.q)
        tree = cKDTree(xyz)
        centers, radii = self._spheres()
        visible = np.ones(len(xyz), bool)
        for ids in tree.query_ball_point(centers, radii + limits.workspace.planned_clearance_m):
            visible[ids] = False
        if not visible.any():
            raise ValueError("No usable work surface depth for arm clearance.")
        self.obstacles = cKDTree(xyz[visible])

    def _spheres(self):
        model = self.model
        return model.d.geom_xpos[self.geoms], model.m.geom_rbound[self.geoms]

    def check(self, q, margin):
        """Check actual arm collision shapes against the table and the robot."""
        self._position(q)
        m, d = self.model.m, self.model.d
        for i, j in d.contact.geom:
            if (i in self.arm_set and j in self.robot) or (j in self.arm_set and i in self.robot):
                raise ValueError("Self-contact in the arm transition.")
        for i in self.geoms:
            gap = mj.mj_geomDistance(m, d, i, self.table, margin + 0.01, None)
            if gap < margin:
                name = m.body(m.geom_bodyid[i]).name
                raise ValueError(
                    f"Insufficient clearance to table for {name} ({gap * 1000:.1f} mm)."
                )
        if self.obstacles is None:
            raise ValueError("Missing depth observation for arm clearance.")
        centers, radii = self._spheres()
        gaps = self.obstacles.query(centers)[0] - radii
        if gaps.min() < margin:
            name = m.body(m.geom_bodyid[self.geoms[gaps.argmin()]]).name
            raise ValueError(f"Depth obstruction near {name} ({gaps.min() * 1000:.1f} mm).")

    def preflight(self, guard):
        q = self.start.q.copy()
        for leg in self.legs:
            # Cover the full path at the servo's spatial resolution.
            for t in np.linspace(0, leg.duration, int(np.ceil(leg.duration / PERIOD)) + 1):
                guard()
                q[ARMS] = leg.target(t)
                self.check(q, limits.workspace.planned_clearance_m)

    def gravity(self, state, target):
        return arm_gravity(self.model, state, target[:7], target[7:])
