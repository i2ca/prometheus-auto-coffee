"""A reversible bilateral path for empty hands in the pelvis frame.

Plan from encoders and a calibrated head observation. The local FK model has
only the G1 and a conservative bench envelope. No device routines are called.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from arm_geometry import ArmGeometry
from engine import ARM, HAND, OPEN, min_jerk, mj
from mug_depth import _depth_mm, estimate_support_plane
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
        if bench is None:
            raise ValueError("Posture control needs a bench profile.")
        self.start = state
        self.destination = destination
        self.model = arm_kinematics()
        self.geometry = ArmGeometry(self.model, tuple(ARM))
        m, d = self.model.m, self.model.d
        self.pelvis = m.body("pelvis").pos.copy()
        self.table = m.geom("tampo").id
        self._correction = None
        self.geoms = self.geometry.geoms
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

    def _fit_table(self, state, frame, camera):
        """Anchor the conservative tabletop to the observed plane in pelvis coordinates."""
        surface = estimate_support_plane(frame, camera, state.rpy)
        up = np.asarray(surface["up"])
        top = self.pelvis + [0, 0, surface["origin_z_m"]]
        rot = Rotation.align_vectors(up[None], np.array([[0.0, 0.0, 1.0]]))[0]
        m = self.model.m
        # Cover the blind strip and both lateral sweeps. The operator verifies
        # the 120 mm edge clearance independently, including outside the FOV.
        m.geom_size[self.table, :2] = [0.45, 0.80]
        m.body("mesa").quat[:] = np.roll(rot.as_quat(), 1)
        m.body("mesa").pos[:] = top + rot.apply([0.57, 0, -m.geom_size[self.table, 2]])
        mj.mj_setConst(m, self.model.d)
        self._correction = np.asarray(surface["correction"])

    def observe(self, state, frame, camera):
        """Retain measured obstacle surfaces outside the robot's own silhouette."""
        self.obstacles = None
        if camera.nominal_mount:
            raise ValueError("A measured D435i mount is required for posture control.")
        # Fit only during preflight. The servo refreshes obstacle measurements
        # against the same plane that passed the full trajectory check.
        if self._correction is None:
            self._fit_table(state, frame, camera)
        depth = _depth_mm(frame.depth_png)[::4, ::4]
        near, far = limits.depth.range_mm
        v, u = np.nonzero((depth > near) & (depth < far))
        k = frame.intrinsics
        rays = np.column_stack(
            ((4 * u - k["cx"]) / k["fx"], (4 * v - k["cy"]) / k["fy"], np.ones_like(u))
        )
        offsets = (rays * (depth[v, u, None] / 1000)) @ camera.rotation.T

        # Rotate about the camera center. Keep the original observations too
        # so leveling the table can never move a measured obstacle out of the way.
        def workspace(points):
            xyz = points + camera.position
            return xyz[(xyz[:, 0] > 0) & (xyz[:, 0] < 1) & (abs(xyz[:, 1]) < 0.8)]

        raw = workspace(offsets)
        xyz = np.vstack((raw, workspace(offsets @ self._correction.T)))
        xyz += self.pelvis
        self._position(state.q)
        tree = cKDTree(xyz)
        centers, radii = self._spheres()
        visible = np.ones(len(xyz), bool)
        for ids in tree.query_ball_point(centers, radii + limits.workspace.planned_clearance_m):
            visible[ids] = False
        if not visible[:len(raw)].any() or not visible[len(raw):].any():
            raise ValueError("No usable work surface depth for arm clearance.")
        self.obstacles = cKDTree(xyz[visible])

    def _spheres(self):
        model = self.model
        return model.d.geom_xpos[self.geoms], model.m.geom_rbound[self.geoms]

    def check(self, q, margin, *, planning=False):
        """Check actual arm collision shapes against the table and the robot."""
        self._position(q)
        self.geometry.check(self.model.d, margin, planning=planning)
        if self._correction is None or self.obstacles is None:
            raise ValueError("Missing depth observation for arm clearance.")
        m = self.model.m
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
                try:
                    self.check(q, limits.workspace.preflight_clearance_m, planning=True)
                except ValueError as exc:
                    where = f"{leg.label}, {t:.2f} s into segment"
                    if leg is self.legs[0] and t == 0:
                        where = "measured start"
                    raise ValueError(f"Arm preflight ({where}). {exc}") from exc

    def gravity(self, state, target):
        return arm_gravity(self.model, state, target[:7], target[7:])
