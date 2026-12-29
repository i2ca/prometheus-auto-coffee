"""Self-clearance queries for a detached G1 kinematics model."""

from typing import NamedTuple

import numpy as np

from engine import ARM, mj
from robot_limits import limits


class ClearanceError(ValueError):
    """Insufficient separation in the planning model or at measured joints."""


class Separation(NamedTuple):
    first: int
    second: int
    gap: float
    points: np.ndarray
    required: float


def collision_part(model, geom):
    """Identify the actual contact mesh when multiple parts share a body."""
    if model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
        mesh = mj.mj_id2name(model, mj.mjtObj.mjOBJ_MESH, int(model.geom_dataid[geom]))
        if mesh:
            return mesh
    return model.body(model.geom_bodyid[geom]).name


def _subtree(m, joint):
    """Select all shapes downstream of a joint, including finger branches."""
    root = m.jnt_bodyid[joint]
    bodies = np.zeros(m.nbody, dtype=bool)
    bodies[root] = True
    # MuJoCo numbers each parent before its children.
    for body in range(root + 1, m.nbody):
        bodies[body] = bodies[m.body_parentid[body]]
    return bodies[m.geom_bodyid]


class ArmGeometry:
    """Separate each arm from the rest of the robot and the opposite arm.

    Native contact checks still cover contacts within a single arm,
    where neighboring links and fingers can be closer than the workspace margin.
    """

    def __init__(self, model, sides):
        m = self.m = model.m
        body = m.geom_bodyid
        robot = m.body_rootid[body] == m.body("pelvis").id
        self.robot = set(np.flatnonzero(robot))
        robot &= (m.geom_contype | m.geom_conaffinity) != 0
        excluded = set(m.exclude_signature.tolist())
        table = self.table = m.geom("tampo").id

        def eligible(a, b):
            if not ((m.geom_contype[a] & m.geom_conaffinity[b])
                    or (m.geom_contype[b] & m.geom_conaffinity[a])):
                return False
            first, second = sorted((int(body[a]), int(body[b])))
            if first == second or m.body_parentid[second] == first:
                return False
            return (first << 16) + second not in excluded

        arm_shapes = np.zeros(m.ngeom, dtype=bool)
        pairs = {}
        for side in sides:
            shoulder = ARM[side].start
            chain = robot & _subtree(m, shoulder)
            arm_shapes |= chain
            others = np.flatnonzero(robot & ~chain)
            pairs[side] = {
                (min(a, b), max(a, b))
                for a in np.flatnonzero(chain) for b in others if eligible(a, b)
            }
            if not pairs[side]:
                raise ValueError(f"Missing collision geometry for the {side} arm")
            pairs[side].update((a, table) for a in np.flatnonzero(chain))
        self.geoms = np.flatnonzero(arm_shapes)
        self.arm_set = set(self.geoms)
        # Cross-arm pairs can belong to both sets. Check each only once.
        pairs[None] = set().union(*pairs.values())
        # A joint assembly may have less space than the workspace margin even
        # in the model's neutral pose. Only mechanically connected links can
        # use their intrinsic gap. Never cap clearance across separate branches
        # (other arm, legs) or to the table. Native contacts always block.
        neutral = mj.MjData(m)
        mj.mj_fwdPosition(m, neutral)
        intrinsic = {}
        for a, b in pairs[None]:
            if b == table:
                continue
            ancestor, child = sorted((int(body[a]), int(body[b])))
            while child > ancestor:
                child = m.body_parentid[child]
            if child == ancestor:
                gap = mj.mj_geomDistance(m, neutral, a, b, 1.0, None)
                if gap > 0:
                    intrinsic[a, b] = gap
        self._queries = {}
        for side, group in pairs.items():
            a, b = np.asarray(sorted(group), dtype=int).T
            radii = m.geom_rbound[a] + m.geom_rbound[b]
            # The posture planner can resize the tabletop after compilation.
            radii[b == table] = np.inf
            caps = np.array([intrinsic.get(pair, np.inf) for pair in sorted(group)])
            self._queries[side] = a, b, radii, caps

    def violations(self, data, required, *, side=None):
        """Find insufficient separations and closest points after FK."""
        a, b, radii, caps = self._queries[side]
        displacement = data.geom_xpos[a] - data.geom_xpos[b]
        squared = np.einsum("ij,ij->i", displacement, displacement)
        if not np.isfinite(squared).all() or not np.isfinite(required) or required < 0:
            raise ValueError("Invalid arm geometry or clearance")
        result = []
        for i in np.flatnonzero(squared <= (radii + required) ** 2):
            first, second = int(a[i]), int(b[i])
            points = np.empty(6)
            gap = mj.mj_geomDistance(self.m, data, first, second, required + 0.01, points)
            if not np.isfinite(gap):
                raise ValueError("Invalid arm separation")
            margin = min(required, caps[i])
            if gap < margin:
                if not np.isfinite(points).all():
                    raise ValueError("Invalid closest points for arm separation")
                result.append(Separation(first, second, gap, points, margin))
        return result

    def require_clearance(self, violations, *, planning):
        if not violations:
            return
        workspace = limits.workspace
        planned = workspace.planned_clearance_m
        measured = workspace.measured_clearance_m
        use_planned = planning and planned >= measured
        key = "planned_clearance_m" if use_planned else "measured_clearance_m"
        source = "Planned joints" if planning else "Measured joints"
        configured = planned if use_planned else measured
        lines = [f"{source} | limits.workspace.{key} = {configured:g} m ({1000 * configured:.3f} mm)."]
        if planned < measured:
            lines.append(
                f"limits.workspace.planned_clearance_m = {planned:g} m is below the execution "
                f"minimum. Preflight uses {1000 * measured:.3f} mm."
            )
        for a, b, gap, _, required in sorted(violations, key=lambda pair: pair.gap - pair.required):
            obstacle = "table " if self.table in (a, b) else ""
            lines.append(
                f"Insufficient {obstacle}clearance between {collision_part(self.m, a)} "
                f"and {collision_part(self.m, b)}. Gap {1000 * gap:.3f} mm, "
                f"required {1000 * required:.3f} mm, short by {1000 * (required - gap):.3f} mm."
            )
            if required < configured:
                lines.append("The model's neutral spacing limits the required gap for this pair.")
        raise ClearanceError("\n".join(lines))

    def check(self, data, clearance, *, planning=False):
        """Check all arm contacts and the margin on planned or measured FK."""
        for index, (a, b) in enumerate(data.contact.geom):
            if (a in self.arm_set and b in self.robot) or (b in self.arm_set and a in self.robot):
                raise ClearanceError(
                    f"Modeled self-contact between {collision_part(self.m, a)} and "
                    f"{collision_part(self.m, b)} (signed gap {1000 * data.contact.dist[index]:.2f} mm)."
                )
        self.require_clearance(self.violations(data, clearance), planning=planning)
