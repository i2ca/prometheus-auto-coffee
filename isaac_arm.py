"""Unitree fixed-base G1 + Dex3 plant for the isolated Isaac Sim worker.

The USD and the PhysX settings follow UnifoLM-WLA-Prometheus/lw_cafe/robo_unitree.py.
Use the shared station's gains, frame convention and joint order. There is no
Isaac Lab task policy, IK or object state in this module.
"""

from pathlib import Path

import numpy as np

from robot_signals import ARM_KD, ARM_KP, bounded_gravity, finite_array

_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
_HAND = tuple(
    "hand_" + n
    for n in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
)
_SIDES = ("left", "right")
JOINTS = (
    *(f"{side}_{axis}_joint" for side in _SIDES for axis in _LEG),
    *(f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")),
    *(f"{side}_{axis}_joint" for side in _SIDES for axis in _ARM + _HAND),
)
_ARMS = np.r_[15:22, 29:36]
_PASSIVE = 20
_ONE = np.zeros(1, dtype=np.int32)


def _order(names):
    """Index a PhysX sample in the controller's waist, arm, Dex3 order."""
    if len(names) != len(JOINTS) or set(names) != set(JOINTS):
        raise RuntimeError("Expected a 43-joint G1 with both Dex3 hands")
    return np.array([names.index(n) for n in JOINTS])


def _configure_drives(root, rest):
    from pxr import UsdPhysics

    # The finger regulator in the adapter limits the proportional error
    # before the target reaches the 1.5 / 0.2 v3 Dex3 position drives.
    kp = np.r_[np.full(12, 1200), 300, 100, 300, np.tile(np.r_[ARM_KP, np.full(7, 1.5)], 2)]
    kd = np.r_[np.full(12, 40), 3, 4, 3, np.tile(np.r_[ARM_KD, np.full(7, 0.2)], 2)]
    kp[_PASSIVE] = kd[_PASSIVE] = 0
    for i, name in enumerate(JOINTS):
        prim = root.GetChild("joints").GetChild(name)
        if not prim or not prim.IsA(UsdPhysics.RevoluteJoint):
            raise RuntimeError(f"Unitree USD is missing the revolute joint {name}")
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        # USD angular drives use degrees. PhysX tensors use radians.
        drive.CreateStiffnessAttr().Set(float(np.deg2rad(kp[i])))
        drive.CreateDampingAttr().Set(float(np.deg2rad(kd[i])))
        angle = float(np.rad2deg(rest[i]))
        drive.CreateTargetPositionAttr().Set(angle)
        state = prim.GetAttribute("state:angular:physics:position")
        if state:
            state.Set(angle)
        if i == _PASSIVE:
            # Mechanical stop on the left wrist pitch. No drive or feedforward.
            joint = UsdPhysics.RevoluteJoint(prim)
            joint.CreateLowerLimitAttr().Set(angle - np.rad2deg(0.002))
            joint.CreateUpperLimitAttr().Set(angle + np.rad2deg(0.002))
            drive.CreateMaxForceAttr().Set(0.0)


def _configure_links(root):
    from pxr import Gf, PhysxSchema, Usd, UsdPhysics, UsdShade

    articulation = PhysxSchema.PhysxArticulationAPI.Apply(root.GetChild("root_joint"))
    articulation.CreateEnabledSelfCollisionsAttr().Set(False)
    articulation.CreateSolverPositionIterationCountAttr().Set(8)
    articulation.CreateSolverVelocityIterationCountAttr().Set(4)
    articulation.CreateSleepThresholdAttr().Set(0.0)

    pads = UsdShade.Material.Define(root.GetStage(), "/World/Dex3Pads")
    material = UsdPhysics.MaterialAPI.Apply(pads.GetPrim())
    material.CreateStaticFrictionAttr().Set(2.0)
    material.CreateDynamicFrictionAttr().Set(2.0)
    material.CreateRestitutionAttr().Set(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(pads.GetPrim()).CreateFrictionCombineModeAttr().Set("max")

    for link in root.GetChildren():
        if not link.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(link)
        rigid.CreateDisableGravityAttr().Set(False)
        rigid.CreateLinearDampingAttr().Set(0.0)
        rigid.CreateAngularDampingAttr().Set(0.0)
        rigid.CreateMaxDepenetrationVelocityAttr().Set(1.0)
        name = link.GetName()
        if name.endswith("_hand_camera_base_link"):
            # Match the wrist camera payload used by real_motion.arm_gravity.
            # The camera base frame starts at (41.5, +/-3, 0) mm on the wrist.
            payload = UsdPhysics.MassAPI(link)
            payload.CreateMassAttr().Set(0.15)
            y = 0.003 if name.startswith("right") else -0.003
            payload.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0085, y, 0.04))
            payload.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(0.0001))
        if "_hand_" not in name and "_wrist_yaw" not in name:
            continue
        for prim in Usd.PrimRange(link):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            shape.CreateContactOffsetAttr().Set(0.0005)
            shape.CreateRestOffsetAttr().Set(0.0)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                pads, UsdShade.Tokens.strongerThanDescendants, "physics"
            )


class Arm:
    """One stationary pelvis with two independent seven-axis arms and hands."""

    path = "/World/Robot"
    torso_path = path + "/torso_link"

    def __init__(self, stage, robot_path: Path, rest):
        self.rest = finite_array(rest, (43,)).copy()
        root = stage.DefinePrim(self.path, "Xform")
        root.GetReferences().AddReference(str(Path(robot_path).resolve(strict=True)))
        if not root.GetChild("root_joint") or not root.GetChild("pelvis"):
            raise RuntimeError("Expected the fixed-base Unitree G1 USD")
        _configure_drives(root, self.rest)
        _configure_links(root)

    def initialize(self):
        """Bind after World.reset(). This is the only assignment of joint state."""
        import omni.physics.tensors as tensors

        self._simulation = tensors.create_simulation_view("numpy")
        self._bind(self._simulation.create_articulation_view(self.path + "/root_joint"))

    def _bind(self, view):
        if view.count != 1 or not view.shared_metatype.fixed_base:
            raise RuntimeError("Expected one fixed-base PhysX articulation")
        self._view = view
        self._order = _order(list(view.shared_metatype.dof_names))
        self._native = np.argsort(self._order)
        self._arm_indices = self._order[_ARMS]
        self._support_indices = self._order[np.r_[0:12, 13:15]]
        rest = self.rest[self._native].astype(np.float32)[None, :]
        # Armature and Coulomb / viscous loss in SI units, matched to the
        # shared G1 model and the 0.03 Nm Dex3 friction used in SimBody.
        friction = np.full((1, len(JOINTS), 3), 0.05, dtype=np.float32)
        friction[:, :, :2] = 0.20
        friction[:, self._order[[20, 21, 34, 35]], :2] = 0.10
        friction[:, self._order[np.r_[22:29, 36:43]], :2] = 0.03
        view.set_dof_friction_properties(friction, _ONE)
        view.set_dof_armatures(np.full_like(rest, 0.01), _ONE)
        view.set_dof_positions(rest, _ONE)
        view.set_dof_velocities(np.zeros_like(rest), _ONE)
        self._ff = np.zeros_like(rest)
        self.apply(self.rest)

    def apply(self, target, gravity=None):
        """Renew drive targets and gravity feedforward for one physics step."""
        q = finite_array(target, (43,))[self._native].astype(np.float32)
        q[self._order[_PASSIVE]] = self.rest[_PASSIVE]
        view = self._view
        support = finite_array(view.get_gravity_compensation_forces()[0], (43,))
        self._ff[0, self._support_indices] = support[self._support_indices]
        self._ff[0, self._arm_indices] = (
            bounded_gravity(support[self._arm_indices])
            if gravity is None
            else finite_array(gravity, (14,))
        )
        self._ff[0, self._order[_PASSIVE]] = 0.0
        view.set_dof_position_targets(q[None, :], _ONE)
        view.set_dof_actuation_forces(self._ff, _ONE)

    def state(self):
        """Return independent encoder and solver effort samples in engine order."""
        view = self._view
        pos = view.get_dof_positions()[0, self._order]
        vel = view.get_dof_velocities()[0, self._order]
        torque = view.get_dof_projected_joint_forces()[0, self._order]
        # The mechanical reaction at the stop is not powered motor effort.
        torque[_PASSIVE] = 0
        return tuple(finite_array(a, (43,)) for a in (pos, vel, torque))
