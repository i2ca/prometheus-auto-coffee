"""Stage 1 only. Plan from measured G1 joints, then stream bounded right-arm targets."""

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event

import numpy as np
from scipy.spatial.transform import Rotation

from engine import ARM, HAND, Kinematics, build, min_jerk, mj
from motion_control import execute
from pickup_primitives import PICKUP_CAPABILITIES, WRIST_HEIGHT_MM, check_pickup
from rim_fit import supported_mug_size
from robot_limits import limits
from robot_signals import contact_kpa, hand_bounds

# The legacy physical trial expects 'gravacao'. Shadow starts at the measured joints.
START_LEFT = np.array([-0.7454, 1.0384, 0.3919, 0.8143, -0.0516, -0.1821, 0.1864])
START_RIGHT = np.array([-0.7381, -1.0468, -0.388, 0.8155, 0.0462, -0.1853, -0.1786])
# Rest from pose_partida_dex1.json with both shoulders slightly farther
# out to leave room for the open thumbs beside the hips.
REST_LEFT = np.array([0.291, 0.275, -0.0297, 0.9824, 0.0453, 0.0634, -0.0207])
REST_RIGHT = np.array([0.2923, -0.275, 0.0289, 0.9804, -0.0503, 0.0711, 0.0115])
# right_inicial, distinct from both right_descanso and right_gravacao.
INITIAL_RIGHT = np.array([-0.6548, -0.9813, -0.4578, 0.2102, 0.5181, 0.3709, 1.0987])
INITIAL_LEFT = np.array([-0.5272, 0.8661, 0.5403, 0.093, -0.6121, 0.5529, -0.9126])
RIGHT = ARM["right"]
DEX = HAND["right"]
PERIOD = 0.02
BENCH_FIELDS = {"table_z_m", "mug_height_m", "mug_diameter_m", "contact_kpa"}
ARM_JOINTS = ("shoulder pitch", "shoulder roll", "shoulder yaw", "elbow",
              "wrist roll", "wrist pitch", "wrist yaw")


@dataclass(frozen=True)
class BenchSetup:
    table_z_m: float
    mug_height_m: float
    mug_diameter_m: float
    contact_kpa: float | None
    shadow_contact_kpa: float | None = None

    @property
    def prometheus_mug(self):
        return (self.table_z_m, self.mug_height_m, self.mug_diameter_m) == (0.058, 0.083, 0.070)

    def supports_geometry(self, *, shadow):
        if self.prometheus_mug:
            return True
        min_table_z, max_table_z = limits.workspace.table_z_m
        if shadow:
            max_table_z = limits.workspace.shadow_max_table_z_m
        return (min_table_z <= self.table_z_m <= max_table_z
                and supported_mug_size(self.mug_height_m, self.mug_diameter_m, shadow=shadow))

    @classmethod
    def load(cls, path, *, observation=False):
        values = json.loads(Path(path).expanduser().read_text())
        candidate = values.pop("shadow_contact_kpa", None) if isinstance(values, dict) else None
        if candidate is not None and (
            not observation or values.get("contact_kpa") is not None
            or type(candidate) not in (int, float) or not np.isfinite(candidate) or candidate <= 0
        ):
            raise ValueError("A positive shadow_contact_kpa requires Shadow mode and null contact_kpa")
        if (
            not isinstance(values, dict)
            or set(values) != BENCH_FIELDS
            or any(type(v) not in (int, float) or not np.isfinite(v)
                   for key, v in values.items()
                   if not (observation and key == "contact_kpa" and v is None))
        ):
            raise ValueError(
                "Supply measured table_z_m, mug_height_m, mug_diameter_m and contact_kpa"
            )
        b = cls(**values, shadow_contact_kpa=candidate)
        if not (
            b.supports_geometry(shadow=observation)
            and (b.contact_kpa is None and observation or b.contact_kpa is not None and b.contact_kpa > 0)
        ):
            raise ValueError(
                "Outside the supported workbench or mug geometry, or invalid tactile threshold"
            )
        return b


def right_at_rest(state):
    # Match the panel's shoulder pitch, roll and elbow test on the right side.
    errors = np.abs((state.q[RIGHT] - REST_RIGHT)[[0, 1, 3]])
    return bool(np.max(errors) < limits.posture.shadow_rest_rad)


def pickup_start_readings(state):
    return dict(
        shoulder_error_rad=float(abs(state.q[RIGHT][0] - INITIAL_RIGHT[0])),
        shoulder_limit_rad=limits.posture.initial_right_rad[0],
        finger_speed_rad_s=float(np.max(np.abs(state.dq[DEX]))),
        finger_limit_rad_s=limits.posture.initial_finger_speed_rad_s,
    )


def right_pose(state):
    """Classify the measured arm. Never substitute the preset for joint feedback."""
    if np.all(np.abs(state.q[RIGHT] - INITIAL_RIGHT) <= limits.posture.initial_right_rad):
        return "initial"
    if np.max(np.abs(state.q[RIGHT] - REST_RIGHT)) <= limits.posture.rest_rad:
        return "rest"
    return "other"


def start_pose_issues(state, *, shadow=False, initial_pose=False, check_support=False):
    """Use the same measured pose criteria in the console and the planner."""
    issues = []
    pose = limits.posture
    for label, angles, limit in (("waist", state.q[12:15], pose.waist_rad),
                                 ("base tilt", state.rpy[:2], pose.base_tilt_rad)):
        error = np.max(np.abs(angles))
        if error > limit:
            issues.append(f"{label} {error:.3f} rad (limit {limit:g})")
    if initial_pose:
        if check_support:
            # Joint 20 stays passive, but is still monitored for motion.
            left_error = np.abs(state.q[15:22] - INITIAL_LEFT)
            left_error[20 - 15] = 0
            j = int(left_error.argmax())
            if left_error[j] > pose.initial_left_rad:
                issues.append(f"left {ARM_JOINTS[j]} off by {left_error[j]:.3f} rad")
        errors = np.abs(state.q[RIGHT] - INITIAL_RIGHT)
        i = np.argmax(errors - pose.initial_right_rad)
        if errors[i] > pose.initial_right_rad[i]:
            issues.append(f"initial pose required, right {ARM_JOINTS[i]} off by {errors[i]:.4f} rad "
                          f"(limit {pose.initial_right_rad[i]:.3f})")
        speed = np.max(np.abs(state.dq[DEX]))
        if speed > pose.initial_finger_speed_rad_s:
            issues.append(
                f"right fingers moving at {speed:.4f} rad/s "
                f"(limit {pose.initial_finger_speed_rad_s:.3f})"
            )
    elif not shadow:
        for side, angles, target in (("left", state.q[15:22], START_LEFT), ("right", state.q[RIGHT], START_RIGHT)):
            errors = np.abs(angles - target)
            i = np.argmax(errors)
            if errors[i] > pose.recording_rad:
                issues.append(
                    f"{side} {ARM_JOINTS[i]} off by {errors[i]:.3f} rad (limit {pose.recording_rad:g})"
                )
    if np.max(np.abs(state.dq[12:36])) > pose.upper_body_speed_rad_s:
        issues.append("upper body moving")
    if shadow and not initial_pose and right_at_rest(state):
        if np.max(np.abs(state.dq[DEX])) > pose.shadow_finger_speed_rad_s:
            issues.append("right fingers moving")
        return issues
    hand = state.q[DEX]
    if (
        np.max(np.abs(hand - np.clip(hand, *hand_bounds()))) > pose.hand_margin_rad
        or np.max(np.abs(hand[2:])) > pose.finger_opening_rad
    ):
        issues.append("check right hand opening")
    return issues


def check_pose(state, *, shadow=False, initial_pose=False, check_support=False):
    issues = start_pose_issues(state, shadow=shadow, initial_pose=initial_pose, check_support=check_support)
    if issues:
        raise RuntimeError(("Check measured pose. " if shadow or initial_pose else "Recording pose required. ")
                           + ". ".join(issues))


def unchanged(start, current):
    capture = limits.capture
    if (
        np.max(np.abs(current.q[12:15] - start.q[12:15])) > capture.waist_drift_rad
        or np.max(np.abs(current.rpy - start.rpy)) > capture.imu_drift_rad
        or np.max(np.abs(current.q[15:] - start.q[15:])) > capture.upper_body_drift_rad
        or np.max(np.abs(current.q[:12] - start.q[:12])) > capture.leg_drift_rad
    ):
        raise RuntimeError("Robot moved after capture. Locate the mug again.")


@dataclass
class Segment:
    label: str
    samples: np.ndarray
    duration: float
    kind: str
    times: np.ndarray | None = None

    def at(self, fraction):
        fraction = np.clip(fraction, 0, 1)
        if self.times is not None:
            t = np.interp(fraction * self.duration, self.times, np.arange(len(self.samples)))
        else:
            t = fraction * (len(self.samples) - 1)
        i = min(len(self.samples) - 2, int(t))
        return self.samples[i] + (t - i) * (self.samples[i + 1] - self.samples[i])


class _PickupPort:
    """Resolve primitives relative to the mug base, then preflight in pelvis axes.

    The port has no robot connection. The shared interpreter visits a fully
    validated batch once, before any operator challenge can be issued.
    """

    capabilities = PICKUP_CAPABILITIES

    def __init__(self, plan, base):
        self.plan = plan
        self.base = base
        self.labels = iter(("Open the right hand", "Lower the hand beside the mug",
                            "Position the fingers around the mug", "Close all three fingers",
                            "Lift the mug"))

    def origin(self, frame):
        return np.zeros(3)  # The only permitted anchor is the measured mug base.

    def wrist(self, side):
        # Begin the shift at the FK solution of the last commanded pose.
        # All permitted wrist rotations are upright in table coordinates.
        p, _ = self.plan.pose(side)
        return self.plan.table_basis.T @ (p - self.base), np.eye(3)

    def move(self, command, target):
        p, rotation = target.position, target.rotation
        if p is not None:
            p = self.base + self.plan.table_basis @ p
            rotation = self.plan.table_basis @ rotation
        self.plan.move(command.side, p, rotation, target.hand, command.seconds, next(self.labels))

    def maintain(self, command):
        self.plan.wait(command.seconds, "Hold the mug steady")


def _robot_and_table(xml):
    """Remove all coffee objects from the local kinematics model before compilation."""
    world = xml.find("worldbody")
    for body in world.findall("body"):
        if body.get("name") not in ("pelvis", "mesa"):
            world.remove(body)


def arm_kinematics():
    model = Kinematics(build(configure=_robot_and_table))
    m = model.m
    # Align the MJCF waist and shoulders with g1_body29_hand14.urdf.
    m.body("waist_roll_link").pos[2] = 0.044
    m.body("torso_link").pos[2] = 0
    for side in ("left", "right"):
        m.body(side + "_shoulder_pitch_link").pos[2] = 0.24778
    return model


def arm_gravity(model, state, left, right):
    m, d = model.m, model.d
    # Same IMU convention and wrist camera payload as the WLA executor.
    m.opt.gravity[:] = Rotation.from_euler("xy", state.rpy[:2]).inv().apply([0, 0, -9.81])
    d.qpos[:43] = state.q
    d.qpos[ARM["left"]] = left
    d.qpos[RIGHT] = right
    d.qvel[:] = 0
    mj.mj_forward(m, d)
    tau = d.qfrc_bias.copy()
    for side in ("left", "right"):
        body = d.body(f"{side}_wrist_yaw_link")
        point = body.xpos + body.xmat.reshape(3, 3) @ [0.05, 0, 0.04]
        mj.mj_applyFT(m, d, -0.15 * m.opt.gravity, np.zeros(3), point, body.id, tau)
    tau[20] = 0.0
    return np.r_[tau[15:22], tau[RIGHT]]


class MugPlan:
    """Convert a constrained pickup into a preflighted joint trajectory.

    MuJoCo provides FK, inverse kinematics, geometric checks and gravity only.
    No simulator steps, simulated object poses or simulator torques are sent.
    """

    def __init__(self, initial, xy, bench, *, shadow=False, primitives=None, table_offset_mm=None,
                 cancelled=None):
        self.shadow = shadow
        if not bench.supports_geometry(shadow=shadow):
            raise ValueError("Unsupported table height or mug dimensions for this plan")
        check_pickup(primitives, bench.mug_diameter_m)
        check_pose(initial, shadow=shadow, initial_pose=True, check_support=not shadow)
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected two finite coordinates for the mug rim center")
        x, y = xy
        self.start = initial
        if table_offset_mm is not None:
            if not shadow and not bench.prometheus_mug:
                raise ValueError("Level-table execution requires the verified mug profile")
            up = Rotation.from_euler("xy", initial.rpy[:2]).as_matrix()[2]
            local_z = (table_offset_mm / 1000 - up[:2] @ xy) / up[2]
            z0, z1 = limits.workspace.level_table_z_m
            if not z0 <= local_z <= z1 or up[2] < limits.workspace.min_table_normal_z:
                raise ValueError("Level table outside the modeled pickup range")
            bench = replace(bench, table_z_m=float(local_z))
        self.bench = bench
        self.segments = []
        self.closing = False
        self.model = model = arm_kinematics()
        m = model.m
        table = m.body("pelvis").pos[2] + bench.table_z_m
        self.table_basis = np.eye(3)
        self.table_point = np.array([x, y, table])
        self.table = m.geom("tampo").id
        m.body("mesa").pos[2] = table - m.geom_size[self.table, 2]
        if table_offset_mm is not None:
            # Put the upper face through the measured point under the rim.
            # Account for pelvis tilt along the entire approach to the mug.
            rotation = Rotation.align_vectors(up[None, :], np.array([[0., 0., 1.]]))[0]
            self.table_basis = rotation.as_matrix()
            m.body("mesa").quat[:] = np.roll(rotation.as_quat(), 1)
            center = m.body("mesa").pos
            top = center + up * m.geom_size[self.table, 2]
            center[2] += up @ (self.table_point - top) / up[2]
        # Update constant transforms after changing the static table body.
        mj.mj_setConst(m, model.d)
        model.q[:] = initial.q
        model.q[DEX] = np.clip(initial.q[DEX], *hand_bounds())
        lo, hi = m.jnt_range[RIGHT].T
        if np.any((initial.q[RIGHT] < lo) | (initial.q[RIGHT] > hi)):
            raise ValueError("Measured right arm outside model joint limits")
        self.hand_geoms = {
            i
            for i, b in enumerate(m.geom_bodyid)
            if m.geom_contype[i]
            and m.body(b).name.startswith(("right_wrist", "right_hand", "right_elbow"))
        }
        self.robot_geoms = {
            i for i, b in enumerate(m.geom_bodyid) if m.body_rootid[b] == m.body("pelvis").id
        }
        self.close_height_mm = WRIST_HEIGHT_MM
        self.height_samples = []
        # Follow gravity from the observed rim to the mug base. Interpret
        # Astra's validated offsets in the measured tabletop frame.
        normal = self.table_basis[:, 2]
        base = self.table_point + bench.mug_height_m * (np.array([0., 0., 1.]) / normal[2] - normal)
        self._primitives = execute(_PickupPort(self, base), [c.as_dict() for c in primitives],
                                   cancelled if cancelled is not None else Event())
        if [s.kind for s in self.segments] != ["reach", "reach", "reach", "close", "lift", "hold"]:
            raise ValueError("Unexpected mug skill sequence")
        # The last bounded hold keeps the raised arm and closed fingers at
        # their lift targets. Moving the mug elsewhere is a separate task.
        self.duration = sum(s.duration for s in self.segments)
        if self.duration > limits.motion.duration_s:
            raise ValueError("Arm path exceeds the trial duration budget")

    @property
    def primitives(self):
        return self._primitives

    @staticmethod
    def _speed_caps():
        return np.repeat([limits.motion.arm_speed_rad_s, limits.motion.hand_speed_rad_s], 7)

    def pose(self, side):
        return self.model.pose(side)

    def check_geometry(self, q, clearance):
        m, d = self.model.m, self.model.d
        d.qpos[:43] = q
        mj.mj_fwdPosition(m, d)
        for i, j in d.contact.geom:
            if (
                i in self.robot_geoms
                and j in self.robot_geoms
                and (i in self.hand_geoms or j in self.hand_geoms)
            ):
                raise ValueError("Robot self-contact in the arm model")
        for g in self.hand_geoms:
            gap = mj.mj_geomDistance(m, d, g, self.table, max(0.02, clearance), None)
            if gap < clearance:
                link = m.body(m.geom_bodyid[g]).name
                raise ValueError(f"Insufficient table clearance for {link}. "
                                 f"Gap {1000 * gap:.1f} mm, required {1000 * clearance:.1f} mm.")

    def move(self, side, p=None, R=None, hand=None, sec=1.0, action=""):
        if side != "right":
            raise ValueError("Only the right hand is supported")
        model = self.model
        motion = limits.motion
        p0, r0 = model.pose(side)
        h0 = model.q[DEX].copy()
        delta = Rotation.from_matrix(R @ r0.T).as_rotvec() if R is not None else np.zeros(3)
        kind = "lift" if self.closing else "reach"
        if p is None:
            kind = "close"
            self.closing = True
        samples = []
        for fraction in np.linspace(0, 1, 81):
            t = min_jerk(fraction)
            if p is not None:
                point = p0 + (p - p0) * t
                rot = Rotation.from_rotvec(t * delta).as_matrix() @ r0
                model.q[RIGHT], _ = model.solve(side, point, rot)
                measured, r = model.pose(side)
                if (
                    np.linalg.norm(point - measured) > motion.ik_position_error_m
                    or np.linalg.norm(rot - r) > motion.ik_rotation_error
                ):
                    raise ValueError(
                        "Unreachable right wrist pose for this bench and mug. "
                        "Check the measured height, calibration and mug placement."
                    )
            if hand is not None:
                model.q[DEX] = h0 + t * (hand - h0)
            self.check_geometry(model.q, limits.workspace.planned_clearance_m)
            if kind == "close" and not samples:
                self.planned_heights = self.hand_heights()
            samples.append(model.q[29:43].copy())
        q = np.array(samples)
        lo, hi = hand_bounds()
        if not np.isfinite(q).all() or np.any(q[:, 7:] < lo - 1e-9) or np.any(q[:, 7:] > hi + 1e-9):
            raise ValueError("Unsafe hand target")
        q[:, 7:] = np.clip(q[:, 7:], lo, hi)
        # Keep every waypoint. Each interval must allow enough time for its
        # fastest joint. During the unloaded approach, shorter steps need not
        # take as long as the longest one. Retain the eased starts and stops.
        speeds = self._speed_caps()
        required = np.max(np.abs(np.diff(q, axis=0)) / speeds, axis=1)
        if kind == "reach":
            # Scale the speed-limited approach relative to the fastest approved pose.
            fastest = motion.pose_seconds[0]
            minimum = max(fastest / len(required), motion.reach_interval_fraction * required.max())
            times = np.r_[0, np.cumsum(np.maximum(required, minimum))]
            times *= max(1.0, sec / fastest)
            self.segments.append(Segment(action, q, float(times[-1]), kind, times))
        else:
            duration = max(sec, float(required.max()) * len(required))
            self.segments.append(Segment(action, q, duration, kind))

    def wait(self, sec, action):
        duration = max(sec, limits.motion.min_hold_s)
        self.segments.append(Segment(action, np.tile(self.model.q[29:43], (2, 1)), duration, "hold"))

    def hand_heights(self):
        """Read FK immediately after check_geometry, before gravity replaces the arm angles."""
        d = self.model.d
        normal = self.table_basis[:, 2]
        return {name: round(float((d.body(link).xpos - self.table_point) @ normal * 1000), 2)
                for name, link in (("wrist_mm", "right_wrist_yaw_link"),
                                   ("index_base_mm", "right_hand_index_0_link"),
                                   ("middle_base_mm", "right_hand_middle_0_link"))}

    def gravity(self, state, target):
        return arm_gravity(self.model, state, state.q[15:22], target[:7])


class MotionTrace:
    """Record the finite trajectory only. The subsequent hold has no time bound."""

    def __init__(self):
        self.rows = []

    def record(self, stamp, kind, state, target, gravity, pads):
        # Both adapters return independent snapshots. Targets are fresh arrays.
        self.rows.append((stamp, kind, state, target, gravity, pads))

    def save(self, path):
        if not self.rows:
            return
        times, phases, states, targets, gravity, pads = zip(*self.rows)
        np.savez(
            path,
            elapsed_s=np.asarray(times) - times[0],
            phase=phases,
            q_rad=[s.q for s in states],
            dq_rad_s=[s.dq for s in states],
            imu_rpy_rad=[s.rpy for s in states],
            pressure_pa=[s.pressure for s in states],
            contact_kpa=[p if p is not None else (np.nan, np.nan) for p in pads],
            requested_right_rad=targets,
            requested_gravity_nm=gravity,
        )


def opposing_pads(reference, pressure):
    """Pressure above the unloaded baseline in the thumb and opposing fingers."""
    signal = contact_kpa(reference, pressure)
    return [float(signal[:2].max()), float(signal[2:6].max())]


def _feedback(plan, bridge, kind, baseline):
    """Check a fresh body sample on every cycle, including between tasks."""
    current = bridge.read()
    motion = limits.motion
    if np.max(np.abs(current.q[15:22] - plan.start.q[15:22])) > motion.left_arm_drift_rad:
        raise RuntimeError("Left arm moved during pickup")
    if (
        np.max(np.abs(current.q[12:15] - plan.start.q[12:15])) > motion.waist_drift_rad
        or np.max(np.abs(current.rpy - plan.start.rpy)) > motion.imu_drift_rad
        or np.max(np.abs(current.q[:12] - plan.start.q[:12])) > motion.leg_drift_rad
    ):
        raise RuntimeError("Base or waist moved during pickup")
    if current.pressure is None:
        raise RuntimeError("Dex3 pressure feedback lost")
    pads = opposing_pads(baseline, current.pressure) if baseline is not None else None
    if kind == "reach" and pads is not None and max(pads) >= plan.bench.contact_kpa:
        raise RuntimeError("Unexpected contact before closing the hand")
    if kind in ("lift", "hold") and (pads is None or min(pads) < plan.bench.contact_kpa):
        raise RuntimeError("Opposing finger contact lost")
    plan.check_geometry(current.q, limits.workspace.measured_clearance_m)
    return current, pads


def _send_target(plan, bridge, guard, current, target):
    gravity = plan.gravity(current, target)
    guard()
    bridge.send(target[:7], target[7:], gravity=gravity)
    return gravity


def maintain_target(plan, bridge, guard, report, baseline):
    """Continue the approved endpoint on the same servo thread until stopped.

    Only run immediately after run_trial. Keep the requested finger closure,
    even when the object prevents the encoders from reaching those angles.
    The caller handles a stop request or fault and owns the stop latch.
    """
    if plan.shadow or not bridge.armed or plan.segments[-1].kind != "hold":
        raise RuntimeError("A live final hold is required.")
    target = plan.segments[-1].at(1.0)
    while True:
        guard()
        now = time.monotonic()
        current, pads = _feedback(plan, bridge, "hold", baseline)
        _send_target(plan, bridge, guard, current, target)
        report(contact_kpa=pads)
        time.sleep(max(0, PERIOD - (time.monotonic() - now)))


def run_trial(plan, bridge, guard, report, *, capture=None, trace=None, guide=None):
    """Stream the finite pickup trajectory and return its unloaded pressure baseline.

    Successful execution leaves the bridge armed for maintain_target. The
    owner must latch a stop on faults, cancellation or session shutdown.
    """
    if plan.shadow:
        raise RuntimeError("A Shadow plan cannot be executed.")
    if plan.bench.contact_kpa is None:
        raise RuntimeError("A validated Dex3 contact threshold is required.")
    check_pickup(plan.primitives, plan.bench.mug_diameter_m)
    guard()
    current = bridge.read()
    check_pose(current, initial_pose=True, check_support=True)
    unchanged(plan.start, current)
    contact_kpa(current.pressure, current.pressure)
    current = bridge.arm()
    unchanged(plan.start, current)
    check_pose(current, initial_pose=True, check_support=True)
    motion = limits.motion
    tactile = limits.contact
    guide_sent = False
    done = 0
    history = []
    reference = None
    contact_since = None
    contact_count = 0
    last_hand = None
    for segment in plan.segments:
        first_sample = True
        sampled = False
        start = time.monotonic()
        last = start
        elapsed = 0
        while True:
            guard()
            now = time.monotonic()
            if now - start > segment.duration + motion.segment_timeout_margin_s:
                raise RuntimeError("Motion segment timed out")
            elapsed = min(elapsed + min(now - last, motion.max_step_s), segment.duration)
            last = now
            target = segment.at(elapsed / segment.duration)
            current, pads = _feedback(plan, bridge, segment.kind, reference)
            if segment is plan.segments[0] and elapsed > segment.duration - tactile.baseline_window_s:
                if current.hand_time != last_hand:
                    history.append(current.pressure)
                    last_hand = current.hand_time
            if segment.kind == "close":
                if pads is None or min(pads) < plan.bench.contact_kpa:
                    contact_since = None
                    contact_count = 0
                elif current.hand_time != last_hand:
                    contact_since = contact_since or now
                    contact_count += 1
                    last_hand = current.hand_time
            # Ask on the first approach, without waiting. The first closing
            # target is forbidden until the current trial has a positive vote.
            if guide and (segment.kind == "reach" or (segment.kind == "close" and first_sample)):
                request = not guide_sent and segment is plan.segments[0] and elapsed >= 0.55 * segment.duration
                guide(state=current, request=request, closing=segment.kind == "close")
                guide_sent |= request
            if segment.kind in ("close", "lift", "hold") and first_sample:
                first_sample = False
                sample = dict(phase=segment.kind, **plan.hand_heights(),
                              q_rad=current.q.tolist(), contact_kpa=pads)
                plan.height_samples.append(sample)
            # Only retain snapshots here. Model assessment runs outside the servo.
            if capture is not None and not sampled and (
                (segment.kind == "close" and elapsed >= segment.duration - 0.12)
                or (segment.kind == "hold" and elapsed >= 0.5)
            ):
                capture(segment.kind, current, pads)
                sampled = True
            gravity = _send_target(plan, bridge, guard, current, target)
            if trace is not None:
                trace.record(now, segment.kind, current, target, gravity, pads)
            report(step=segment.label, progress=(done + elapsed) / plan.duration, contact_kpa=pads,
                   close_heights=plan.height_samples[0] if plan.height_samples else None)
            if elapsed >= segment.duration:
                # Allow a short settle at the endpoint, still holding the deadman.
                if np.max(np.abs(current.q[RIGHT] - target[:7])) < motion.arm_settle_rad:
                    if segment is plan.segments[0]:
                        hand_error = np.max(np.abs(current.q[DEX] - target[7:]))
                        if (
                            len(history) < tactile.baseline_samples
                            or hand_error > tactile.baseline_hand_error_rad
                        ):
                            raise RuntimeError("Could not establish an open-hand tactile baseline")
                        reference = np.median(history, axis=0)
                        contact_kpa(reference, current.pressure)
                    if segment.kind == "close":
                        if not (
                            contact_count >= tactile.sustained_samples
                            and contact_since is not None
                            and now - contact_since >= tactile.sustained_s
                        ):
                            raise RuntimeError(
                                "No sustained thumb and finger contact. Lift cancelled."
                            )
                    # The next segment or supervised hold continues at this target.
                    time.sleep(max(0, PERIOD - (time.monotonic() - now)))
                    break
            time.sleep(max(0, PERIOD - (time.monotonic() - now)))
        done += segment.duration
    return reference
