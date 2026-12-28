"""Stage 1 only. Plan from measured G1 joints, then stream bounded right-arm targets."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import skills
from engine import ARM, HAND, Sim, min_jerk, mj
from real_bridge import HAND_MAX, HAND_MIN, contact_kpa

# The team's 'gravacao' pose (pose_partida_dex1.json). This code never moves to it.
START_LEFT = np.array([-0.7454, 1.0384, 0.3919, 0.8143, -0.0516, -0.1821, 0.1864])
START_RIGHT = np.array([-0.7381, -1.0468, -0.388, 0.8155, 0.0462, -0.1853, -0.1786])
RIGHT = ARM["right"]
DEX = HAND["right"]
PERIOD = 0.02


@dataclass(frozen=True)
class BenchSetup:
    table_z_m: float
    mug_height_m: float
    mug_diameter_m: float
    contact_kpa: float

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).expanduser().read_text())
        if (
            not isinstance(values, dict)
            or set(values) != set(cls.__annotations__)
            or any(type(v) not in (int, float) or not np.isfinite(v) for v in values.values())
        ):
            raise ValueError(
                "Supply measured table_z_m, mug_height_m, mug_diameter_m and contact_kpa"
            )
        b = cls(**values)
        if not (
            -0.10 <= b.table_z_m <= 0.02
            and 0.085 <= b.mug_height_m <= 0.095
            and 0.078 <= b.mug_diameter_m <= 0.082
            and b.contact_kpa > 0
        ):
            raise ValueError(
                "Outside the supported workbench or mug geometry, or invalid tactile threshold"
            )
        return b


def check_pose(state):
    if (
        np.max(np.abs(state.q[12:15])) > 0.055
        or np.max(np.abs(state.rpy[:2])) > 0.05
        or np.max(np.abs(state.q[15:22] - START_LEFT)) > 0.14
        or np.max(np.abs(state.q[RIGHT] - START_RIGHT)) > 0.14
        or np.max(np.abs(state.dq[12:36])) > 0.15
    ):
        raise RuntimeError("Expected a stationary G1 in the team's recording pose, waist straight")
    hand = state.q[DEX]
    if (
        np.max(np.abs(hand - np.clip(hand, HAND_MIN, HAND_MAX))) > 0.10
        or np.max(np.abs(hand[2:])) > 0.25
    ):
        raise RuntimeError("Start with the right hand open and unloaded")


def unchanged(start, current):
    if (
        np.max(np.abs(current.q[12:15] - start.q[12:15])) > 0.008
        or np.max(np.abs(current.rpy - start.rpy)) > 0.01
        or np.max(np.abs(current.q[15:] - start.q[15:])) > 0.04
        or np.max(np.abs(current.q[:12] - start.q[:12])) > 0.025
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


class MugPlan:
    """Adapt the existing skill's move/pose calls to a preflighted joint trajectory.

    MuJoCo provides FK, inverse kinematics, geometric checks and gravity only.
    No simulator steps, simulated object poses or simulator torques are sent.
    """

    def __init__(self, initial, xy, bench):
        check_pose(initial)
        x, y = xy
        if not (0.265 <= x <= 0.39 and -0.255 <= y <= -0.115):
            raise ValueError("Mug is outside the right-hand test area in pelvis coordinates")
        self.start = initial
        self.bench = bench
        self.segments = []
        self.closing = False
        self.sim = sim = Sim()
        m = sim.m
        # Align the MJCF waist and shoulders with g1_body29_hand14.urdf.
        m.body("waist_roll_link").pos[2] = 0.044
        m.body("torso_link").pos[2] = 0
        for side in ("left", "right"):
            m.body(side + "_shoulder_pitch_link").pos[2] = 0.24778
        table = m.body("pelvis").pos[2] + bench.table_z_m
        self.table = m.geom("tampo").id
        m.body("mesa").pos[2] = table - m.geom_size[self.table, 2]
        # Update constant transforms after changing the static table body.
        mj.mj_setConst(m, sim.d)
        sim.q[:] = initial.q
        sim.q[DEX] = np.clip(initial.q[DEX], HAND_MIN, HAND_MAX)
        self.hand_geoms = {
            i
            for i, b in enumerate(m.geom_bodyid)
            if m.geom_contype[i]
            and m.body(b).name.startswith(("right_wrist", "right_hand", "right_elbow"))
        }
        self.robot_geoms = {
            i for i, b in enumerate(m.geom_bodyid) if m.body_rootid[b] == m.body("pelvis").id
        }
        # The simulated wrist height leaves just 3 mm under the finger mesh.
        # Shift the grasp up 10 mm and check clearance again during execution.
        skills.pick_cup(self, xy, height=0.055, table_z=table, wrist_height=0.057)
        if [s.kind for s in self.segments] != ["reach", "reach", "reach", "close", "lift", "hold"]:
            raise ValueError("Unexpected mug skill sequence")
        lift = self.segments[-2]
        self.segments.append(
            Segment("Lower at the original spot", lift.samples[::-1], lift.duration, "lower")
        )
        self.duration = sum(s.duration for s in self.segments)
        if self.duration > 45:
            raise ValueError("Arm path exceeds the trial duration budget")

    def pose(self, side):
        return self.sim.pose(side)

    def check_geometry(self, q, clearance):
        m, d = self.sim.m, self.sim.d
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
            if mj.mj_geomDistance(m, d, g, self.table, 0.02, None) < clearance:
                raise ValueError("Insufficient table clearance for the right hand")

    def move(self, side, p=None, R=None, hand=None, sec=1.0, action=""):
        if side != "right":
            raise ValueError("Only the right hand is supported")
        sim = self.sim
        p0, r0 = sim.pose(side)
        h0 = sim.q[DEX].copy()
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
                sim.q[RIGHT], _ = sim.solve(side, point, rot)
                measured, r = sim.pose(side)
                if np.linalg.norm(point - measured) > 0.001 or np.linalg.norm(rot - r) > 0.01:
                    raise ValueError(
                        "Unreachable right wrist pose for this bench and mug. "
                        "Check the measured height, calibration and mug placement."
                    )
            if hand is not None:
                sim.q[DEX] = h0 + t * (hand - h0)
            self.check_geometry(sim.q, 0.012)
            samples.append(sim.q[29:43].copy())
        q = np.array(samples)
        if (
            not np.isfinite(q).all()
            or np.any(q[:, 7:] < HAND_MIN - 1e-9)
            or np.any(q[:, 7:] > HAND_MAX + 1e-9)
        ):
            raise ValueError("Unsafe hand target")
        q[:, 7:] = np.clip(q[:, 7:], HAND_MIN, HAND_MAX)
        # Keep every waypoint. Each interval must allow enough time for its
        # fastest joint. During the unloaded approach, shorter steps need not
        # take as long as the longest one. Retain the eased starts and stops.
        speeds = np.r_[np.full(7, 0.19), np.full(7, 0.75)]
        required = np.max(np.abs(np.diff(q, axis=0)) / speeds, axis=1)
        if kind == "reach":
            minimum = max(sec / len(required), 0.8 * required.max())
            times = np.r_[0, np.cumsum(np.maximum(required, minimum))]
            self.segments.append(Segment(action, q, float(times[-1]), kind, times))
        else:
            duration = max(sec, float(required.max()) * len(required))
            self.segments.append(Segment(action, q, duration, kind))

    def wait(self, sec, action):
        self.segments.append(
            Segment(action, np.tile(self.sim.q[29:43], (2, 1)), max(sec, 1.0), "hold")
        )

    def gravity(self, state, target):
        m, d = self.sim.m, self.sim.d
        # Same IMU convention and wrist camera payload as the WLA executor.
        m.opt.gravity[:] = Rotation.from_euler("xy", state.rpy[:2]).inv().apply([0, 0, -9.81])
        d.qpos[:43] = state.q
        d.qpos[15:22] = self.start.q[15:22]
        d.qpos[RIGHT] = target[:7]
        d.qvel[:] = 0
        mj.mj_forward(m, d)
        tau = d.qfrc_bias.copy()
        for side in ("left", "right"):
            body = d.body(side + "_wrist_yaw_link")
            point = body.xpos + body.xmat.reshape(3, 3) @ [0.05, 0, 0.04]
            mj.mj_applyFT(m, d, -0.15 * m.opt.gravity, np.zeros(3), point, body.id, tau)
        return np.concatenate((tau[ARM["left"]], tau[RIGHT]))


def run_trial(plan, bridge, guard, report):
    """Called on the bridge owner's thread. The caller latches stop in a finally block.

    No autonomous retries. A normal finish lowers the empty mug to its original
    location before the bridge hold. A fault or loss of hold stops immediately.
    """
    guard()
    current = bridge.read()
    check_pose(current)
    unchanged(plan.start, current)
    contact_kpa(current.pressure, current.pressure)
    current = bridge.arm()
    unchanged(plan.start, current)
    done = 0
    history = []
    reference = None
    contact_since = None
    contact_count = 0
    last_hand = None
    confirmation = None
    for segment in plan.segments:
        start = time.monotonic()
        last = start
        elapsed = 0
        while True:
            guard()
            now = time.monotonic()
            if now - start > segment.duration + 2:
                raise RuntimeError("Motion segment timed out")
            elapsed = min(elapsed + min(now - last, 0.025), segment.duration)
            last = now
            target = segment.at(elapsed / segment.duration)
            current = bridge.read()
            if (
                np.max(np.abs(current.q[12:15] - plan.start.q[12:15])) > 0.035
                or np.max(np.abs(current.rpy - plan.start.rpy)) > 0.04
                or np.max(np.abs(current.q[:12] - plan.start.q[:12])) > 0.08
            ):
                raise RuntimeError("Base or waist moved during pickup")
            if current.pressure is None:
                raise RuntimeError("Dex3 pressure feedback lost")
            if segment is plan.segments[0] and elapsed > segment.duration - 0.55:
                if current.hand_time != last_hand:
                    history.append(current.pressure)
                    last_hand = current.hand_time
            pads = None
            if reference is not None:
                signal = contact_kpa(reference, current.pressure)
                pads = [float(signal[:2].max()), float(signal[2:6].max())]
                contact = min(pads) >= plan.bench.contact_kpa
                if segment.kind == "reach" and max(pads) >= plan.bench.contact_kpa:
                    raise RuntimeError("Unexpected contact before closing the hand")
                if segment.kind == "close":
                    if not contact:
                        contact_since = None
                        contact_count = 0
                    elif current.hand_time != last_hand:
                        contact_since = contact_since or now
                        contact_count += 1
                        last_hand = current.hand_time
                if segment.kind in ("lift", "hold", "lower") and not contact:
                    raise RuntimeError("Opposing finger contact lost")
            plan.check_geometry(current.q, 0.007)
            gravity = plan.gravity(current, target)
            guard()
            bridge.send(target[:7], target[7:], gravity=gravity)
            report(step=segment.label, progress=(done + elapsed) / plan.duration, contact_kpa=pads)
            if elapsed >= segment.duration:
                # Allow a short settle at the endpoint, still holding the deadman.
                if np.max(np.abs(current.q[RIGHT] - target[:7])) < 0.035:
                    if segment is plan.segments[0]:
                        if len(history) < 5 or np.max(np.abs(current.q[DEX] - target[7:])) > 0.14:
                            raise RuntimeError("Could not establish an open-hand tactile baseline")
                        reference = np.median(history, axis=0)
                        contact_kpa(reference, current.pressure)
                    if segment.kind == "close":
                        if not (
                            contact_count >= 4
                            and contact_since is not None
                            and now - contact_since >= 0.25
                        ):
                            raise RuntimeError(
                                "No sustained thumb and finger contact. Lift cancelled."
                            )
                        confirmation = current.q[RIGHT].copy()
                    if (
                        segment.kind == "lower"
                        and np.max(np.abs(current.q[RIGHT] - confirmation)) > 0.05
                    ):
                        raise RuntimeError("Arm did not return to the grasp pose")
                    break
            time.sleep(max(0, PERIOD - (time.monotonic() - now)))
        done += segment.duration
