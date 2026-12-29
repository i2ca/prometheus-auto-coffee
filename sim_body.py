"""MuJoCo transport for G1 joint targets, the local stop latch and observations."""

import json
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from threading import Condition, Event, RLock, Thread, current_thread
from time import monotonic

import numpy as np

import sim_camera
from engine import ARM, HAND, OPEN, Sim, build, mj, xyz
from real_motion import PERIOD, REST_LEFT, REST_RIGHT, BenchSetup
from robot_limits import limits
from robot_signals import (
    ARM_KD,
    ARM_KP,
    HAND_KD,
    HAND_KP,
    bounded_gravity,
    bounded_pose,
    bounded_targets,
    check_armable,
    check_control,
    check_pose_control,
    finite_array,
)
from sim_dex3 import Dex3Drive
from sim_fixture import FILTER_XY, KETTLE_XY, MUG_XY, align_props, right_hand_station
from sim_telemetry import MOTORS, SimTelemetry

# Simulation-only fixture. No values here are hardware calibrations.
DEFAULT_XY = MUG_XY
BENCH = BenchSetup(table_z_m=0.058, mug_height_m=0.083, mug_diameter_m=0.070, contact_kpa=1.922)
_RIGHT = ARM["right"]
_DEX = HAND["right"]


def _configure(xml):
    """Scale both the visible mesh and free mug collision geometry before compilation."""
    world = xml.find("worldbody")

    def body(name):
        return world.find(f".//body[@name='{name}']")

    def set_z(name, z):
        tag = body(name)
        tag.set("pos", xyz([*tag.get("pos").split()[:2], z]))

    # Use the same URDF offsets and wrist payloads as the shared FK and gravity model.
    set_z("waist_roll_link", 0.044)
    set_z("torso_link", 0.0)
    # The original scene's IMU is on the torso, above the three waist
    # joints. The controller expects roll, pitch and yaw of the pelvis.
    ET.SubElement(
        xml.find("sensor"), "framequat", name="base_imu", objtype="xbody", objname="pelvis"
    )
    for side in ("left", "right"):
        set_z(f"{side}_shoulder_pitch_link", 0.24778)
        mount = ET.SubElement(body(f"{side}_wrist_yaw_link"), "body", pos=".05 0 .04")
        ET.SubElement(mount, "inertial", pos="0 0 0", mass=".15", diaginertia=".0001 .0001 .0001")

    top = float(body("pelvis").get("pos").split()[2]) + BENCH.table_z_m
    align_props(xml, top)
    set_z("mesa", top - 0.375)
    set_z("copo", top + 0.0002)
    radial = BENCH.mug_diameter_m / 0.080
    scale = np.array([radial, radial, BENCH.mug_height_m / 0.090])
    for name in ("m_caneca", "m_caneca_alca"):
        xml.find(f".//mesh[@name='{name}']").set("scale", xyz(scale))
    for geom in body("copo").findall("geom"):
        if geom.get("type") == "mesh":
            continue
        geom.set("pos", xyz(np.fromstring(geom.get("pos"), sep=" ") * scale))
        size_scale = scale[[0, 2]] if geom.get("type") == "cylinder" else scale
        geom.set("size", xyz(np.fromstring(geom.get("size"), sep=" ") * size_scale))
        geom.set("mass", str(float(geom.get("mass")) * scale.prod()))
    sim_camera.configure(xml)


class SimBody:
    """Continuous 500 Hz physics, sampled once per 50 Hz G1 control interval."""

    def __init__(
        self,
        xy=DEFAULT_XY,
        *,
        writable=False,
        poses=False,
        panic_only=False,
        filter_xy=None,
        kettle=None,
        preboiled=False,
        clock=time,
    ):
        if np.shape(xy) != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected a finite XY pair for the simulated mug")
        if (writable or poses) and panic_only:
            raise ValueError("A stop-only session cannot stream arm targets")
        self.lock = RLock()
        self._samples = Condition(self.lock)
        self._closed = Event()
        self._ack = Event()
        self._clock = clock
        self.writable = writable
        self._can_pose = writable or poses
        self._can_stop = self._can_pose or panic_only
        self._start = None
        self._pose = None
        self._sequence = False
        self._appliance = None
        self._preboiled = preboiled
        self._pose_owner = None
        self._hand_sent = False
        self._fault = ""
        self._stopped = False
        self._latched = False
        self._torque = None
        self.sensors = SimTelemetry()
        self.drives = {side: Dex3Drive() for side in HAND}

        def configure(xml):
            _configure(xml)
            right_hand_station(xml)

        self.sim = sim = Sim(
            build(
                cup=xy,
                configure=configure,
                filter_xy=FILTER_XY if filter_xy is None else filter_xy,
                kettle=KETTLE_XY if kettle is None else kettle,
            )
        )
        sim.q[ARM["left"]] = REST_LEFT
        sim.q[HAND["left"]] = -OPEN
        sim.q[_RIGHT] = REST_RIGHT
        sim.q[_DEX] = OPEN
        sim.kp[12:15], sim.kd[12:15] = (300, 100, 300), (3, 4, 3)
        for arm in ARM.values():
            sim.kp[arm] = ARM_KP
            sim.kd[arm] = ARM_KD
        # The passive left wrist pitch is modeled with a mechanical stop
        # at the resting angle. It receives no motor torque during a trial.
        sim.kp[20] = sim.kd[20] = 0
        sim.m.jnt_range[20] = sim.q[20] + np.array([-0.002, 0.002])
        for hand in HAND.values():
            sim.kp[hand] = HAND_KP
            sim.kd[hand] = HAND_KD
        sim.m.actuator_biasprm[:, 2] = -sim.kd
        # Keep the same gains as the bridge. This friction estimate replaces
        # the high static friction of the high-gain reference demo.
        sim.m.dof_frictionloss[_DEX] = 0.03
        sim.m.dof_frictionloss[HAND["left"]] = 0.03
        sim.d.qpos[:43] = sim.q
        mj.mj_forward(sim.m, sim.d)
        for _ in range(100):
            gravity = np.r_[sim.d.qfrc_bias[ARM["left"]], sim.d.qfrc_bias[_RIGHT]]
            sim.step(arm_gravity=bounded_gravity(gravity))
            self._heat()
        self._pads = {
            sim.m.body(f"right_hand_{finger}_{link}_link").id: pad
            for pad, (finger, link) in enumerate(
                [
                    ("thumb", 1),
                    ("thumb", 2),
                    ("middle", 0),
                    ("middle", 1),
                    ("index", 0),
                    ("index", 1),
                ]
            )
        }
        self._pads[sim.m.body("right_wrist_yaw_link").id] = 6
        self._steps = round(PERIOD / sim.m.opt.timestep)
        self._forces = np.zeros(9)
        self._wrench = np.empty(6)
        self._accumulate()
        self._tick = monotonic()
        self.sensors.sample(sim.d, self._pressure(), self._tick)
        self._worker = Thread(target=self._watch, daemon=True, name="mujoco-bridge")
        self._worker.start()

    def _heat(self):
        d = self.sim.d
        dt = self.sim.m.opt.timestep
        self.sensors.heat.advance(dt, d.actuator_force[MOTORS], d.qvel[MOTORS])
        for side, joints in HAND.items():
            self.drives[side].advance(dt, d.actuator_force[joints], d.qvel[joints])

    def _drive(self, side, desired, dt):
        # The Jetson applies its own governor after receiving the PC target.
        sim, drive, joints = self.sim, self.drives[side], HAND[side]
        sim.q[joints] = drive.target(desired, sim.d.qpos[joints], dt)
        sim.kp[joints], sim.kd[joints] = drive.kp, drive.kd
        sim.m.actuator_biasprm[joints, 2] = -drive.kd

    def _accumulate(self):
        # Integrate normal forces on each pad across one sensor sample.
        # Include contacts with any surface, without identifying objects.
        m, d = self.sim.m, self.sim.d
        for k, bodies in enumerate(m.geom_bodyid[d.contact.geom]):
            for body in bodies:
                pad = self._pads.get(body)
                if pad is not None:
                    mj.mj_contactForce(m, d, k, self._wrench)
                    self._forces[pad] += max(0, self._wrench[0])

    def _pressure(self):
        # One 100 mm² taxel per pad, with the Dex3 idle and unused channel conventions.
        pressure = np.full((9, 12), 30_000.0)
        pressure[:, 0] = 101_325.0 + self._forces / 1e-4
        return pressure

    def _now(self):
        # Tests can accelerate the servo clock without changing the timestamps
        # that the camera and UI see on the local monotonic clock.
        return (
            self._clock.monotonic()
            if (self._start or self._pose) and not self._stopped
            else monotonic()
        )

    def _step(self):
        sim = self.sim
        self._forces.fill(0)
        for _ in range(self._steps):
            torque = self._torque
            if torque is None:
                # Before an arm stream, the fixture holds the rest posture.
                torque = bounded_gravity(np.r_[sim.d.qfrc_bias[15:22], sim.d.qfrc_bias[_RIGHT]])
            sim.step(arm_gravity=torque)
            if self._appliance is not None:
                self._appliance.step(sim)
            self._heat()
            self._accumulate()
        self._forces /= self._steps
        confirmed = self.sensors.sample(sim.d, self._pressure(), monotonic())
        if self._stopped and confirmed:
            self._ack.set()
        self._samples.notify_all()

    def _deliver_stop(self):
        # The v3 emergency loop holds the measured pose with zero arm
        # feedforward. Gravity and contact continue to act on the fingers
        # and objects, so a previously raised mug may slip after the latch.
        if not self.sensors.panic_connected and not self.sensors.panic:
            return
        if not self._latched:
            self._latched = True
            self.sensors.panic = True
            self.sensors.reason = self.sensors.reason or self._fault
            # No servo packet means the latch has no stream to replace.
            # Retain the waist roll/pitch targets and any uncommanded hand.
            if self._torque is not None:
                measured = self.sim.d.qpos
                self.sim.q[12] = measured[12]
                self.sim.q[15:22] = measured[15:22]
                self.sim.q[_RIGHT] = measured[_RIGHT]
                if self._hand_sent:
                    self.sim.q[_DEX] = measured[_DEX]
                if self._sequence:
                    self.sim.q[HAND["left"]] = measured[HAND["left"]]
                self._torque = np.zeros(14)
        if self.sensors.sample_stop(monotonic()):
            self._ack.set()

    def _trip(self, reason, *, requested=False):
        self._fault = self._fault or str(reason)
        if not self._stopped and (requested or self._start or self._pose):
            self._stopped = True
            self._tick = monotonic()
            self._deliver_stop()
        self._samples.notify_all()

    def _check(self):
        if self._closed.is_set() or self._fault:
            raise RuntimeError(self._fault or "Simulation closed")
        now = self._now()
        state = self.sensors.state(monotonic())
        if self._sequence:
            check_pose_control(
                state, self._start, self._arms, now - self._last, self.sensors.panic_connected
            )
        elif self._start:
            check_control(
                state,
                self._start,
                self._arm,
                now - self._last,
                self.sensors.panic_connected,
            )
        if self._pose:
            check_pose_control(
                state,
                self._pose,
                self._arms,
                now - self._last,
                self.sensors.panic_connected,
            )
        return state

    def _update(self):
        # Only advance due physics intervals. Repeated polls cannot create
        # contact samples or extend the lifetime of an old sensor reading.
        if self._closed.is_set():
            raise RuntimeError("Simulation closed")
        if self._stopped and not self._ack.is_set():
            self._deliver_stop()
        now = self._now()
        active = (self._start or self._pose) and not self._stopped
        if active:
            try:
                self._check()
            except Exception as exc:
                self._trip(exc)
                return
        # Keep the fractional remainder so the plant does not drift relative
        # to the servo when the worker wakes a little late.
        while now - self._tick >= PERIOD - 1e-9:
            self._step()
            self._tick += PERIOD

    def _watch(self):
        # Independently stop a stalled caller, even when no one is reading.
        while not self._closed.wait(PERIOD / 4):
            with self.lock:
                if self._closed.is_set():
                    return
                try:
                    self._update()
                except Exception as exc:
                    self._trip(f"Simulation monitor: {exc}")
                    return

    def telemetry(self):
        with self.lock:
            self._update()
            return self.sensors.state(monotonic())

    def read(self, timeout=0.0):
        deadline = monotonic() + timeout
        with self.lock:
            while True:
                try:
                    self._update()
                    return self._check()
                except Exception as exc:
                    if self._start or self._pose:
                        self._trip(exc)
                    remaining = deadline - monotonic()
                    if self._fault or self._closed.is_set() or remaining <= 0:
                        raise RuntimeError(f"Cannot read G1 state: {exc}") from exc
                    self._samples.wait(remaining)

    @property
    def armed(self):
        return self._start is not None

    @property
    def stop_connected(self):
        with self.lock:
            return (
                self._can_stop
                and self.sensors.panic_connected
                and not self._closed.is_set()
                and not self._fault
            )

    @property
    def pose_active(self):
        """The posture stream owns both arms until an explicit pickup takeover."""
        with self.lock:
            return self._pose is not None

    def begin_pose(self):
        """Acquire arm-only control at the measured pose. No movement on acquisition."""
        with self.lock:
            if not self._can_pose or self.armed or self._pose:
                raise RuntimeError("Read-only or already controlling arms")
            state = self.read()
            check_armable(state)
            measured = np.r_[state.q[ARM["left"]], state.q[_RIGHT]]
            arms = bounded_pose(measured, measured, 0.0)
            check_pose_control(state, state, arms, 0.0, self.stop_connected)
            self._pose = state
            self._pose_owner = current_thread()
            self._arms = arms
            self._last = self._tick = self._now()
            return self.read()

    def send_pose(self, arms, *, gravity):
        """Apply bounded arm commands and preserve the measured waist and both hands."""
        with self.lock:
            if self._pose_owner is not current_thread():
                raise RuntimeError("No posture command stream on this thread")
            try:
                state = self.read()
                now = self._now()
                target = bounded_pose(arms, self._arms, now - self._last)
                torque = bounded_gravity(gravity)
                self.sim.q[12:15] = self._pose.q[12:15]
                self.sim.q[ARM["left"]] = target[:7]
                self.sim.q[_RIGHT] = target[7:]
                self._arms, self._torque, self._last = target, torque, now
                return state
            except Exception as exc:
                self._trip(f"G1 posture command rejected: {exc}")
                raise RuntimeError(self._fault) from exc

    def release_pose(self):
        """Relinquish the sender, retaining the watchdog through the handoff."""
        with self.lock:
            if self._pose_owner is None:
                return
            if self._pose_owner is not current_thread():
                raise RuntimeError("Only the posture owner can release the arms")
            self._pose_owner = None

    def arm(self):
        with self.lock:
            if not self.writable or self.armed:
                raise RuntimeError("Read-only or already armed")
            if self._pose_owner is not None:
                raise RuntimeError("Posture control has not been released")
            state = self.read()
            check_armable(state)
            if not self.stop_connected:
                raise RuntimeError("Bridge command sockets are not connected")
            self._arm = state.q[_RIGHT].copy()
            self._hand = state.q[_DEX].copy()
            self._start = state
            # A handoff does not renew the last command deadline.
            if self._pose is None:
                self._last = self._tick = self._now()
            self._pose = None
            return self.read()

    def send(self, arm, hand, *, gravity=None):
        with self.lock:
            if not self.armed or self._sequence:
                raise RuntimeError("Arm the writable bridge before sending commands")
            try:
                state = self.read()
                now = self._now()
                dt = now - self._last
                arm, hand = bounded_targets(arm, hand, self._arm, self._hand, state.q[_DEX], dt)
                torque = bounded_gravity(gravity)
                self._drive("right", hand, dt)
                self._hand_sent = True
                self.sim.q[12:22] = self._start.q[12:22]
                self.sim.q[_RIGHT] = arm
                self._torque = torque
                self._arm, self._hand, self._last = arm, hand, now
                return state
            except Exception as exc:
                self._trip(f"G1 command rejected: {exc}")
                raise RuntimeError(self._fault) from exc

    def connect_bench(self):
        """Enable the instrumented fixture before streaming bilateral commands."""
        from sim_appliance import Appliance

        with self.lock:
            if self._appliance is None:
                self._appliance = Appliance(self.sim, preboiled=self._preboiled)

    def instruments(self):
        with self.lock:
            self.read()
            return dict(
                self._appliance.read(),
                left_rad=self.sim.d.qpos[HAND["left"]].tolist(),
            )

    def send_sequence(self, target, *, gravity, handle=False):
        """Continue a live stream with bounded bilateral arm and finger targets."""
        with self.lock:
            if not self.armed or self._appliance is None:
                raise RuntimeError("No bilateral control session")
            try:
                state = self.read()
                now = self._now()
                dt = now - self._last
                target = finite_array(target, (43,))
                if not self._sequence:
                    self._arms = np.r_[self._start.q[15:22], self._arm]
                    self._left = self.sim.q[HAND["left"]].copy()
                arms = bounded_pose(np.r_[target[15:22], target[_RIGHT]], self._arms, dt)
                _, hand = bounded_targets(
                    target[_RIGHT],
                    target[_DEX],
                    self._arm,
                    self._hand,
                    state.q[_DEX],
                    dt,
                    handle=handle,
                )
                left = target[HAND["left"]]
                lo, hi = self.sim.m.jnt_range[HAND["left"]].T
                if np.any(left < lo) or np.any(left > hi):
                    raise RuntimeError("Left hand outside joint range")
                motor = limits.motor
                step = min(motor.max_step_s, dt) * motor.hand_speed_rad_s
                left = self._left + np.clip(left - self._left, -step, step)
                finger = self.sim.d.qpos[HAND["left"]]
                if np.max(np.abs(left - finger)) > motor.hand_tracking_rad + step:
                    raise RuntimeError("Left hand tracking error")
                left = finger + np.clip(
                    left - finger, -motor.hand_tracking_rad, motor.hand_tracking_rad
                )
                self._torque = bounded_gravity(gravity)
                self._drive("left", left, dt)
                self._drive("right", hand, dt)
                self.sim.q[12:15] = self._start.q[12:15]
                self.sim.q[15:22], self.sim.q[_RIGHT] = arms[:7], arms[7:]
                self._arms, self._arm = arms, arms[7:]
                self._hand, self._left, self._last = hand, left, now
                self._hand_sent = self._sequence = True
                return state
            except Exception as exc:
                self._trip(f"Bilateral command rejected: {exc}")
                raise RuntimeError(self._fault) from exc

    def request_stop(self):
        with self.lock:
            if not self._can_stop or self._closed.is_set():
                raise RuntimeError("No simulation stop channel")
            self._trip("Operator stop requested", requested=True)

    def stop(self):
        with self.lock:
            self._trip("Stopped")
            if not self._stopped:
                return False
        return self._ack.wait(limits.bridge.stop_ack_s)

    def close(self):
        if not self._closed.is_set():
            self.stop()
            self._closed.set()
            self._worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@contextmanager
def audit_mug(body, directory):
    """Independent evaluation only. Write simulator truth after the session closes."""
    sim = body.sim
    mug = sim.d.body("copo")
    samples = above = 0
    peak = 0.0
    controlled = None

    def measure(_sim):
        nonlocal samples, above, peak, controlled
        height = float(mug.xpos[2] - origin[2])
        samples += 1
        above += height > 0.040
        peak = max(peak, height)
        if body.armed and not body._stopped:
            controlled = (1000 * (mug.xpos - origin)).tolist()

    with body.lock:
        origin = mug.xpos.copy()
        sim.hook = measure
    try:
        yield
    finally:
        with body.lock:
            sim.hook = None
            final = (1000 * (mug.xpos - origin)).tolist()
            instruments = body._appliance.audit() if body._appliance else None
        if samples:
            result = {
                "simulation_only": True,
                "samples": samples,
                "step_s": sim.m.opt.timestep,
                "peak_lift_mm": 1000 * peak,
                "time_above_40mm_s": above * sim.m.opt.timestep,
                "last_controlled_displacement_mm": controlled,
                "final_displacement_mm": final,
            }
            if instruments is not None:
                result["bench"] = instruments
            (directory / "simulation-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
