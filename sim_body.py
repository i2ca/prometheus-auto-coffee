"""MuJoCo transport for the same stage 1 joint targets and observations as the G1."""

import json
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from threading import RLock
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

import sim_camera
from engine import ARM, HAND, OPEN, Sim, build, mj, xyz
from real_motion import INITIAL_LEFT, INITIAL_RIGHT, PERIOD, BenchSetup
from real_thermal import Temperatures
from robot_limits import limits
from robot_signals import ARM_KD, ARM_KP, HAND_KD, HAND_KP, State, bounded_gravity, bounded_targets

# Simulation-only fixture. No values here are hardware calibrations.
DEFAULT_XY = (0.330, -0.190)
BENCH = BenchSetup(table_z_m=0.058, mug_height_m=0.083, mug_diameter_m=0.070, contact_kpa=2.0)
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

    # Stage 1 uses an empty table apart from the mug. The rest of the coffee
    # scene remains available to the five-stage demonstration.
    for name in ("pote", "tampa", "base_eletrica", "chaleira", "coador"):
        world.remove(body(name))
    top = float(body("pelvis").get("pos").split()[2]) + BENCH.table_z_m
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
    """One command advances a fixed control period. Reads do not step physics."""

    def __init__(self, xy=DEFAULT_XY, *, writable=False):
        if np.shape(xy) != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected a finite XY pair for the simulated mug")
        self.lock = RLock()
        self.writable = writable
        self._armed = False
        self._closed = False
        self._stopped = False
        self.sim = sim = Sim(build(cup=xy, configure=_configure))
        sim.q[ARM["left"]] = INITIAL_LEFT
        sim.q[HAND["left"]] = 0
        sim.q[_RIGHT] = INITIAL_RIGHT
        sim.q[_DEX] = OPEN
        for arm in ARM.values():
            sim.kp[arm] = ARM_KP
            sim.kd[arm] = ARM_KD
        # The passive left wrist pitch is modeled with a mechanical stop
        # at the initial pose. It receives no motor torque during a trial.
        sim.kp[20] = sim.kd[20] = 0
        sim.m.jnt_range[20] = sim.q[20] + np.array([-0.002, 0.002])
        sim.kp[_DEX] = HAND_KP
        sim.kd[_DEX] = HAND_KD
        sim.m.actuator_biasprm[:, 2] = -sim.kd
        # Keep the same gains as the bridge. This friction estimate replaces
        # the high static friction of the high-gain reference demo.
        sim.m.dof_frictionloss[_DEX] = 0.03
        sim.d.qpos[:43] = sim.q
        mj.mj_forward(sim.m, sim.d)
        for _ in range(100):
            gravity = np.r_[sim.d.qfrc_bias[ARM["left"]], sim.d.qfrc_bias[_RIGHT]]
            sim.step(arm_gravity=bounded_gravity(gravity))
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

    def telemetry(self):
        with self.lock:
            if self._closed:
                raise RuntimeError("Simulation closed")
            d = self.sim.d
            # Passive, level fixed base. Isothermal motors without a heat model.
            thermal = Temperatures(np.full((17, 2), 25.0), monotonic() + limits.thermal.max_age_s)
            return State(
                q=d.qpos[:43].copy(),
                dq=d.qvel[:43].copy(),
                mode="loco",
                mode_machine=5,
                panic=self._stopped,
                gpio_ok=True,
                reason="Simulation stopped" if self._stopped else "",
                rpy=Rotation.from_quat(d.sensor("base_imu").data, scalar_first=True).as_euler(
                    "xyz"
                ),
                temperature=25.0,
                pressure=self._pressure(),
                hand_time=d.time,
                thermal=thermal,
                thermal_block="",
            )

    def read(self, timeout=0.0):
        with self.lock:
            if self._stopped:
                raise RuntimeError("Simulation stopped")
            return self.telemetry()

    @property
    def armed(self):
        return self._armed

    @property
    def stop_connected(self):
        return self.writable and not self._closed and not self._stopped

    def arm(self):
        with self.lock:
            if not self.writable or self.armed:
                raise RuntimeError("Read-only or already armed")
            state = self.read()
            if (
                not state.ready
                or np.max(np.abs(state.dq[12:36])) > limits.posture.upper_body_speed_rad_s
            ):
                raise RuntimeError("Simulation is not stationary")
            self._armed = True
            return state

    def send(self, arm, hand, *, gravity=None):
        with self.lock:
            if not self.armed:
                raise RuntimeError("Arm the simulation before sending commands")
            state = self.read()
            sim = self.sim
            try:
                tau = bounded_gravity(gravity)
                sim.q[_RIGHT], sim.q[_DEX] = bounded_targets(
                    arm, hand, sim.q[_RIGHT], sim.q[_DEX], state.q[_DEX], PERIOD
                )
            except RuntimeError:
                self._stopped = True
                raise
            self._forces.fill(0)
            for _ in range(self._steps):
                sim.step(arm_gravity=tau)
                self._accumulate()
            self._forces /= self._steps
            return state

    def request_stop(self):
        with self.lock:
            if not self.writable or self._closed:
                raise RuntimeError("No simulation stop channel")
            self._stopped = True

    def stop(self):
        with self.lock:
            self._stopped = True
            return self.armed

    def close(self):
        with self.lock:
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@contextmanager
def audit_mug(body, directory):
    """Independent evaluation only. Write simulator truth after the session closes."""
    sim = body.sim
    mug = sim.d.body("copo")
    origin = mug.xpos.copy()
    heights = []

    def measure(_sim):
        heights.append(float(mug.xpos[2] - origin[2]))

    sim.hook = measure
    try:
        yield
    finally:
        sim.hook = None
        if heights:
            result = {
                "simulation_only": True,
                "samples": len(heights),
                "step_s": sim.m.opt.timestep,
                "peak_lift_mm": 1000 * max(heights),
                "time_above_40mm_s": float(
                    np.count_nonzero(np.array(heights) > 0.040) * sim.m.opt.timestep
                ),
                "final_displacement_mm": (1000 * (mug.xpos - origin)).tolist(),
            }
            (directory / "simulation-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
