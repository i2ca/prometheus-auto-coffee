"""MuJoCo on the fixed-base G1. No network or Unitree commands."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

SCENE = Path(__file__).resolve().parent / "scene/cena_cafe_medidas.xml"
# Unitree Dex3 reference posture and work surface adapted from I2CA's
# demo_caneca_v2.py and sim_cafe_v2.py at 61afdd5. See docs/sources.md.
# MJCF order for each hand is thumb (3), middle (2), index (2).
TABLE = 0.785
MUG_OFFSET = np.array([0.0, -0.12, 0.058])
A = np.array
IDENTITY = np.eye(3)
OPEN = A([0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0])
CLOSE = A([0.0, -0.8, -1.2, 1.3, 1.2, 1.3, 1.2])
ARM = {"left": slice(15, 22), "right": slice(29, 36)}
HAND = {"left": slice(22, 29), "right": slice(36, 43)}


def min_jerk(s):
    """Quintic time law with zero velocity and acceleration at both ends."""
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def rot(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def xyz(v):
    return " ".join(map(str, v))


def build(cup=(0.33, -0.19), filter_xy=(0.34, -0.014), kettle=(0.335, 0.15), *, configure=None):
    xml = ET.parse(SCENE).getroot()
    assets = str(SCENE.parent / "assets")
    xml.find("compiler").attrib.update(meshdir=assets, texturedir=assets)
    xml.find("option").attrib.update(impratio="50", timestep=".002")
    world = xml.find("worldbody")

    def body(n):
        return world.find(f"./body[@name='{n}']")

    def geom(n):
        return world.find(f".//geom[@name='{n}']")

    for tag in world.findall("geom"):
        if tag.get("name", "").startswith("marker_"):
            world.remove(tag)
    world.remove(body("scoop"))
    for n, p, z in [
        ("mesa", (0.45, 0), -0.375),
        ("pote", (0.56, -0.31), 0.001),
        ("tampa", (0.56, -0.31), 0.062),
        ("copo", cup, 0.0002),
        ("coador", filter_xy, 0),
        ("base_eletrica", kettle, 0),
        ("chaleira", kettle, 0.0152),
    ]:
        body(n).set("pos", xyz([*p, TABLE + z]))
    for n in ("pote", "tampa"):
        body(n).remove(body(n).find("joint"))
    body("base_eletrica").set("quat", "1 0 0 0")
    body("chaleira").set("quat", "1 0 0 1")
    body("coador").set("quat", ".38268343 0 0 -.92387953")
    # Approximate the stand, post and filter with three collision cylinders.
    f = body("coador")
    for g in list(f.findall("geom")):
        if g.get("group") == "3":
            f.remove(g)
    for name, size, pos in [
        ("disco", ".04 .0025", "0 0 .0025"),
        ("haste", ".003 .0985", "-.0395 0 .1035"),
        ("filtro", ".04 .037", "0 0 .166"),
    ]:
        ET.SubElement(f, "geom", name=name, type="cylinder", size=size, pos=pos, rgba="0 0 0 0")
    ET.SubElement(
        f,
        "geom",
        name="po",
        type="cylinder",
        size=".030 .004",
        pos="0 0 .177",
        rgba=".21 .082 .026 1",
        contype="0",
        conaffinity="0",
    )
    # Extend the base with an accessible plunger. Positive stroke points down.
    base = body("base_eletrica")
    base.remove(geom("botao_chaleira"))
    base.remove(base.find("site"))
    # A 32 mm recess leaves 1 mm of radial clearance for the 30 mm plunger.
    for part, pos, size in (
        ("fundo", "-.061 .071 .003", ".047 .032 .003"),
        ("traseira", "-.1035 .071 .010", ".0045 .032 .004"),
        ("frente", "-.0405 .071 .010", ".0265 .032 .004"),
        ("interna", "-.083 .0535 .010", ".016 .0145 .004"),
        ("externa", "-.083 .1015 .010", ".016 .0015 .004"),
    ):
        ET.SubElement(
            base,
            "geom",
            name="suporte_" + part,
            type="box",
            pos=pos,
            size=size,
            material="plastico_preto",
        )
    button = ET.SubElement(base, "body", name="chave", pos="-.083 .084 .021")
    ET.SubElement(
        button,
        "joint",
        name="curso",
        type="slide",
        axis="0 0 -1",
        range="0 .007",
        damping="4",
        stiffness="180",
        springref="-.001",
    )
    ET.SubElement(
        button,
        "geom",
        name="botao",
        type="cylinder",
        size=".015 .006",
        mass=".01",
        rgba=".98 .06 .04 1",
        solref=".004 1",
    )
    geom("table_visual").set("rgba", ".40 .48 .53 1")
    xml.find(".//camera[@name='head_camera']").set("fovy", "65")
    ET.SubElement(
        world,
        "camera",
        name="mapa",
        pos=".385 0 1.95",
        xyaxes="0 -1 0 1 0 0",
        projection="orthographic",
        fovy=".72",
    )
    xml.find("visual").append(ET.Element("quality", shadowsize="2048", offsamples="4"))
    xml.find("visual").append(ET.Element("map", shadowclip="0.85"))
    xml.find(".//texture[@name='groundplane']").attrib.update(
        rgb1=".20 .26 .31", rgb2=".22 .28 .33", markrgb=".24 .30 .35"
    )
    xml.find(".//material[@name='groundplane']").attrib.update(reflectance="0", texrepeat="1 1")
    # The shell of this G1 mesh is open at the face. Cover the sensor aperture.
    ET.SubElement(
        world.find(".//body[@name='torso_link']"),
        "geom",
        name="visor",
        type="ellipsoid",
        pos=".037 0 .383",
        size=".034 .052 .063",
        rgba=".045 .07 .094 1",
        contype="0",
        conaffinity="0",
        density="0",
    )
    for b in world.iter("body"):
        if any(k in b.get("name", "") for k in ("_hand_", "_wrist_yaw")):
            for g in b.findall("geom"):
                if g.get("contype") != "0":
                    g.attrib.update(
                        condim="6",
                        friction="2 .02 .006",
                        solref=".005 1",
                        solimp=".98 .999 .001",
                        priority="1",
                    )
    if configure is not None:
        configure(xml)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class Kinematics:
    """Independent FK, IK and dynamics buffers. No simulation stepping or I/O."""

    def __init__(self, model):
        self.m = model
        self.d, self.ik = mj.MjData(model), mj.MjData(model)
        self.q = np.zeros(43)
        self.jp = np.zeros((3, model.nv))
        self.jr = self.jp.copy()

    def pose(self, side, measured=False):
        d = self.d if measured else self.ik
        if not measured:
            d.qpos[:43] = self.q
            mj.mj_kinematics(self.m, d)
        b = d.body(side + "_wrist_yaw_link")
        return b.xpos.copy(), b.xmat.copy().reshape(3, 3)

    def solve(self, side, p, R=IDENTITY, n=45, *, joints=None, bounds=None):
        """Damped differential IK in the wrist frame, derived from demo_caneca_v2."""
        m, d = self.m, self.ik
        sl = ARM[side] if joints is None else joints
        idx = m.body(side + "_wrist_yaw_link").id
        lo, hi = m.jnt_range[sl].T
        lo, hi = lo + 0.002, hi - 0.002
        if bounds is not None:
            lo, hi = np.maximum(lo, bounds[0]), np.minimum(hi, bounds[1])
            if np.any(lo > hi):
                raise ValueError("No feasible arm joint range")
        d.qpos[:43] = self.q
        for _ in range(n):
            mj.mj_kinematics(m, d)
            dr = Rotation.from_matrix(R @ d.xmat[idx].reshape(3, 3).T).as_rotvec()
            dp = p - d.xpos[idx]
            if dp @ dp < 2e-9 and dr @ dr < 2e-8:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, self.jp, self.jr, idx)
            J = np.vstack((self.jp[:, sl], 0.23 * self.jr[:, sl]))
            dq = J.T @ np.linalg.solve(
                J @ J.T + 0.00016 * np.eye(6), np.concatenate((dp, 0.23 * dr))
            )
            d.qpos[sl] = np.clip(d.qpos[sl] + np.clip(dq, -0.15, 0.15), lo, hi)
        return d.qpos[sl].copy(), np.linalg.norm(dp)


class Sim(Kinematics):
    def __init__(self, model=None):
        super().__init__(model if model is not None else build())
        m = self.m
        self.q[HAND["left"]] = -OPEN
        self.q[HAND["right"]] = OPEN
        self.q[ARM["left"]] = [-0.16, 0.78, 0.15, 0.23, -0.68, 0.0, 0.0]
        self.q[ARM["right"]] = [-0.16, -0.78, -0.15, 0.23, 0.68, 0.0, 0.0]
        self.d.qpos[:43] = self.q
        self.kp = np.r_[
            np.full(15, 1200.0), np.tile([750, 750, 500, 500, 180, 150, 150] + [12] * 7, 2)
        ]
        self.kd = np.r_[np.full(15, 40.0), np.tile([34, 34, 18, 15, 2.6, 2.6, 2.6] + [0.75] * 7, 2)]
        # Affine actuator damping is integrated implicitly by implicitfast.
        # Force bounds still apply to the sum of P, D and gravity bias.
        m.actuator_forcerange[:] = m.actuator_ctrlrange
        m.actuator_forcelimited[:] = True
        m.actuator_ctrllimited[:] = False
        m.actuator_biastype[:] = int(mj.mjtBias.mjBIAS_AFFINE)
        m.actuator_biasprm[:, 2] = -self.kd
        assert np.array_equal(m.actuator_trnid[:, 0], np.arange(43))
        self.hook = None
        self.action = "Ready"
        self.steps = 0
        mj.mj_forward(m, self.d)

    def step(self, *, arm_gravity=None):
        d = self.d
        d.ctrl[:] = self.kp * (self.q - d.qpos[:43])
        if arm_gravity is None:
            # Historical demonstrations used full inverse-dynamics bias.
            d.ctrl[:] += d.qfrc_bias[:43]
        else:
            # The fixed-base plant approximates lower-body support and roll/pitch
            # stabilization. The adapter supplies both arm torques. Waist yaw
            # and the Dex3 fingers receive no implicit gravity feedforward.
            d.ctrl[:12] += d.qfrc_bias[:12]
            d.ctrl[13:15] += d.qfrc_bias[13:15]
            d.ctrl[ARM["left"]] += arm_gravity[:7]
            d.ctrl[ARM["right"]] += arm_gravity[7:]
        mj.mj_step(self.m, d)
        self.steps += 1
        if self.hook:
            self.hook(self)

    def move(self, side, p=None, R=None, hand=None, sec=1.0, action="", trajectory=None, *, ik_only=False):
        if action:
            self.action = action
        p0, R0 = self.pose(side)
        h0 = self.q[HAND[side]].copy()
        if R is None:
            R = R0
        rv = Rotation.from_matrix(R @ R0.T).as_rotvec()
        count = round(sec / 0.01)
        worst = 0.0
        for i in range(count):
            s = min_jerk((i + 1) / count)
            if p is not None or trajectory:
                pt, rt = (
                    trajectory(s)
                    if trajectory
                    else (p0 + s * (p - p0), Rotation.from_rotvec(s * rv).as_matrix() @ R0)
                )
                self.q[ARM[side]], err = self.solve(side, pt, rt, n=12)
                worst = max(worst, err)
                if err > 0.005:
                    raise RuntimeError(
                        f"Unreachable target in {action}, residual {1000 * err:.1f} mm"
                    )
            if hand is not None:
                self.q[HAND[side]] = h0 + s * (hand - h0)
            if not ik_only:
                for _ in range(5):
                    self.step()
        return worst

    def wait(self, sec, action=""):
        return self.move("right", sec=sec, action=action)
