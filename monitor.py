"""Physical sensors, simulated appliance, liquid accounting and acceptance gates."""

import mujoco as mj
import numpy as np

from engine import TABLE
from handle import HandleSensor
from kettle_heater import KettleHeater
from kettle_liquid import KettleWater
from skills import LIP


def tilt(b):
    return float(np.degrees(np.arccos(np.clip(b.xmat[8], -1, 1))))


class Bench:
    def __init__(self, sim):
        self.sim = sim
        self.m = m = sim.m
        self.d = d = sim.d
        self.cup, self.jar, self.filter = (d.body(n) for n in ("copo", "chaleira", "coador"))
        self.handle = HandleSensor(sim.m, sim.d)
        self.grip = self.handle.read()
        self.base = d.body("base_eletrica")
        self.button = m.geom("botao").id
        self.stroke = d.joint("curso").qpos
        self.contacts = set()
        self.names = [m.body(i).name for i in m.geom_bodyid]
        self.heat = KettleHeater()
        self.water = KettleWater(
            initial_ml=700.0, coffee_g=10.0, max_flow_ml_s=24.0, drain_coefficient=1.6
        )
        self.water.spout_local = LIP.copy()
        self.flow = {}
        self.peak_stroke = self.peak_force = self.max_tilt = self.seconds_on_target = 0.0
        self.max_tip_error = 0.0
        self.activated = self.boiled = self.human_started = False
        self.cup_held = self.jar_held = self.seated = 0.0
        self.prohibited = set()
        self.max_penetration = 0.0
        self.peak_overlap = 0.0

    def has(self, a, b):
        return (a, b) in self.contacts or (b, a) in self.contacts

    def fingers(self, side, obj):
        return sum(
            any(self.has(f"{side}_hand_{finger}_{i}_link", obj) for i in (0, 1, 2))
            for finger in ("thumb", "middle", "index")
        )

    def human_start(self):
        if not self.passed(2) or self.activated:
            raise RuntimeError("Human assistance requires a seated mug and an idle kettle.")
        self.heat.human_start(
            self.water.source_ml,
            self.has("chaleira", "base_eletrica"),
            self.jar.xmat[8] > 0.99,
            True,
        )
        self.human_started = True

    def update(self, sim):
        d, m, dt = self.d, self.m, self.m.opt.timestep
        self.contacts.clear()
        force = 0.0
        if d.ncon:
            self.peak_overlap = max(self.peak_overlap, -float(d.contact.dist.min()))
        for k, (i, j) in enumerate(d.contact.geom):
            a, b = self.names[i], self.names[j]
            self.contacts.add((a, b))
            if self.button in (i, j) and "left_hand" in a + b:
                wrench = np.empty(6)
                mj.mj_contactForce(m, d, k, wrench)
                force += wrench[0]
            if "chave" in (a, b) and "base_eletrica" in (a, b):
                self.prohibited.add((a, b))
            if "hand" in a + b or "wrist" in a + b or "chaleira" in (a, b):
                self.max_penetration = max(self.max_penetration, -float(d.contact.dist[k]))
                if "coador" in (a, b) or "mesa" in (a, b):
                    self.prohibited.add((a, b))
        self.peak_force = max(self.peak_force, float(force))
        self.peak_stroke = max(self.peak_stroke, float(self.stroke[0]))
        jar_seated = self.has("chaleira", "base_eletrica")
        # A 20 mm lever would turn .15 rad when the plunger travels 3 mm.
        self.heat.step(
            dt * (100 if self.heat.on else 1),
            self.water.source_ml,
            jar_seated,
            self.jar.xmat[8] > 0.99,
            True,
            self.stroke[0] / 0.020,
            force,
        )
        if self.heat.on:
            self.activated = True
            m.geom_rgba[self.button] = [1.0, 0.54, 0.03, 1.0]
        if self.heat.last_event == "automatic_boil_cutoff":
            self.boiled = True
            m.geom_rgba[self.button] = [0.08, 0.85, 0.36, 1.0]
        self.cup_held = (
            self.cup_held + dt
            if self.cup.xpos[2] > TABLE + 0.05
            and self.fingers("right", "copo") >= 2
            and self.cup.xmat[8] > 0.985
            else 0.0
        )
        self.grip = self.handle.read()
        self.jar_held = (
            self.jar_held + dt
            if self.jar.xpos[2] > TABLE + 0.09 and self.grip.wrapped and not jar_seated
            else 0.0
        )
        self.seated = (
            self.seated + dt
            if self.has("coador", "copo")
            and self.cup_error() < 0.015
            and abs(self.cup.xpos[2] - TABLE - 0.005) < 0.001
            and self.cup.xmat[8] > 0.998
            and not any("right" in a + b and "copo" in (a, b) for a, b in self.contacts)
            else 0.0
        )
        if sim.steps % 10 == 0 and (self.jar.xmat[8] < 0.85 or self.water.discharged_ml > 0):
            self.flow = self.water.step(
                dt * 10,
                *(
                    v
                    for obj in (self.jar, self.filter, self.cup)
                    for v in (obj.xpos, obj.xmat.reshape(3, 3))
                ),
            )
            self.max_tilt = max(self.max_tilt, tilt(self.jar))
            if self.flow["flow_ml_s"] > 0:
                self.max_tip_error = max(self.max_tip_error, self.tip_error())
                if self.flow["jet_hits_filter"] and self.jar_held > 0 and self.seated > 0:
                    self.seconds_on_target += dt * 10

    def cup_error(self):
        return float(np.linalg.norm(self.cup.xpos[:2] - self.filter.xpos[:2]))

    def tip_error(self):
        tip = self.jar.xpos + self.jar.xmat.reshape(3, 3) @ LIP
        return float(np.linalg.norm(tip[:2] - self.filter.xpos[:2]))

    def passed(self, stage):
        if self.prohibited:
            return False
        return bool(
            [
                self.cup_held > 0.4,
                self.seated > 0.4,
                self.activated
                and (self.human_started or (self.peak_stroke > 0.0028 and self.peak_force > 0.5))
                and self.boiled,
                self.jar_held > 0.5 and tilt(self.jar) < 8 and self.boiled and self.seated > 0.4,
                self.boiled
                and self.seconds_on_target >= 1.5
                and self.max_tilt >= 58
                and self.water.receiver_ml > 10
                and self.water.spilled_ml < 0.1
                and self.seated > 0.4
                and self.jar_held > 0.5
                and tilt(self.jar) < 8,
            ][stage - 1]
        )

    def report(self):
        return dict(
            t=round(self.d.time, 3),
            cup_mm=round((self.cup.xpos[2] - TABLE) * 1000, 2),
            error_mm=round(self.cup_error() * 1000, 2),
            cup_deg=round(tilt(self.cup), 2),
            cup_fingers=self.fingers("right", "copo"),
            supported_s=round(self.seated, 3),
            stroke_mm=round(self.peak_stroke * 1000, 2),
            force_N=round(self.peak_force, 2),
            activated=self.activated,
            boiled=self.boiled,
            temp_C=round(self.heat.temperature_C, 2),
            lift_mm=round((self.jar.xpos[2] - TABLE - 0.015) * 1000, 2),
            jar_fingers=self.fingers("left", "chaleira"),
            handle_fingers=self.grip.fingers,
            palm_on_handle=self.grip.palm,
            fingers_through_handle=self.grip.through,
            wrapped_s=round(self.jar_held, 3),
            jar_deg=round(tilt(self.jar), 2),
            max_deg=round(self.max_tilt, 2),
            spout_max_mm=round(1000 * self.max_tip_error, 2),
            jet_s=round(self.seconds_on_target, 2),
            discharge_ml=round(self.water.discharged_ml, 2),
            received_ml=round(self.water.receiver_ml, 2),
            lost_ml=round(self.water.spilled_ml, 2),
            prohibited=sorted(self.prohibited),
            hand_wrist_jar_penetration_mm=round(self.max_penetration * 1000, 2),
            max_overlap_mm=round(self.peak_overlap * 1000, 2),
        )
