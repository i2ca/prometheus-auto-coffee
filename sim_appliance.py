"""MuJoCo bench instruments. Only scalar instrument readings leave this adapter.

The level sensors, contact switches and scale are synthetic. The heater uses
plant time and the lid is fixed shut in this fixture. The fluid balance is
one-way: the scene's rigid masses and inertias remain constant during a pour.
"""

import numpy as np

from engine import mj
from handle import HandleSensor
from kettle_heater import KettleHeater
from kettle_liquid import KettleWater, cylinder_points
from serving import SERVE_XY
from skills import LIP


class Appliance:
    """Sample contacts after every physics step and integrate flow at 50 Hz."""

    def __init__(self, sim, *, hand="right", preboiled=False):
        m, d = sim.m, sim.d
        self._cup = d.body("copo")
        self._jar = d.body("chaleira")
        self._filter = d.body("coador")
        self._top = d.geom("tampo").xpos[2] + m.geom("tampo").size[2]
        self._button = m.geom("botao").id
        self._stroke = d.joint("curso").qpos
        self._handle = HandleSensor(m, d, hand)
        self._heat = KettleHeater()
        self._water = water = KettleWater(
            initial_ml=700, coffee_g=10, max_flow_ml_s=24, drain_coefficient=1.6
        )
        water.spout_local = LIP.copy()
        # Infer the inner wall, floor and lip from the calibrated collision mesh.
        wall = m.geom("copo_parede_00")
        self._foot_radius = m.geom("copo_fundo").size[0]
        water.cup_radius = wall.pos[0] - wall.size[0]
        water.cup_bottom = 2 * m.geom("copo_fundo").size[1]
        water.cup_top = wall.pos[2] + wall.size[2]
        water.cup_points = cylinder_points(water.cup_radius, water.cup_bottom, water.cup_top)
        water.cup_capacity_ml = (
            np.pi * water.cup_radius**2 * (water.cup_top - water.cup_bottom) * 1e6
        )
        self._dt = m.opt.timestep
        self._flow_steps = round(0.020 / self._dt)
        self._flow = self._peak_force = self._peak_stroke = self._peak_tilt = 0.0
        self._wrench = np.empty(6)
        # Index the relevant pairs once. The resting mug has about 100
        # contact points per step, most of which need no wrench calculation.
        self._pairs = pairs = np.zeros((m.ngeom, m.ngeom), dtype=np.int8)
        cup = np.flatnonzero(m.geom_bodyid == self._cup.id)
        table, stand = m.geom("tampo").id, m.geom("disco").id
        pairs[table, cup] = 1
        pairs[stand, cup] = 2
        pairs[m.geom("base_eletrica_corpo").id, m.geom("chaleira_corpo").id] = 3
        fingers = list(self._handle.fingers)
        pairs[self._button, fingers] = 4
        # Instrument both crosspieces too. A curled finger can transfer
        # the weight to the top of the handle as the wrist rotates.
        for rail in ("chaleira_alca_v", "chaleira_alca_c", "chaleira_alca_b"):
            pairs[m.geom(rail).id, fingers] = 5
            pairs[m.geom(rail).id, self._handle.palm] = 6
        self._pairs = pairs - pairs.T
        self._contacts(sim)
        if preboiled:
            self._heat.preboil(water.source_ml, self._seated, self._jar.xmat[8] > 0.99)
        self._sample_contacts = self._signals()
        self._total = np.zeros_like(self._sample_contacts)
        self._count = 0

    def _signals(self):
        return np.array(
            [self._stand_n, self._finger_n, self._palm_n, float(self._seated), float(self._table)]
        )

    def _contacts(self, sim):
        m, d = sim.m, sim.d
        i, j = d.contact.geom.T
        code = self._pairs[i, j]
        # The sign orients contact normals from each support surface upwards.
        vertical = d.contact.frame[:, 2] * np.sign(code)
        kind = np.abs(code)
        self._table = bool(np.any((kind == 1) & (vertical > 0.5)))
        self._seated = bool(np.any((kind == 3) & (vertical > 0.5)))
        self._stand_n = self._button_n = self._finger_n = self._palm_n = 0.0
        for k in np.flatnonzero((kind == 2) | (kind >= 4)):
            mj.mj_contactForce(m, d, k, self._wrench)
            normal = float(self._wrench[0])
            if kind[k] == 2 and vertical[k] > 0.5:
                self._stand_n += normal * vertical[k]
            elif kind[k] == 4:
                self._button_n += normal
            elif kind[k] == 5:
                self._finger_n += normal
            elif kind[k] == 6:
                self._palm_n += normal

    def step(self, sim):
        self._contacts(sim)
        # Like the right Dex3 pads, integrate the load over each 20 ms
        # sensor exposure. A single final physics substep can miss a load
        # transferred between fingers or rails within the same sample.
        self._total += self._signals()
        self._count += 1
        if self._count == self._flow_steps:
            self._sample_contacts = self._total / self._count
            self._total.fill(0)
            self._count = 0
        heat, water = self._heat, self._water
        stroke = float(self._stroke[0])
        self._peak_stroke = max(self._peak_stroke, stroke)
        self._peak_force = max(self._peak_force, self._button_n)
        self._peak_tilt = max(self._peak_tilt, 1 - float(self._jar.xmat[8]))
        # Convert the plunger travel to its equivalent angle on a 20 mm lever.
        heat.step(
            self._dt,
            water.source_ml,
            self._seated,
            self._jar.xmat[8] > 0.99,
            True,
            stroke / 0.020,
            self._button_n,
        )
        if heat.on:
            sim.m.geom_rgba[self._button] = [1, 0.54, 0.03, 1]
        elif heat.last_event == "automatic_boil_cutoff":
            sim.m.geom_rgba[self._button] = [0.08, 0.85, 0.36, 1]
        elif heat.last_event != "initial_cold":
            sim.m.geom_rgba[self._button] = [0.98, 0.06, 0.04, 1]

        # A full reservoir on its base is below the spout. Once any water
        # escapes, continue accounting for drainage and spills during transfer.
        if sim.steps % self._flow_steps == 0 and (
            self._jar.xmat[8] < 0.85 or water.discharged_ml > 0
        ):
            result = water.step(
                self._dt * self._flow_steps,
                *(
                    v
                    for body in (self._jar, self._filter, self._cup)
                    for v in (body.xpos, body.xmat.reshape(3, 3))
                ),
            )
            self._flow = float(result["flow_ml_s"])

    def read(self):
        """Return native scalars like a switch, thermometers, load cells and flow meters."""
        w, h = self._water, self._heat
        stand, fingers, palm, seated, table = self._sample_contacts
        on_stand = bool(stand > 0)
        return dict(
            seated=bool(seated),
            heating=bool(h.on),
            boiled=h.last_event == "automatic_boil_cutoff",
            temperature_c=float(h.temperature_C),
            water_ml=float(w.source_ml),
            received_ml=float(w.receiver_ml),
            spilled_ml=float(w.spilled_ml),
            flow_ml_s=self._flow,
            drained=bool(w.filter_ml < 0.05 and self._flow == 0),
            scale_g=float(stand * 1000 / 9.81 + w.receiver_ml) if on_stand else 0.0,
            filter_supported=on_stand,
            mug_supported=bool(table) or on_stand,
            # A 100 mm service pad closes under the full footprint of the mug.
            service_supported=bool(
                table and np.linalg.norm(self._cup.xpos[:2] - SERVE_XY) + self._foot_radius <= 0.050
            ),
            mug_upright=bool(self._cup.xmat[8] > 0.99),
            kettle_upright=bool(self._jar.xmat[8] > 0.99),
            handle_load=bool(fingers > 0 and palm > 0),
            handle_force_n=float(fingers + palm),
            handle_fingers_n=float(fingers),
            handle_palm_n=float(palm),
            switch_mm=max(0.0, float(self._stroke[0] * 1000)),
        )

    def audit(self):
        """Ground truth for the offline report only. Never part of a controller observation."""
        grip = self._handle.read()
        return dict(
            **self.read(),
            filter_offset_mm=float(
                np.linalg.norm(self._cup.xpos[:2] - self._filter.xpos[:2]) * 1000
            ),
            mug_height_mm=float((self._cup.xpos[2] - self._top) * 1000),
            kettle_lift_mm=float((self._jar.xpos[2] - self._top - 0.015) * 1000),
            peak_kettle_tilt_deg=float(np.degrees(np.arccos(np.clip(1 - self._peak_tilt, -1, 1)))),
            peak_switch_mm=1000 * self._peak_stroke,
            peak_switch_n=self._peak_force,
            input_energy_j=float(self._heat.input_energy_J),
            handle_fingers=int(grip.fingers),
            wrapped=bool(grip.wrapped),
            discharged_ml=float(self._water.discharged_ml),
            captured_ml=float(self._water.captured_ml),
            filter_ml=float(self._water.filter_ml),
        )
