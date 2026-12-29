"""Approximate heating using a lumped energy balance.

The simulation assumes a rated power of 1200 W, an idealized switch and a
temperature cutoff. See docs/sources.md for the original model. The thermal
parameters and contact thresholds have not been calibrated on hardware.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class KettleHeater:
    ambient_C: float = 25.0
    temperature_C: float = 25.0
    boiling_C: float = 100.0
    rated_power_W: float = 1200.0
    efficiency: float = 0.85
    heat_loss_W_K: float = 2.4
    body_heat_capacity_J_K: float = 390.0
    water_heat_capacity_J_kg_K: float = 4180.0
    on: bool = False
    input_energy_J: float = 0.0
    delivered_energy_J: float = 0.0
    loss_energy_J: float = 0.0
    press_seconds: float = 0.0
    press_armed: bool = True
    last_event: str = "initial_cold"

    @staticmethod
    def ready(water_ml, seated, upright, lid_closed):
        return seated and upright and lid_closed and 500 <= water_ml <= 1800

    def human_start(self, water_ml, seated, upright, lid_closed):
        """Model a separate operator input without inventing fingertip contact."""
        if (
            self.on
            or self.temperature_C >= self.boiling_C - 1
            or not self.ready(water_ml, seated, upright, lid_closed)
        ):
            raise ValueError("Kettle is not ready for the simulated operator.")
        self.on = True
        self.last_event = "human_start"

    def preboil(self, water_ml, seated, upright):
        """Model an operator's prior heating cycle for a newly connected bench.

        Run only the thermal model up to its normal automatic cutoff. After
        setup, the water cools in plant time, including during planning.
        """
        if self.last_event != "initial_cold":
            raise ValueError("The kettle has already been used")
        self.human_start(water_ml, seated, upright, lid_closed=True)
        while self.on:
            previous = self.temperature_C
            self.step(1.0, water_ml, seated, upright, lid_closed=True)
            if self.on and self.temperature_C <= previous:
                raise ValueError("The kettle cannot reach boiling temperature")

    def step(
        self, dt, water_ml, seated, upright, lid_closed, rocker_angle_rad=0.0, robot_contact_N=0.0
    ):
        if not np.isfinite(dt) or dt <= 0 or water_ml < 0:
            raise ValueError("invalid time/water")
        safe = self.ready(water_ml, seated, upright, lid_closed)
        pressed = rocker_angle_rad > 0.14 and robot_contact_N > 0.5
        self.press_seconds = self.press_seconds + dt if pressed else 0.0
        if rocker_angle_rad < 0.04:
            self.press_armed = True
        if self.press_armed and self.press_seconds >= 0.04:
            self.press_armed = False
            if safe and self.temperature_C < self.boiling_C - 1:
                self.on = not self.on
                self.last_event = "physical_press_on" if self.on else "physical_press_off"
            else:
                self.last_event = "press_rejected_operating_conditions"
        if self.on and not safe:
            self.on = False
            self.last_event = "power_interlock"
        power = self.rated_power_W if self.on else 0.0
        loss = self.heat_loss_W_K * (self.temperature_C - self.ambient_C)
        capacity = self.body_heat_capacity_J_K + water_ml / 1000 * self.water_heat_capacity_J_kg_K
        delta = (self.efficiency * power - loss) * dt / capacity
        # Cut power at the crossing time; account only for the energy actually used.
        energized_dt = dt
        if self.on and self.temperature_C + delta >= self.boiling_C:
            energized_dt = dt * (self.boiling_C - self.temperature_C) / max(delta, 1e-12)
            self.temperature_C = self.boiling_C
            self.on = False
            self.last_event = "automatic_boil_cutoff"
            self.input_energy_J += power * energized_dt
            self.delivered_energy_J += self.efficiency * power * energized_dt
            self.loss_energy_J += loss * energized_dt
            remainder = dt - energized_dt
            cool = self.heat_loss_W_K * (self.temperature_C - self.ambient_C) * remainder
            self.temperature_C -= cool / capacity
            self.loss_energy_J += cool
        else:
            self.temperature_C += delta
            self.input_energy_J += power * dt
            self.delivered_energy_J += self.efficiency * power * dt
            self.loss_energy_J += loss * dt
        return asdict(self)
