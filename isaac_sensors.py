"""PhysX contact, pressure, heat and flow signals for the Isaac Sim worker.

Only pressure() and read() cross the sensor boundary. The plant uses actor poses
and impulses internally, without giving the controller access to scene geometry.
PhysX reports impulses in N s. Accumulate the contact manifold over one Dex3
exposure before converting to forces, so reading twice cannot consume a sample.
"""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from kettle_heater import KettleHeater
from kettle_liquid import KettleWater, cylinder_points
from kettle_switch import BUTTON_CENTER_M

_PADS = {
    "right_hand_thumb_1_link": 0,
    "right_hand_thumb_2_link": 1,
    "right_hand_middle_0_link": 2,
    "right_hand_middle_1_link": 3,
    "right_hand_index_0_link": 4,
    "right_hand_index_1_link": 5,
    "right_hand_palm_link": 6,
}
# The same calibrated cup, service pad and spout as the other bench. Avoid
# importing its physics engine or desktop I/O in Kit's Python environment.
_FOOT_RADIUS = 0.0385 * (70 / 80)
_SERVE_XY = (0.315, -0.335)
_SWITCH_COLORS = {
    "physical_press_on": (1.0, 0.54, 0.03),
    "automatic_boil_cutoff": (0.08, 0.85, 0.36),
}
_OFF = (0.98, 0.06, 0.04)


def _reservoir():
    water = KettleWater(initial_ml=700, coffee_g=10, max_flow_ml_s=24, drain_coefficient=1.6)
    water.spout_local = np.array([-0.059178, 0.0, 0.201533])
    water.cup_radius = 0.037 * (70 / 80)
    water.cup_bottom = 0.006 * (83 / 90)
    water.cup_top = 0.083
    height = water.cup_top - water.cup_bottom
    water.cup_points = cylinder_points(water.cup_radius, water.cup_bottom, water.cup_top)
    water.cup_capacity_ml = np.pi * water.cup_radius**2 * height * 1e6
    return water


class Sensors:
    """Attach before starting PhysX and tick once after each completed physics step."""

    def __init__(self, stage, paths, dt):
        if not 0 < dt <= 0.020 or not np.isclose(round(0.020 / dt) * dt, 0.020):
            raise ValueError("Physics steps must divide the 20 ms sensor period")
        self._dt = dt
        self._steps = round(0.020 / dt)
        self._count = 0
        self._paths = paths
        self._heat = KettleHeater()
        self._water = _reservoir()
        self._flow = 0.0
        self._color = _OFF
        self._error = None
        self._reading = None
        self._pads = np.zeros(9)
        self._inputs = dict.fromkeys(("table", "stand", "base", "switch", "fingers", "palm"), 0.0)
        self._pressure = np.full((9, 12), 30_000.0)
        self._pressure[:, 0] = 101_325.0
        self._rails = {f"{paths['kettle']}/handle_{name}" for name in ("top", "bottom", "bar")}
        self._attach(stage)

    def _attach(self, stage):
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

        self._physx = get_physx_interface()
        self._path = lru_cache(maxsize=256)(lambda key: str(PhysicsSchemaTools.intToSdfPath(key)))
        self._channels = {}
        for link in Usd.PrimRange(stage.GetPrimAtPath(self._paths["robot"])):
            if not link.HasAPI(UsdPhysics.RigidBodyAPI) or link.GetName() not in _PADS:
                continue
            self._channels[str(link.GetPath())] = _PADS[link.GetName()]
            PhysxSchema.PhysxContactReportAPI.Apply(link).CreateThresholdAttr().Set(0.0)
        if set(self._channels.values()) != set(range(7)):
            raise RuntimeError(f"Missing right Dex3 contact links. Found {tuple(self._channels)}")
        switch = stage.GetPrimAtPath(self._paths["switch"])
        plunger = UsdGeom.Gprim(switch.GetChild("plunger")).GetDisplayColorAttr()
        self._set_color = lambda rgb: plunger.Set([Gf.Vec3f(*rgb)])
        api = get_physx_simulation_interface()
        self._subscription = api.subscribe_contact_report_events(self._on_contacts)

    def _pose(self, name):
        path = self._paths[name]
        result = self._physx.get_rigidbody_transformation(path)
        if not result.get("ret_val"):
            raise RuntimeError(f"PhysX cannot report the pose of {path}")
        # PhysX returns carb.Float3 and carb.Float4 in world XYZW convention.
        point = np.array(tuple(result["position"]), dtype=float)
        rotation = Rotation.from_quat(tuple(result["rotation"])).as_matrix()
        if not np.isfinite(point).all() or not np.isfinite(rotation).all():
            raise RuntimeError(f"Invalid pose of {path}")
        return point, rotation

    def _on_contacts(self, headers, contacts):
        try:
            for h in headers:
                if not h.num_contact_data:
                    continue
                a, b = self._path(h.actor0), self._path(h.actor1)
                ca, cb = self._path(h.collider0), self._path(h.collider1)
                for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    data = contacts[i]
                    n, v = data.normal, data.impulse
                    impulse = abs(v[0] * n[0] + v[1] * n[1] + v[2] * n[2])
                    # PhysX normals point from the second collider to the first.
                    self._contact(a, b, cb, impulse, n[2])
                    self._contact(b, a, ca, impulse, -n[2])
        except Exception as exc:
            # Kit may log and swallow callback exceptions. Fail the next sample
            # instead of publishing plausible readings after a decoding error.
            self._error = exc

    def _contact(self, actor, other, collider, impulse, up):
        p = self._paths
        pad = self._channels.get(actor)
        if pad is not None:
            self._pads[pad] += impulse
            if other == p["switch"] and pad < 6:
                self._inputs["switch"] += impulse
            elif other == p["kettle"] and collider in self._rails:
                self._inputs["palm" if pad == 6 else "fingers"] += impulse
        elif up > 0.5:
            if actor == p["mug"]:
                if other == p["table"]:
                    self._inputs["table"] += impulse * up
                elif other == p["stand"] and collider == p["stand"] + "/disc":
                    self._inputs["stand"] += impulse * up
            elif actor == p["kettle"] and other == p["base"] and collider == p["base"] + "/pad":
                self._inputs["base"] += impulse * up

    def tick(self):
        """Publish one simultaneous pressure and instrument sample every 20 ms."""
        if self._error is not None:
            raise RuntimeError("Failed to sample PhysX contacts") from self._error
        self._count += 1
        if self._count < self._steps:
            return
        interval = self._count * self._dt
        self._count = 0
        forces = {name: value / interval for name, value in self._inputs.items()}
        if not np.isfinite(self._pads).all() or not np.isfinite(list(forces.values())).all():
            raise RuntimeError("Non-finite PhysX contact impulse")
        # One active 100 mm² taxel per pad, measured in Pa.
        self._pressure[:, 0] = 101_325.0 + self._pads / (interval * 1e-4)
        self._pads.fill(0)
        for key in self._inputs:
            self._inputs[key] = 0.0
        kettle, kr = self._pose("kettle")
        mug, mr = self._pose("mug")
        switch, _ = self._pose("switch")
        # Project onto the slide axis in the moving handle. Lifting or tilting
        # the whole kettle changes world height without depressing the button.
        stroke = max(0.0, BUTTON_CENTER_M[2] - (switch - kettle) @ kr[:, 2])
        w, h = self._water, self._heat
        seated = bool(forces["base"] > 0)
        upright = bool(kr[2, 2] > 0.99)
        h.step(interval, w.source_ml, seated, upright, True, stroke / 0.020, forces["switch"])
        color = _SWITCH_COLORS.get(h.last_event, _OFF)
        if color != self._color:
            self._set_color(color)
            self._color = color
        if kr[2, 2] < 0.85 or w.discharged_ml > 0:
            result = w.step(interval, kettle, kr, *self._pose("stand"), mug, mr)
            self._flow = float(result["flow_ml_s"])
        stand = forces["stand"]
        table = forces["table"] > 0
        palm, fingers = forces["palm"], forces["fingers"]
        self._reading = dict(
            seated=seated,
            heating=bool(h.on),
            boiled=h.last_event == "automatic_boil_cutoff",
            temperature_c=float(h.temperature_C),
            water_ml=float(w.source_ml),
            received_ml=float(w.receiver_ml),
            spilled_ml=float(w.spilled_ml),
            flow_ml_s=self._flow,
            drained=bool(w.filter_ml < 0.05 and self._flow == 0),
            scale_g=float(stand * 1000 / 9.81 + w.receiver_ml) if stand > 0 else 0.0,
            filter_supported=bool(stand > 0),
            mug_supported=bool(table or stand > 0),
            service_supported=bool(
                table and np.linalg.norm(mug[:2] - _SERVE_XY) + _FOOT_RADIUS <= 0.050
            ),
            mug_upright=bool(mr[2, 2] > 0.99),
            kettle_upright=upright,
            handle_load=bool(fingers > 0 and palm > 0),
            handle_force_n=float(fingers + palm),
            handle_fingers_n=float(fingers),
            handle_palm_n=float(palm),
            switch_mm=float(stroke * 1000),
        )

    def prepare_kettle(self):
        """Initialize a fresh thermal cycle from the last support and tilt sample."""
        bench = self.read()
        self._heat.preboil(self._water.source_ml, bench["seated"], bench["kettle_upright"])

    def read(self):
        if self._reading is None:
            raise RuntimeError("Waiting for a complete PhysX instrument sample")
        return self._reading.copy()

    def pressure(self):
        if self._reading is None:
            raise RuntimeError("Waiting for a complete PhysX pressure sample")
        return self._pressure.copy()

    def close(self):
        self._subscription = None
