"""Offline PhysX report fixtures. No Kit, model call, GPU or robot is required."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from isaac_sensors import Sensors
from kettle_switch import BUTTON_CENTER_M
from robot_signals import contact_kpa


@pytest.fixture
def rig(monkeypatch):
    names = ("robot", "table", "stand", "base", "switch", "mug", "kettle")
    paths = {key: f"/World/{key}" for key in names}
    state = {
        path: dict(ret_val=True, position=[0.0] * 3, rotation=[0.0, 0.0, 0.0, 1.0])
        for path in paths.values()
    }
    state[paths["switch"]]["position"] = list(BUTTON_CENTER_M)
    changes = []

    def attach(sensor, stage):
        sensor._physx = SimpleNamespace(get_rigidbody_transformation=state.__getitem__)
        sensor._path = str
        sensor._channels = {"/World/thumb": 0, "/World/middle": 3, "/World/palm": 6}
        sensor._set_color = changes.append

    monkeypatch.setattr(Sensors, "_attach", attach)
    sensors = Sensors(None, paths, 0.002)

    def sample(*events):
        # One report per 20 ms interval. Each event represents one substep.
        for a, b, shape, force in events:
            actor0, actor1 = "/World/" + a, "/World/" + b
            h = SimpleNamespace(
                actor0=actor0,
                actor1=actor1,
                collider0=actor0 + "/body",
                collider1=actor1 + "/" + shape,
                contact_data_offset=1,
                num_contact_data=1,
            )
            point = SimpleNamespace(normal=[0, 0, 1], impulse=[0.02, 0, 0.002 * force])
            sensors._on_contacts([h], [None, point])
        for _ in range(10):
            sensors.tick()
        return sensors.read()

    return sensors, sample, state, changes


def test_normal_force_integrated_across_both_contact_orders(rig):
    s, sample, _, _ = rig
    with pytest.raises(RuntimeError, match="sample"):
        s.pressure()
    sample()
    baseline = s.pressure()
    out = sample(("thumb", "mug", "wall", 3), ("mug", "middle", "tip", 4))
    assert all(type(v) in (bool, float) for v in out.values())
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert "mug" not in out and "pose" not in out
    np.testing.assert_allclose(contact_kpa(baseline, s.pressure()), [3, 0, 0, 4, 0, 0, 0, 0, 0])
    s.pressure().fill(0)
    out["seated"] = True
    assert not s.read()["seated"]
    assert s.pressure()[0, 0] > baseline[0, 0]
    sample()
    np.testing.assert_array_equal(s.pressure(), baseline)


def test_only_loaded_handle_rails_count_and_never_latch(rig):
    _, sample, _, _ = rig
    fingers = ("middle", "kettle", "handle_top", 8)
    assert not sample(fingers, ("palm", "kettle", "body", 90))["handle_load"]
    out = sample(fingers, ("palm", "kettle", "handle_bar", 6))
    assert out["handle_load"] and out["handle_force_n"] == pytest.approx(1.4)
    assert sample()["handle_force_n"] == 0


def test_switch_requires_travel_contact_and_power_interlock(rig):
    _, sample, state, changes = rig
    base = ("kettle", "base", "pad", 95)
    finger = ("middle", "switch", "plunger", 8)
    for _ in range(3):
        assert not sample(base, finger)["heating"]
    state["/World/switch"]["position"][2] -= 0.004
    assert not sample(base)["heating"]
    assert not sample(base, finger)["heating"]
    out = sample(base, finger)
    assert out["seated"] and out["heating"] and out["temperature_c"] > 25
    assert out["switch_mm"] == pytest.approx(4.0)
    assert not sample()["heating"]
    assert len(changes) == 2


@pytest.mark.parametrize("stroke_mm", [0, 4])
def test_switch_travel_tracks_lifted_and_tilted_handle(rig, stroke_mm):
    _, sample, state, _ = rig
    kettle = np.array([0.34, -0.20, 0.151])
    tilt = Rotation.from_euler("ZX", [-120, -65], degrees=True)
    offset = np.array(BUTTON_CENTER_M) - [0, 0, stroke_mm / 1000]
    state["/World/kettle"].update(position=kettle, rotation=tilt.as_quat())
    state["/World/switch"].update(position=kettle + tilt.apply(offset), rotation=tilt.as_quat())
    for _ in range(3):
        out = sample(("middle", "switch", "plunger", 8))
        assert out["switch_mm"] == pytest.approx(stroke_mm)
        assert not out["seated"] and not out["kettle_upright"] and not out["heating"]


@pytest.mark.parametrize("seated, tilt_deg", [(False, 0), (True, 15)])
def test_preboiled_kettle_requires_a_seated_upright_kettle(rig, seated, tilt_deg):
    sensors, sample, state, _ = rig
    contacts = [("kettle", "base", "pad", 95)] if seated else []
    state["/World/kettle"]["rotation"] = Rotation.from_euler("y", tilt_deg, degrees=True).as_quat()
    bench = sample(*contacts)
    assert bench["seated"] is seated and bench["kettle_upright"] == (tilt_deg == 0)
    with pytest.raises(ValueError):
        sensors.prepare_kettle()
    assert not sample(*contacts)["boiled"]


def test_preboiled_kettle_reports_real_cutoff_and_normal_cooling(rig):
    sensors, sample, _, changes = rig
    base = ("kettle", "base", "pad", 95)
    cold = sample(base)
    assert cold["temperature_c"] == 25 and not cold["boiled"] and not cold["heating"]
    sensors.prepare_kettle()
    hot = sample(base)
    assert hot["boiled"] and not hot["heating"] and 99.9 < hot["temperature_c"] <= 100
    assert hot["water_ml"] == 700 and hot["switch_mm"] == 0
    assert sensors._heat.input_energy_J > 0 and changes
    with pytest.raises(ValueError, match="already been used"):
        sensors.prepare_kettle()
    assert sample(base)["temperature_c"] < hot["temperature_c"]
    assert not sample()["seated"]


def test_filter_scale_service_pad_and_discharge_balance(rig):
    _, sample, state, _ = rig
    table = ("mug", "table", "top", 25)
    assert not sample(table)["service_supported"]
    state["/World/mug"]["position"] = [0.315, -0.335, 0.058]
    assert sample(table)["service_supported"]
    assert not sample(("mug", "stand", "post", 30))["filter_supported"]
    disc = ("mug", "stand", "disc", 19.62)
    state["/World/mug"]["position"] = [0.0, 0.0, 0.005]
    assert sample(disc)["scale_g"] == pytest.approx(200)
    # The fixture tilts the spout over the filter in the live PhysX pose buffer.
    state["/World/kettle"].update(
        rotation=Rotation.from_euler("y", -65, degrees=True).as_quat(),
        position=[0.21766063, 0.0, 0.22846196],
    )
    for _ in range(90):
        out = sample(disc)
    assert out["received_ml"] > 0 and not out["kettle_upright"] and out["flow_ml_s"] > 0
    state["/World/kettle"]["rotation"] = [0.0, 0.0, 0.0, 1.0]
    for _ in range(300):
        out = sample(disc)
    assert out["scale_g"] == pytest.approx(200 + out["received_ml"])
    assert out["drained"] and out["spilled_ml"] == 0
    assert out["water_ml"] + out["received_ml"] + 25 == pytest.approx(700)


def test_sensor_faults_abort_the_worker_step(rig):
    s, sample, state, _ = rig
    state["/World/mug"]["ret_val"] = False
    with pytest.raises(RuntimeError, match="pose"):
        sample()
    s._on_contacts([object()], [])
    with pytest.raises(RuntimeError, match="contacts"):
        s.tick()
