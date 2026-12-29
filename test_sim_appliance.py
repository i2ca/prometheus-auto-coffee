"""Offline tests for the calibrated bench and its sensor boundary."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import right_switch
import sim_body
import skills
from engine import HAND, OPEN, Sim, build, mj, xyz
from kettle_switch import BUTTON_OFFSET_M
from motion_control import resolve_target
from real_motion import PERIOD
from sequence_ik import SequenceIK
from serving import SERVE_XY
from sim_appliance import Appliance
from sim_fixture import KETTLE_XY
from test_sim_body import Clock


@pytest.mark.parametrize("xy, served", [(sim_body.DEFAULT_XY, False), (SERVE_XY, True)])
def test_cold_bench_and_service_pad(xy, served):
    with sim_body.SimBody(xy) as body:
        body.connect_bench()
        s = body.instruments()
        assert s.pop("left_rad") == pytest.approx(-OPEN, abs=0.001)
        assert all(type(v) in (bool, float) for v in s.values())
        assert json.loads(json.dumps(s, allow_nan=False)) == s
        assert s["seated"] and s["kettle_upright"] and s["mug_upright"]
        assert s["mug_supported"] and s["service_supported"] is served
        assert not s["filter_supported"] and s["scale_g"] == 0
        assert not s["heating"] and not s["boiled"]
        assert s["temperature_c"] == 25 and s["water_ml"] == 700
        assert not s["handle_load"] and s["handle_force_n"] == 0
        assert not {"wrapped", "filter_offset_mm", "mug_height_mm", "kettle_lift_mm"} & s.keys()


def test_preboiled_kettle_runs_to_cutoff_without_a_finger_press_then_cools():
    with sim_body.SimBody(clock=Clock()) as body, body.lock:
        device = Appliance(body.sim, preboiled=True)
        hot = device.audit()
        assert hot["seated"] and hot["kettle_upright"]
        assert hot["boiled"] and not hot["heating"] and 99.9 < hot["temperature_c"] <= 100
        assert hot["water_ml"] == 700 and hot["input_energy_j"] > 0
        assert hot["peak_switch_n"] == hot["peak_switch_mm"] == 0
        # A prior cutoff alone is insufficient once the original water cools.
        for _ in range(240):
            device._heat.step(1, hot["water_ml"], True, True, True)
        device.step(body.sim)
        cooled = device.read()
        assert cooled["boiled"] and not cooled["heating"] and cooled["temperature_c"] < 90


def test_preboiling_rejects_a_kettle_off_its_base():
    with sim_body.SimBody(clock=Clock()) as body, body.lock:
        sim = body.sim
        sim.d.joint("chaleira_livre").qpos[2] += 0.05
        mj.mj_forward(sim.m, sim.d)
        assert not Appliance(sim).read()["seated"]
        with pytest.raises(ValueError):
            Appliance(sim, preboiled=True)


@pytest.mark.usefixtures("initial_arm_fixture")
def test_right_switch_press_in_the_bilateral_servo():
    clock = Clock()
    with sim_body.SimBody(writable=True, clock=clock) as body:
        body.connect_bench()
        planner = SequenceIK(body.read(), sim_body.BENCH.table_z_m)
        planner.q[HAND["left"]] = -OPEN
        planner.q[HAND["right"]] = OPEN
        switch = np.array([*KETTLE_XY, 0]) + [*BUTTON_OFFSET_M, 0]
        anchors = {"switch": switch}
        port = SimpleNamespace(origin=anchors.__getitem__, wrist=planner.wrist)
        # A successful switch signal alone would miss a simultaneous strike
        # against the angled kettle handle. Check every physics substep here.
        model = body.sim.m
        robot = model.body_rootid[model.geom_bodyid] == model.body("pelvis").id
        touched = set()

        def audit_contacts(sim):
            a, b = sim.d.contact.geom.T
            external = robot[a] != robot[b]
            touched.update(np.where(robot[a], b, a)[external])

        body.sim.hook = audit_contacts
        body.arm()
        (commands,) = right_switch.batches("turn_on_kettle")
        for command in commands:
            if command.op == "hold":
                path = [planner.q] * round(command.seconds / PERIOD)
            else:
                assert command.side == "right"
                target = resolve_target(port, command)
                path = planner.compile(command.side, seconds=command.seconds, **vars(target))
            for q in path:
                state = body.read()
                state.q[HAND["left"]] = body.instruments()["left_rad"]
                planner.check(state.q)
                body.send_sequence(q, gravity=planner.gravity(state, q))
                clock.sleep(PERIOD)
        reading = body.instruments()
        assert touched == {model.geom("botao").id}
        assert reading["heating"] and not reading["boiled"]
        assert reading["seated"] and reading["switch_mm"] == 0
        evidence = body._appliance.audit()
        assert 2.8 < evidence["peak_switch_mm"] < 7
        assert evidence["peak_switch_n"] > 0.5
        # At 1200 W this short trajectory cannot boil 700 mL of water.
        assert 0 < evidence["input_energy_j"] <= clock.now * 1200
        assert 25 < reading["temperature_c"] < 30
        assert body.sim.d.actuator_force[20] == 0


def test_stand_scale_responds_to_water_delivery(monkeypatch):
    """Isolate the instrument model with a receiver already on the stand."""

    def on_stand(xml):
        sim_body._configure(xml)
        cup = xml.find(".//body[@name='copo']")
        pos = np.fromstring(cup.get("pos"), sep=" ")
        pos[2] += 0.005
        cup.set("pos", xyz(pos))

    sim = Sim(build(cup=(0.334, -0.019), configure=on_stand))
    device = Appliance(sim, hand="left")
    sim.hook = device.step
    sim.wait(0.2)
    tare = sim.m.body("copo").mass[0] * 1000
    assert device.read()["filter_supported"]
    assert device.read()["scale_g"] == pytest.approx(tare, abs=0.1)

    # Drive the bench with the archived physical test fixture. The robot
    # controller has no access to the scene landmarks used in this test.
    monkeypatch.setattr(skills, "TABLE", device._top)
    skills.pick_kettle(sim, [0.335, 0.15])
    assert device.read()["handle_load"] and not device.read()["seated"]
    sim.wait(0.56)
    skills.pour(sim, [0.34, -0.014], hold=2.4)
    assert not device.read()["drained"]
    sim.wait(12)
    wet = device.read()
    assert wet["drained"] and wet["spilled_ml"] == 0 and wet["received_ml"] > 0
    assert wet["scale_g"] == pytest.approx(tare + wet["received_ml"], abs=0.1)
    # The wetted paper and 10 g of coffee retain 5 mL and 20 mL respectively.
    assert wet["received_ml"] + wet["water_ml"] + 25 == pytest.approx(700)
    assert sim.m.body("copo").mass[0] * 1000 == tare


def test_handle_force_integrates_one_sensor_sample_without_sticking(monkeypatch):
    """A contact between physics substeps must not be lost or carried to the next sample."""
    with sim_body.SimBody(clock=Clock()) as body, body.lock:
        sensor = Appliance(body.sim)
        monkeypatch.setattr(sensor, "_contacts", lambda sim: None)
        for i in range(body._steps):
            sensor._finger_n = 8.0 if i < body._steps // 2 else 0.0
            sensor.step(body.sim)
        assert sensor.read()["handle_force_n"] == pytest.approx(4.0)
        for _ in range(body._steps):
            sensor.step(body.sim)
        assert sensor.read()["handle_force_n"] == 0.0
