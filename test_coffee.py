"""Physical regression tests. All run offline, without callbacks to a real G1."""

import numpy as np
import pytest

import skills
from engine import IDENTITY, Sim, build, rot
from kettle_heater import KettleHeater
from kettle_liquid import KettleWater
from monitor import Bench
from vision import detect


def test_vision_rejects_blank_image():
    with pytest.raises(ValueError):
        detect(np.zeros((720, 960, 3), np.uint8), "mug")


def test_heat_requires_contact_and_seated_kettle():
    h = KettleHeater()
    for seated, force in [(True, 0.0), (False, 2.0)]:
        h.step(0.05, 700.0, seated, True, True, 0.16, force)
        assert not h.on
        h.step(0.1, 700.0, True, True, True)
    h.step(0.05, 700.0, True, True, True, 0.16, 1.0)
    assert h.on
    h.step(0.05, 700.0, False, True, True)
    assert not h.on


def test_off_target_spills():
    water = KettleWater(initial_ml=700.0)
    water.spout_local = skills.LIP
    R = rot("x", 67.0) @ rot("z", 90.0)
    water.step(
        0.02, np.array([0.3, 0, 0.27]) - R @ skills.LIP, R, [0, 0, 0], IDENTITY, [0, 0, 0], IDENTITY
    )
    assert water.discharged_ml == water.spilled_ml > 0
    assert not water.receiver_ml


def test_real_contact_and_release():
    s = Sim(build(cup=(0.325, -0.181), filter_xy=(0.337, -0.018)))
    b = Bench(s)
    s.hook = b.update
    s.wait(0.5)
    assert not b.passed(1) and not b.passed(2)
    assert s.m.neq == 0
    skills.pick_cup(s, [0.325, -0.181])
    assert b.passed(1) and b.fingers("right", "copo") == 3
    # This unit test supplies the position explicitly, bypassing the visual policy.
    skills.place_cup(s, [0.337, -0.018], b.cup.xpos[:2].copy())
    assert b.passed(2) and b.fingers("right", "copo") == 0


def test_button_travel_and_pocket():
    s = Sim()
    b = Bench(s)
    s.hook = b.update
    s.wait(0.5)
    skills.press_switch(s, [0.253, 0.234])
    s.wait(1.4)
    assert 0.003 < b.peak_stroke < 0.007
    assert b.peak_force < 2
    assert b.passed(3)


def test_handle_and_tilt():
    s = Sim()
    b = Bench(s)
    s.hook = b.update
    s.wait(0.5)
    skills.pick_kettle(s, [0.335, 0.15])
    assert b.jar_held > 0.5 and b.fingers("left", "chaleira") == 3
    skills.pour(s, [0.34, -0.014], hold=1.8)
    assert 60 < b.max_tilt < 70
    assert b.water.captured_ml > 20 and b.max_tip_error < 0.01
    assert not b.prohibited
    # Without the receiver or heater the full task must not be accepted.
    assert not b.passed(5)
