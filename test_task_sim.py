"""Exercise the nine-task machine with rendered measurements and free-body contacts."""

from threading import Event

import numpy as np
import pytest

from archive import full_scene as task_sim
from archive.full_scene import SimTasks
from engine import TABLE, Sim
from monitor import Bench, tilt
from serving import SERVE_XY
from task_checkpoint import restore_checkpoint
from task_machine import KEYS, TASKS, Blocked, Machine, plan


def session(folder, resume=None, human=False):
    options = {
        "scene": {},
        "video": False,
        "open-browser": False,
        "policy": "local",
        "resume": resume,
        "serve-xy": None,
        "human-kettle": human,
    }
    return SimTasks(options, folder, Event(), lambda *args: None)


def test_live_clock_excludes_thinking_time_and_interrupts_wait(tmp_path, monkeypatch):
    port = session(tmp_path)
    clock = 100.0

    def advance(seconds):
        nonlocal clock
        assert seconds >= 0
        clock += seconds
        return False

    monkeypatch.setattr(task_sim, "monotonic", lambda: clock)
    monkeypatch.setattr(port.cancelled, "wait", advance)
    monkeypatch.setattr(port, "frame", lambda: None)
    port.sim.wait(0.2)
    assert clock == 100.0  # Headless runs have no wall-clock delay.
    port.options["open-browser"] = True
    port.sim.wait(0.2)
    for pause in (0, 8.5):
        clock += pause
        start = clock
        port.sim.wait(0.5)
        assert clock - start == pytest.approx(0.5, abs=0.021)
    monkeypatch.setattr(port.cancelled, "wait", lambda seconds: True)
    with pytest.raises(InterruptedError):
        port.sim.wait(0.5)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """Pay for one full trial. Each check below reads its own measured boundaries."""
    folder = tmp_path_factory.mktemp("coffee")
    with session(folder) as port:
        machine = Machine(plan(dict.fromkeys(KEYS, True)))
        machine.run(port)
        assert machine.current is None
        assert machine.status == dict.fromkeys(KEYS, "passed")
        assert not port.bench.prohibited and not port.assistance
    paths = sorted((folder / "checkpoints").glob("*.json"))
    assert [p.stem for p in paths] == [f"{task.number:02d}-{task.id}" for task in TASKS]
    return dict(zip(KEYS, paths, strict=True))


@pytest.fixture
def after(checkpoints):
    bench = Bench(Sim())

    def measure(key):
        restored, _ = restore_checkpoint(checkpoints[key], bench.sim, bench, {})
        assert restored == key
        return bench

    return measure


def test_empty_mug_held_then_released_under_filter(after):
    b = after("pick_up_mug")
    assert b.cup.xpos[2] - TABLE > 0.06 and tilt(b.cup) < 5
    assert b.cup_held > 0.4 and b.fingers("right", "copo") >= 2
    assert not b.has("copo", "mesa") and b.water.receiver_ml == 0

    b = after("place_mug_under_filter")
    assert b.has("copo", "coador") and b.cup_error() < 0.01 and b.seated > 0.4
    assert not b.fingers("right", "copo") and not b.heat.on


def test_button_press_and_automatic_cutoff_are_separate_states(after):
    b = after("turn_on_kettle")
    assert b.peak_stroke > 0.0028 and b.peak_force > 0.5
    assert b.heat.on and not b.boiled and not b.human_started
    assert b.heat.ambient_C < b.heat.temperature_C < b.heat.boiling_C
    pressed = b.sim.d.time

    b = after("wait_for_boil")
    assert b.sim.d.time > pressed and b.boiled and not b.heat.on
    assert b.heat.last_event == "automatic_boil_cutoff" and b.heat.temperature_C > 99
    assert b.has("chaleira", "base_eletrica")


def test_kettle_lift_pour_and_return(after):
    b = after("pick_up_kettle")
    assert b.grip.wrapped and b.grip.fingers == 3 and b.jar_held > 0.5
    assert not b.has("chaleira", "base_eletrica") and b.jar.xpos[2] > TABLE + 0.15

    b = after("pour_water")
    assert b.max_tilt > 58 and b.seconds_on_target > 1.5
    assert b.grip.wrapped and tilt(b.jar) < 8 and b.flow["flow_ml_s"] < 0.01
    assert b.water.receiver_ml > 50 and b.water.filter_ml > 0
    poured = b.water.receiver_ml + b.water.filter_ml

    b = after("return_kettle")
    assert b.has("chaleira", "base_eletrica") and tilt(b.jar) < 5
    assert np.linalg.norm(b.jar.xpos[:2] - b.base.xpos[:2]) < 0.015
    assert not b.grip.palm and not b.fingers("left", "chaleira")
    assert b.water.filter_ml < 0.05 and b.water.receiver_ml == pytest.approx(poured, abs=0.05)


def test_coffee_stays_in_mug_through_service(after):
    b = after("pick_up_coffee")
    assert b.cup_held > 0.4 and b.cup_error() > 0.09 and b.cup.xpos[2] > TABLE + 0.05
    assert b.fingers("right", "copo") >= 2 and not b.has("copo", "coador")
    drink = b.water.receiver_ml
    assert drink > 90

    b = after("serve_coffee")
    assert b.has("copo", "mesa") and tilt(b.cup) < 5 and not b.fingers("right", "copo")
    assert np.linalg.norm(b.cup.xpos[:2] - SERVE_XY) < 0.015
    assert b.water.receiver_ml == pytest.approx(drink, abs=0.05)
    assert b.water.spilled_ml < 0.1 and abs(b.flow["mass_balance_error_ml"]) < 1e-7


def test_fresh_scene_cannot_start_at_placement_or_any_later_task(tmp_path):
    with session(tmp_path) as port:
        initial = port.sim.d.qpos.copy()
        steps = port.sim.steps
        for task in TASKS[1:]:
            machine = Machine(plan(dict.fromkeys(KEYS, True), start=task.id))
            with pytest.raises(Blocked, match=task.id):
                machine.run(port)
            assert machine.current == task and machine.status[task.id] == "blocked"
            assert port.sim.steps == steps
            np.testing.assert_array_equal(port.sim.d.qpos, initial)
    assert not (tmp_path / "checkpoints").exists()


def test_resume_after_switch_only_waits_for_heat(checkpoints, tmp_path):
    with session(tmp_path, checkpoints["turn_on_kettle"]) as port:
        assert port.after == "turn_on_kettle" and port.bench.heat.on
        machine = Machine(plan(dict.fromkeys(KEYS[:4], True), after=port.after))
        assert machine.selected == (TASKS[3],)
        machine.run(port)
        assert port.bench.boiled and not port.bench.heat.on
        assert machine.status["wait_for_boil"] == "passed"
        assert machine.status["turn_on_kettle"] == "skipped"
    paths = list((tmp_path / "checkpoints").glob("*.json"))
    assert len(paths) == 1
    assert paths[0].read_bytes() == checkpoints["wait_for_boil"].read_bytes()


@pytest.mark.parametrize("human", [False, True])
def test_skipping_switch_does_not_start_heating_without_assistance(checkpoints, tmp_path, human):
    with session(tmp_path, checkpoints["place_mug_under_filter"], human) as port:
        machine = Machine(plan({"wait_for_boil": True}, after=port.after))
        if human:
            machine.run(port)
            assert port.bench.human_started and port.bench.boiled
            assert port.assistance and port.bench.peak_stroke < 0.0028
        else:
            with pytest.raises(Blocked, match="wait_for_boil"):
                machine.run(port)
            assert not port.bench.activated and not port.assistance
        assert machine.status["turn_on_kettle"] == "skipped"
