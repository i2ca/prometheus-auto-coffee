"""Resume the simulated coffee scene without a renderer or a physical adapter."""

import json
from dataclasses import asdict

import numpy as np
import pytest

import skills
from engine import Sim, build, mj
from monitor import Bench
from task_checkpoint import restore_checkpoint, save_checkpoint

SCENE = {"cup": [0.325, -0.181], "filter_xy": [0.337, -0.018]}


def fixture():
    sim = Sim(build(**SCENE))
    bench = Bench(sim)
    sim.hook = bench.update
    return sim, bench


def integration(sim):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mj.mj_stateSize(sim.m, spec))
    mj.mj_getState(sim.m, sim.d, values, spec)
    return values


def test_checkpoint_continues_grasp_heat_and_liquid_exactly(tmp_path):
    sim, bench = fixture()
    sim.wait(0.5)
    skills.pick_cup(sim, SCENE["cup"])
    assert bench.passed(1)
    # Include active heating and draining so a reset of either model is observable.
    bench.heat.human_start(bench.water.source_ml, True, True, True)
    bench.water.source_ml -= 30
    bench.water.discharged_ml = bench.water.captured_ml = bench.water.filter_ml = 30.0
    sim.wait(0.1, "Hold mug")
    path = tmp_path / "checkpoints" / "grasp.json"
    landmarks = {"mug": np.asarray(SCENE["cup"])}
    before = integration(sim)
    save_checkpoint(path, sim, bench, "pick_up_mug", SCENE, landmarks)
    np.testing.assert_array_equal(integration(sim), before)

    resumed, measured = fixture()
    assert restore_checkpoint(path, resumed, measured, SCENE) == (
        "pick_up_mug",
        {"mug": SCENE["cup"]},
    )
    assert measured.passed(1) and measured.heat.on and measured.flow
    assert bench.contacts == measured.contacts and bench.grip == measured.grip
    assert resumed.action == sim.action and resumed.steps == sim.steps
    np.testing.assert_array_equal(resumed.m.geom_rgba, sim.m.geom_rgba)
    np.testing.assert_array_equal(resumed.q, sim.q)
    np.testing.assert_array_equal(integration(resumed), before)
    sim.wait(0.18)
    resumed.wait(0.18)
    np.testing.assert_array_equal(integration(resumed), integration(sim))
    assert asdict(bench.heat) == asdict(measured.heat)
    assert asdict(bench.water) == asdict(measured.water)
    assert bench.flow == measured.flow and bench.report() == measured.report()


def test_reject_mismatched_and_damaged_checkpoint_without_motion(tmp_path):
    sim, bench = fixture()
    sim.wait(0.1)
    path = tmp_path / "sim.json"
    save_checkpoint(path, sim, bench, "wait_for_boil", SCENE, {})
    sim.wait(0.1)
    before = integration(sim)
    with pytest.raises(ValueError, match="scene"):
        restore_checkpoint(path, sim, bench, {})
    data = json.loads(path.read_text())
    data["integration"][4] += 1.0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        restore_checkpoint(path, sim, bench, SCENE)
    data["integration"][4] = float("nan")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid simulation checkpoint"):
        restore_checkpoint(path, sim, bench, SCENE)
    path.write_text('{"format":')
    with pytest.raises(ValueError, match="Invalid simulation checkpoint"):
        restore_checkpoint(path, sim, bench, SCENE)
    np.testing.assert_array_equal(integration(sim), before)


def test_unusable_checkpoint_does_not_replace_last_result(tmp_path):
    sim, bench = fixture()
    path = tmp_path / "sim.json"
    save_checkpoint(path, sim, bench, "pick_up_mug", SCENE, {})
    original = path.read_bytes()
    with pytest.raises(ValueError):
        save_checkpoint(path, sim, bench, "bad", SCENE, {"mug": [0.35, np.nan]})
    bench.prohibited.add(("left_hand_thumb_0_link", "mesa"))
    with pytest.raises(ValueError):
        save_checkpoint(path, sim, bench, "unsafe", SCENE, {})
    assert original == path.read_bytes()
