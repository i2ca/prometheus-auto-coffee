"""Replay only synthetic camera decisions through the historical simulation benchmark."""

import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest

import gpt_cli
import head_vision
from archive import full_scene as task_sim
from cli_config import DEFAULTS
from coffee_motion import CoffeeMotion
from motion_control import Replan
from primitives import VERSION, Command
from task_machine import TASKS, Machine


def test_recorded_astra_program_runs_on_head_rgb_without_map(tmp_path, monkeypatch):
    record = json.loads(
        Path(__file__).with_name("demo").joinpath("primitives", "coffee.json").read_text()
    )
    assert record["simulation_only"] and record["protocol"] == VERSION
    decisions = iter(record["decisions"])
    called = []

    def replay(cli, image, prompt, schema, **kwargs):
        assert cli == "offline" and image.name == "head.png"
        called.append(image.parent.name)
        task = image.parent.parent.name
        if image.parent.name == "localization":
            return record["localizations"][task]
        event = next(decisions)
        assert event["task"] == task[3:] and event["round"] == int(image.parent.name)
        return {k: event[k] for k in ("action", "commands", "evidence")}

    monkeypatch.setattr(gpt_cli, "resolve_codex", lambda: "offline")
    monkeypatch.setattr(head_vision, "resolve_codex", lambda: "offline")
    monkeypatch.setattr(gpt_cli, "codex", replay)
    monkeypatch.setattr(head_vision, "codex", replay)
    monkeypatch.setattr(task_sim, "detect", lambda *a: pytest.fail("Unexpected overhead fallback"))
    machine = Machine(TASKS)
    with task_sim.SimTasks(
        DEFAULTS | {"open-browser": False}, tmp_path, Event(), lambda *a: None
    ) as port:
        machine.run(port)
        assert set(machine.status.values()) == {"passed"}
        assert port.measurements()["received_ml"] == pytest.approx(
            record["measurements"]["received_ml"], abs=1.0
        )
        assert port.measurements()["serving_error_mm"] < 15
        assert not port.bench.prohibited
    assert len(called) == 29 and next(decisions, None) is None


def test_preflight_detects_unreachable_second_pose_before_moving(tmp_path):
    opts = DEFAULTS | {"open-browser": False, "scene": {"cup": [0.315, -0.175]}}
    with task_sim.SimTasks(opts, tmp_path, Event(), lambda *a: None) as port:
        port.landmarks["mug"] = [0.315, -0.175]
        motion = CoffeeMotion(port, TASKS[0])
        commands = [
            Command("pose", "right", "mug", (-110, -148, z, 0, 0, 0), 1.4) for z in (155, 50)
        ]
        q = port.sim.q.copy()
        before = port.sim.d.qpos.copy()
        steps = port.sim.steps
        with pytest.raises(Replan, match="Command 2 rejected"):
            motion.preflight(commands, Event())
        assert port.sim.steps == steps
        np.testing.assert_array_equal(q, port.sim.q)
        np.testing.assert_array_equal(before, port.sim.d.qpos)


def test_recorded_pickup_with_no_example_batches(tmp_path, monkeypatch):
    record = json.loads(
        Path(__file__).with_name("demo").joinpath("primitives", "mug-no-examples.json").read_text()
    )
    decisions = iter(record["decisions"])

    def replay(cli, image, prompt, schema, **kwargs):
        data = json.loads((image.parent / "observation.json").read_text())
        assert not data["example_batches"]
        assert data["measured"]["calibration"] == record["calibration"]
        event = next(decisions)
        return {k: event[k] for k in ("action", "commands", "evidence")}

    monkeypatch.setattr(gpt_cli, "resolve_codex", lambda: "offline")
    monkeypatch.setattr(head_vision, "resolve_codex", lambda: "offline")
    monkeypatch.setattr(gpt_cli, "codex", replay)
    monkeypatch.setattr(head_vision, "codex", lambda *args, **kw: record["localization"])
    opts = DEFAULTS | {
        "open-browser": False,
        "examples": False,
        "scene": {"cup": record["fixture_xy_m"]},
    }
    with task_sim.SimTasks(opts, tmp_path, Event(), lambda *a: None) as port:
        Machine(TASKS[:1]).run(port)
        assert port.measurements()["cup_mm"] == pytest.approx(82.69, abs=1)
        assert port.bench.fingers("right", "copo") == 3
        assert next(decisions, None) is None


def test_archived_wrist_transfer_uses_recorded_replies(tmp_path, monkeypatch):
    from archive.wrist_experiment import WRIST_GOAL, WristTrial
    from task_policy import run_goal

    record = json.loads(Path(__file__).with_name("demo").joinpath("primitives", "wrist.json").read_text())
    replies = iter(record["decisions"])
    monkeypatch.setattr(gpt_cli, "resolve_codex", lambda: "offline")
    monkeypatch.setattr(gpt_cli, "codex", lambda *a, **kw: next(replies))
    cancelled = Event()
    with task_sim.SimTasks(DEFAULTS, tmp_path, cancelled, lambda *a: None) as session:
        port = WristTrial(session, WRIST_GOAL)
        run_goal(WRIST_GOAL, port, tmp_path / "decisions", cancelled, policy="astra")
        assert port.verified() and next(replies, None) is None
        np.testing.assert_allclose(port.displacement(), record["displacement_mm"], atol=0.1)
