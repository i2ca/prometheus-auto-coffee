"""Offline boundaries between supervised pickup, observations and model approvals."""

import json
from contextlib import ExitStack, nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import gpt_cli
import launcher
import real
import robot_io
import task_policy
import workflow
from cli_config import DEFAULTS
from coffee_capabilities import COFFEE
from task_machine import TASKS, Blocked


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected external call or process dispatch")

    # Exercise the actual CLI parser without reading private station files.
    monkeypatch.setattr(real, "configure_robot", lambda args: None)
    monkeypatch.setattr(real, "open_robot", forbidden)
    monkeypatch.setattr(robot_io, "open_robot", forbidden)
    monkeypatch.setattr(launcher, "script", forbidden)
    monkeypatch.setattr(workflow, "Console", forbidden)
    monkeypatch.setattr(gpt_cli, "resolve_codex", forbidden)
    monkeypatch.setattr(gpt_cli, "codex", forbidden)


@pytest.fixture
def handoff(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    profile = tmp_path / "trial.yaml"
    profile.write_text("""execute: true
open-browser: false
robot-host: 192.0.2.1
video: true
scene: {cup: [0.31, -0.17]}
tasks:
  pick_up_mug: true
  place_mug_under_filter: true
  turn_on_kettle: true
""")
    reference = tmp_path / "pickup.json"
    reference.write_text('{"format":"prometheus-observation/1","task":"pick_up_mug"}')
    pickup = Mock(return_value=reference)
    observe = Mock(return_value=0)
    monkeypatch.setattr(real, "run_station", pickup)
    monkeypatch.setattr(workflow, "run", observe)
    return ["--config", str(profile), "--real_robot", "true"], pickup, observe


@pytest.mark.parametrize("skip_placement", [False, True])
def test_supervised_pickup_hands_off_to_observation_only(handoff, skip_placement):
    args, pickup, observe = handoff
    if skip_placement:
        args.append("--no-place-mug-under-filter")
    assert launcher.main(args) == 0
    pickup.assert_called_once()
    assert pickup.call_args.kwargs == {"handoff": True}
    station = pickup.call_args.args[0]
    assert station.pickup and station.real and station.execute and not station.sim
    assert station.cup is None and station.video and not station.open_browser

    observe.assert_called_once()
    opts = observe.call_args.args[0]
    assert opts["real_robot"] and not opts["execute"] and opts["video"]
    assert opts["robot-host"] == station.robot_host == "192.0.2.1"
    if skip_placement:
        # A grasp reference cannot describe the mug seated under the filter.
        assert opts["resume"] is None and opts["start-at"] == TASKS[2].id
        assert launcher.selection(opts) == TASKS[2:3]
    else:
        assert opts["resume"] == str(pickup.return_value)
        assert opts["start-at"] == TASKS[1].id
        assert launcher.selection(opts) == TASKS[1:3]


def test_missing_pickup_reference_stops_handoff(handoff, capsys):
    args, pickup, observe = handoff
    pickup.return_value = None
    with pytest.raises(SystemExit) as error:
        launcher.main(args)
    assert error.value.code == 2
    assert "No confirmed pickup reference" in capsys.readouterr().err
    pickup.assert_called_once()
    observe.assert_not_called()


def test_late_start_has_no_writable_bridge_or_motion_controls(handoff, monkeypatch, tmp_path):
    args, pickup, observe = handoff
    assert launcher.main([*args, "--start-at", "2"]) == 0
    pickup.assert_not_called()
    app = workflow.Workflow(observe.call_args.args[0], tmp_path)
    robot = SimpleNamespace(
        backend="real", camera=object(), body=SimpleNamespace(writable=False, armed=False)
    )
    adapter = Mock(return_value=nullcontext(robot))
    monkeypatch.setattr(robot_io, "open_robot", adapter)
    with ExitStack() as stack:
        app._setup(stack)
        adapter.assert_called_once()
        parsed = adapter.call_args.args[0]
        assert parsed.real and not parsed.execute and not parsed.enable_poses
        assert not app.state["execute"] and not app.state["can_start"]
        assert app.machine.current == TASKS[1]


def test_each_physical_attestation_needs_its_own_one_time_token(tmp_path, monkeypatch):
    app = workflow.Workflow(DEFAULTS | {"real_robot": True}, tmp_path)
    previous = None

    def confirm_once(timeout):
        nonlocal previous
        token = app.state["challenge"]
        assert token and token != previous
        assert app.state["attestation"] == message and not app.state["can_start"]
        for other in ("/api/start", "/api/stop", "/api/check-entry", "/api/confirm-external"):
            if other != path:
                with pytest.raises(RuntimeError):
                    app.command(other, token)
        with pytest.raises(RuntimeError):
            app.command(path, previous)
        assert not app.cancelled.is_set() and not app.confirmed.is_set()
        app.command(path, token)
        with pytest.raises(RuntimeError):
            app.command(path, token)
        previous = token
        return app.confirmed.is_set()

    # Run the operator interaction at the wait boundary without threads or a web server.
    monkeypatch.setattr(app.confirmed, "wait", confirm_once)
    for path, message in (
        ("/api/check-entry", TASKS[1].requirement),
        ("/api/confirm-external", TASKS[1].result),
    ):
        app.confirm(path, message)
        assert not app.state["challenge"] and not app.state["confirm_path"]


def test_simulation_stop_invalidates_pending_start(tmp_path):
    app = workflow.Workflow(DEFAULTS | {"execute": True}, tmp_path)
    app.update(confirm_path="/api/start", challenge="pending", can_start=True)
    app.command("/api/stop")
    with pytest.raises(RuntimeError):
        app.command("/api/start", "pending")
    assert app.cancelled.is_set() and not app.confirmed.is_set()


def test_thinking_timer_resets_between_localization_and_planning(tmp_path, monkeypatch):
    app = workflow.Workflow(DEFAULTS, tmp_path)
    app.update(phase="running")
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(workflow, "time", SimpleNamespace(monotonic=clock))
    locating = dict(task=TASKS[0].id, round=None, action="thinking")
    app.decision(locating)
    clock.return_value += 4.5
    assert app.snapshot()["thinking_s"] == 4.5
    assert app.snapshot()["decisions"] == [locating]

    planning = dict(locating, round=1)
    app.decision(planning)
    assert app.snapshot()["thinking_s"] == 0
    clock.return_value += 67.25
    assert app.snapshot()["thinking_s"] == 67.25
    assert app.snapshot()["decisions"] == [planning]

    command = dict(planning, action="act")
    app.decision(command)
    assert "thinking_s" not in app.snapshot()
    assert app.snapshot()["decisions"] == [command]
    app.decision(dict(planning, round=2))
    assert app.snapshot()["thinking_s"] == 0
    app.command("/api/stop")
    assert "thinking_s" not in app.snapshot()
    assert app.snapshot()["decisions"] == [command]


def test_failed_request_leaves_no_pending_round(tmp_path):
    app = workflow.Workflow(DEFAULTS, tmp_path)
    app.update(phase="running")
    app.decision(dict(task=TASKS[0].id, round=1, action="thinking"))
    app.update(phase="error")
    assert "thinking_s" not in app.snapshot()
    assert not app.snapshot().get("decisions")


@pytest.mark.parametrize(
    "reply",
    [
        {"action": "pour_water", "evidence": "Mug visible."},
        {"action": "stop", "evidence": "Occluded."},
        {"action": "pick_up_mug", "evidence": "   "},
        {"action": "pick_up_mug", "evidence": "Mug visible.", "joints": [1]},
    ],
)
def test_astra_cannot_jump_tasks_or_add_motor_commands(tmp_path, monkeypatch, reply):
    monkeypatch.setattr(gpt_cli, "resolve_codex", lambda: "offline")
    model = Mock(return_value=reply)
    monkeypatch.setattr(gpt_cli, "codex", model)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    port = SimpleNamespace(capabilities=COFFEE, observe=lambda: (frame, {}), verified=lambda: False)
    with pytest.raises(Blocked):
        task_policy.run_goal(TASKS[0], port, tmp_path, Event(), policy="astra")
    model.assert_called_once()
    schema = json.loads(model.call_args.args[3].read_text())
    assert schema["properties"]["action"]["enum"] == ["act", "observe", "finish", "stop"]
    assert not schema["additionalProperties"]


def test_new_simulator_is_registered_without_a_planner_fork(tmp_path, monkeypatch):
    import simulators

    port = SimpleNamespace(after=None)
    factory = Mock(return_value=nullcontext(port))
    spec = simulators.Simulator(
        "Synthetic fixture", "test/1", COFFEE.restrict(["shift", "hold"]), factory
    )
    monkeypatch.setitem(simulators.SIMULATORS, "fixture", spec)
    opts = DEFAULTS | {"simulator": "fixture"}
    app = workflow.Workflow(opts, tmp_path)
    with ExitStack() as stack:
        app._setup(stack)
        assert app.port is port and app.machine.selected == TASKS
        assert app.snapshot()["device"] == "Synthetic fixture"
        assert list(launcher.vocabulary(opts)["operations"]) == ["shift", "hold"]
    factory.assert_called_once()
    with pytest.raises(ValueError, match="physical"):
        simulators.simulator(opts | {"real_robot": True})
