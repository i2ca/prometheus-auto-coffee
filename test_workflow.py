"""Offline tests of the dashboard lease and the ordered, instrumented task loop."""

import json
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import bench_vision
import gpt_cli
import launcher
import real
import robot_io
import task_policy
import workflow
from cli_config import DEFAULTS
from coffee_capabilities import COFFEE
from real_motion import INITIAL_LEFT, INITIAL_RIGHT, REST_RIGHT
from task_machine import TASKS, Blocked


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected external call or process dispatch")

    monkeypatch.setattr(robot_io, "Bridge", forbidden)
    monkeypatch.setattr(robot_io, "RealCamera", forbidden)
    monkeypatch.setattr(launcher, "script", forbidden)
    monkeypatch.setattr(workflow, "Console", forbidden)
    monkeypatch.setattr(gpt_cli, "resolve_codex", forbidden)
    monkeypatch.setattr(gpt_cli, "codex", forbidden)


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


def make_app(observation_robot, tmp_path, *, execute, tasks=TASKS[:2], instrumented=False):
    fixture = observation_robot
    fixture.camera.status = lambda: dict(ok=True, sensor="D435i")
    state = fixture.state
    state.q[15:22] = INITIAL_LEFT
    state.q[29:36] = INITIAL_RIGHT
    state.panic = False
    state.gpio_ok = state.ready = True
    state.reason = ""
    state.thermal = None
    state.temperature = 31.0
    state.pressure = np.full((9, 12), 101000.0)
    fixture.body.writable = execute
    fixture.body.stop_connected = True
    fixture.body.read = fixture.body.telemetry
    fixture.body.request_stop = Mock()
    fixture.body.stop = Mock(return_value=True)
    robot = robot_io.RobotIO(fixture.camera, fixture.body)
    robot.backend, robot.label = fixture.backend, fixture.label
    robot.planning_issues = lambda *a, **k: []
    robot.projector = lambda *a: SimpleNamespace(nominal_mount=True)
    if instrumented:
        robot.bench_port = SimpleNamespace(connect_bench=Mock(), instruments=Mock())
        measure(fixture, robot.bench_port, 0)
    args = robot_io.ControllerSettings(
        backend=fixture.backend,
        bench=SimpleNamespace(contact_kpa=1.922, table_z_m=0.058),
        execute=execute,
        guide=False,
        review=False,
        level_table=False,
        enable_poses=False,
    )
    return workflow.Workflow(robot, args, tmp_path, tasks)


def measure(fixture, port, stage):
    """Supply sensor readings only. Sequence.condition evaluates their meaning."""
    fixture.state.pressure.fill(101000)
    if stage in (1, 8):
        fixture.state.pressure[[0, 3], 0] += 2200
    if port is not None:
        port.instruments.return_value = dict(
            left_rad=np.zeros(7),
            mug_supported=stage not in (1, 8),
            mug_upright=True,
            service_supported=stage == 9,
            filter_supported=2 <= stage <= 7,
            scale_g=220 if 2 <= stage <= 7 else 0,
            seated=stage not in (5, 6),
            kettle_upright=True,
            handle_load=stage in (5, 6),
            handle_force_n=int(stage in (5, 6)),
            received_ml=100 if stage >= 6 else 0,
            flow_ml_s=0,
            spilled_ml=0,
            heating=stage == 3,
            switch_mm=0,
            boiled=stage >= 4,
            temperature_c=99 if stage >= 4 else 25,
            drained=stage >= 7,
        )


def init_tasks(app):
    state = app.snapshot()
    assert not state["init_block"] and state["init_token"]
    token = state["init_token"]
    app.command("/api/init-tasks", token)
    assert app.started.is_set() and app.info["running"]
    assert not app.info["task_controls"] and not app.info["init_token"]
    if app.execute:
        assert app.info["challenge"] == token
        app.command("/api/heartbeat", token)
    return token


def use_sensor_clock(fixture, monkeypatch):
    """Let the synthetic RGB-D and telemetry stream advance the dashboard lease."""
    clock = SimpleNamespace(monotonic=fixture.clock.monotonic, strftime=real.time.strftime)
    monkeypatch.setattr(workflow, "time", clock)
    monkeypatch.setattr(real, "time", clock)


def scripted_run(app, fixture, monkeypatch, *, failure=None, helper=False):
    """One click, a synthetic pickup and later model responses with live checkpoints."""
    use_sensor_clock(fixture, monkeypatch)
    steps = []
    port = app.robot.bench_port
    token = init_tasks(app)

    def plan():
        app.command("/api/heartbeat", token)
        app.plan = SimpleNamespace(
            start=fixture.state,
            bench=app.bench,
            segments=[SimpleNamespace(at=lambda _: fixture.state.q[29:43])],
        )
        app.expires = app.lease_until
        app.event("ready", "Test pickup approved.")

    def move():
        steps.append(1)
        fixture.body.armed = True
        app.finished = True
        app.lift_completed = failure != "no_motion"
        app.baseline = fixture.state.pressure.copy()
        app.servo = Mock()
        app.hold_ready.set()
        if app.sequence:
            app.sequence.baseline = app.baseline
        measure(fixture, port, 1)
        review = {"outcome": "uncertain" if failure == "no_review" else "lift_observed"}
        app.event(
            "holding",
            "Completed the test lift.",
            holding=True,
            lift_completed=app.lift_completed,
            astra_review=review,
        )
        if failure == "lost_contact":
            fixture.state.pressure.fill(101000)
        elif failure == "unexpected_latch":
            fixture.state.panic = True
        elif failure == "cancelled":
            app.command("/api/stop")
        elif failure == "stale_frame":
            fixture.camera.stale = True

    def perform(task, sequence, directory, cancelled, *, policy, demonstrations, notify):
        assert policy == "astra" and demonstrations
        assert sequence is app.sequence and task == app.machine.current
        assert app.machine.status[task.id] == "running"
        assert app.info["holding"] and app.bridge.armed
        app.bridge.request_stop.assert_not_called()
        app.command("/api/heartbeat", token)
        steps.append(task.number)
        if failure != "no_evidence":
            measure(fixture, port, task.number)
        if failure == "mid_sequence":
            app.command("/api/stop")

    def observe_landmarks(robot, bench, kinds, directory, cancelled, *, report):
        report({k: {} for k in kinds})
        return {k: np.zeros(3) for k in kinds}

    def stop_after_hold():
        state = app.snapshot()
        assert state["phase"] in ("finished", "blocked")
        assert state["holding"] and state["challenge"] == token and app.bridge.armed
        assert not state["task_controls"] and not state["init_token"]
        app.command("/api/heartbeat", token)
        app.bridge.request_stop.assert_not_called()
        app.bridge.stop.assert_not_called()
        app.command("/api/stop")

    # Simulate a human turning on the kettle between two enabled tasks.
    if helper:
        commit = app.commit

        def assist(task):
            commit(task)
            if task.number == 2:
                measure(fixture, port, 3)

        monkeypatch.setattr(app, "commit", assist)

    monkeypatch.setattr(bench_vision, "locate", observe_landmarks)
    monkeypatch.setattr(
        bench_vision, "placement", lambda *a, **kw: {"centered": failure != "off_center"}
    )
    monkeypatch.setattr(task_policy, "run_goal", perform)
    monkeypatch.setattr(app, "plan_pickup", plan)
    monkeypatch.setattr(app, "move", move)
    # The heartbeat watchdog is exercised separately with a controlled expiry.
    monkeypatch.setattr(app, "_watch_planning", lambda: None)
    monkeypatch.setattr(app.cancelled, "wait", stop_after_hold)
    result = app.operate()
    app.bridge.request_stop.assert_called_once()
    app.bridge.stop.assert_called_once()
    assert not app.execute and not app.poses_enabled
    return result, steps


@pytest.mark.parametrize("omit_switch", [False, True])
def test_one_init_executes_enabled_tasks_and_holds_across_checkpoints(
    observation_robot, tmp_path, monkeypatch, omit_switch
):
    tasks = tuple(t for t in TASKS if not omit_switch or t.number != 3)
    app = make_app(observation_robot, tmp_path, execute=True, tasks=tasks, instrumented=True)
    assert not app.review_enabled
    result, steps = scripted_run(app, observation_robot, monkeypatch, helper=omit_switch)
    assert result == 0
    assert steps == [t.number for t in tasks]
    assert app.machine.current is None
    app.robot.bench_port.connect_bench.assert_called_once()
    files = sorted((tmp_path / "checkpoints").glob("*.json"))
    assert [json.loads(path.read_text())["task"] for path in files] == [t.id for t in tasks]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["lift_completed"] and report["retention_confirmed"]
    assert not report["holding"] and not report["challenge"] and not report["running"]
    assert [row["status"] for row in report["tasks"]] == [
        "passed" if t in tasks else "skipped" for t in TASKS
    ]


@pytest.mark.parametrize("failure", ["missing_switch", "no_evidence", "mid_sequence", "off_center"])
def test_cannot_skip_prerequisites_or_advance_after_failure(
    observation_robot, tmp_path, monkeypatch, failure
):
    tasks = (*TASKS[:2], *TASKS[3:])
    app = make_app(observation_robot, tmp_path, execute=True, tasks=tasks, instrumented=True)
    result, steps = scripted_run(app, observation_robot, monkeypatch, failure=failure)
    assert result == 1 and steps == [1, 2]
    task = TASKS[3] if failure == "missing_switch" else TASKS[1]
    assert app.machine.current == task
    assert app.machine.status[task.id] == ("stopped" if failure == "mid_sequence" else "blocked")
    assert app.machine.status[TASKS[2].id] == "skipped"
    assert app.machine.status[TASKS[4].id] == "pending"
    assert not (tmp_path / "checkpoints" / f"{task.number:02d}-{task.id}.json").exists()


@pytest.mark.parametrize("only_lift", [True, False])
def test_adapter_without_bench_requires_review_and_holds_after_lift(
    observation_robot, tmp_path, monkeypatch, only_lift
):
    app = make_app(
        observation_robot, tmp_path, execute=True, tasks=TASKS[:1] if only_lift else TASKS
    )
    assert app.review_enabled and app.robot.bench_port is None
    result, steps = scripted_run(app, observation_robot, monkeypatch)
    assert steps == [1] and result == (0 if only_lift else 1)
    assert app.machine.status[TASKS[0].id] == "passed"
    assert app.machine.status[TASKS[1].id] == ("skipped" if only_lift else "blocked")


@pytest.mark.parametrize(
    "failure",
    ["lost_contact", "unexpected_latch", "cancelled", "no_motion", "stale_frame", "no_review"],
)
def test_unverified_lift_never_advances_or_rearms(
    observation_robot, tmp_path, monkeypatch, failure
):
    app = make_app(observation_robot, tmp_path, execute=True)
    result, steps = scripted_run(app, observation_robot, monkeypatch, failure=failure)
    assert result == 1 and steps == [1]
    assert app.machine.status[TASKS[0].id] == ("stopped" if failure == "cancelled" else "blocked")
    assert app.machine.status[TASKS[1].id] == "pending"
    assert not (tmp_path / "checkpoints").exists()
    with pytest.raises(RuntimeError):
        app.command("/api/init-tasks", "expired")


def test_init_requires_fresh_lease_and_initial_pose(observation_robot, tmp_path):
    app = make_app(observation_robot, tmp_path, execute=True)
    observation_robot.state.q[29:36] = REST_RIGHT
    assert app.snapshot()["init_token"] is None
    observation_robot.state.q[29:36] = INITIAL_RIGHT
    stale = app.snapshot()["init_token"]
    assert stale
    app.init_until = 0
    with pytest.raises(RuntimeError, match="expired"):
        app.command("/api/init-tasks", stale)
    token = init_tasks(app)
    assert token != stale
    for path in ("start", "plan-pickup", "check-entry", "verify-lift", "init-tasks", "rest-pose"):
        with pytest.raises(RuntimeError):
            app.command("/api/" + path, token)
    with pytest.raises(RuntimeError):
        app.command("/api/heartbeat", stale)
    app.command("/api/stop")


def test_no_initial_heartbeat_no_planning(observation_robot, tmp_path, monkeypatch):
    app = make_app(observation_robot, tmp_path, execute=True)
    app.command("/api/init-tasks", app.snapshot()["init_token"])
    monkeypatch.setattr(app.heartbeat_received, "wait", lambda timeout: False)
    monkeypatch.setattr(app, "plan_pickup", Mock())
    assert app.operate() == 1
    app.plan_pickup.assert_not_called()
    assert "heartbeat" in app.info["message"]
    app.bridge.request_stop.assert_not_called()


def test_disconnected_dashboard_latches_during_planning(observation_robot, tmp_path):
    app = make_app(observation_robot, tmp_path, execute=True)
    token = init_tasks(app)
    app.lease_until = 0
    with pytest.raises(RuntimeError, match="lease"):
        app.command("/api/heartbeat", token)
    app._watch_planning()
    assert "heartbeat" in app.servo_fault
    assert app.cancelled.is_set() and app.info["stop_pending"]
    app.bridge.request_stop.assert_called_once()


def test_missing_entry_evidence_prevents_late_start_before_arming(
    observation_robot, tmp_path, monkeypatch
):
    app = make_app(observation_robot, tmp_path, execute=True, tasks=TASKS[3:4], instrumented=True)
    # Waiting for a boil requires a heating kettle. This bench is cold.
    app.bridge.arm = Mock()
    monkeypatch.setattr(app, "_watch_planning", lambda: None)
    use_sensor_clock(observation_robot, monkeypatch)
    init_tasks(app)
    assert app.operate() == 1
    assert app.info["phase"] == "blocked" and "Task 4" in app.info["message"]
    assert app.machine.current == TASKS[3]
    app.bridge.arm.assert_not_called()
    app.bridge.request_stop.assert_not_called()
    assert not (tmp_path / "checkpoints").exists()


def test_late_entry_is_read_only_without_instruments(observation_robot, tmp_path):
    app = make_app(observation_robot, tmp_path, execute=False, tasks=TASKS[1:3])
    state = app.snapshot()
    assert not state["init_token"] and "Read-only" in state["init_block"]
    for path in ("locate", "plan-pickup", "start", "initial-pose", "init-tasks"):
        with pytest.raises(RuntimeError):
            app.command("/api/" + path, "wrong")


def test_shadow_stop_invalidates_pending_init_without_actuating(
    observation_robot, tmp_path, monkeypatch
):
    app = make_app(observation_robot, tmp_path, execute=False)
    token = app.snapshot()["init_token"]
    monkeypatch.setattr(app, "process", lambda: app.command("/api/stop"))
    assert app.operate() == 1
    with pytest.raises(RuntimeError):
        app.command("/api/init-tasks", token)
    observation_robot.body.request_stop.assert_not_called()
    assert app.machine.status[TASKS[0].id] == "pending"


def test_thinking_timer_resets_between_localization_and_planning(
    observation_robot, tmp_path, monkeypatch
):
    app = make_app(observation_robot, tmp_path, execute=False)
    clock = observation_robot.clock
    monkeypatch.setattr(real.time, "monotonic", clock.monotonic)
    for phase in ("locating", "deciding", "reviewing"):
        app.event(phase, "Waiting for evidence")
        assert app.snapshot()["decision_s"] == 0
        clock.sleep(1.5)
        assert app.snapshot()["decision_s"] == 1.5
    app.event("preview", "Failed")
    assert "decision_s" not in app.snapshot()


def test_new_simulator_supplies_io_only(monkeypatch):
    import simulators

    port = SimpleNamespace(backend="sim", label="Synthetic fixture")
    factory = Mock(return_value=nullcontext(port))
    configure = Mock()
    spec = simulators.Simulator("Synthetic fixture", configure, factory, instrumented=True)
    monkeypatch.setitem(simulators.SIMULATORS, "fixture", spec)
    opts = DEFAULTS | {"simulator": "fixture"}
    args = robot_io.settings(opts, execute=False)
    configure.assert_called_once_with(args)
    with robot_io.open_robot(args) as robot:
        assert robot is port
    factory.assert_called_once_with(args, None)
    assert launcher.vocabulary(opts) == launcher.vocabulary(DEFAULTS) | {
        "device": "Synthetic fixture"
    }
    with pytest.raises(ValueError, match="physical"):
        simulators.simulator(opts | {"real_robot": True})


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("start", [1, 2])
def test_later_task_entry_requires_instrumented_adapter(tmp_path, monkeypatch, physical, start):
    options = DEFAULTS | {"execute": True, "real_robot": physical}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(robot_io, "configure_robot", lambda _: None)

    def intercept(args, folder):
        assert args.execute is (start == 1 or not physical) and args.real is physical
        raise Blocked("Offline open intercepted")

    monkeypatch.setattr(robot_io, "open_robot", intercept)
    with pytest.raises(Blocked, match="intercepted"):
        workflow.run(options, TASKS[start - 1 :])


@pytest.mark.parametrize("execute", [False, True])
@pytest.mark.parametrize("outcome", ["timeout", "interrupted", "unconfirmed", "rejected", "busy"])
def test_posture_shutdown_only_requests_stop_for_possible_motion(
    observation_robot, tmp_path, monkeypatch, execute, outcome
):
    import initial_pose

    app = make_app(observation_robot, tmp_path, execute=execute)
    app.presets = initial_pose.Presets()
    app.pose_paths = app.presets.POSES
    app.poses_enabled = True
    app.presets.thread = Mock()
    app.bridge.pose_active = outcome not in ("busy", "rejected")
    app.bridge.stop.return_value = outcome != "unconfirmed"

    def abort():
        if outcome == "interrupted":
            raise KeyboardInterrupt()
        raise Blocked(outcome)

    monkeypatch.setattr(app, "process", abort)
    assert app.operate() == 1
    if not app.bridge.pose_active:
        app.bridge.request_stop.assert_not_called()
        app.bridge.stop.assert_not_called()
    else:
        app.bridge.request_stop.assert_called_once()
        app.bridge.stop.assert_called_once()
    assert app.info["stop_pending"] == (outcome == "unconfirmed")
    assert not app.info["task_controls"]
    assert app.machine.status[TASKS[1].id] == "pending"


def test_stop_survives_unconfirmed_shutdown(observation_robot, tmp_path, monkeypatch):
    app = make_app(observation_robot, tmp_path, execute=True)
    app.bridge.stop.return_value = False
    monkeypatch.setattr(app, "process", lambda: app.command("/api/stop"))
    assert app.operate() == 1
    assert app.info["stop_pending"] and "emergency stop" in app.info["message"]
    assert not app.info["task_controls"] and not app.poses_enabled and not app.execute
    app.command("/api/stop")
    assert app.bridge.request_stop.call_count == 2
    app.bridge.stop.return_value = True
    assert app.confirm_latch() and not app.info["stop_pending"]
    with pytest.raises(RuntimeError):
        app.command("/api/start", "expired")
