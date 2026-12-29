"""Opt-in integration run. Real simulator I/O, deterministic model fixtures only.

PROMETHEUS_TEST_ISAACSIM=1 ./prometheus test -s test_isaac_live.py
No model, physical station, direct joint reset or manipulation of scene state.
"""

import json
import os
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

import cli_config
import gpt_cli
import head_vision
import robot_io
from real import record_head
from robot_signals import CameraError
from task_machine import TASKS
from workflow import Workflow

pytestmark = pytest.mark.skipif(
    os.getenv("PROMETHEUS_TEST_ISAACSIM") != "1", reason="Explicit Isaac Sim integration test only"
)


def _fixtures(monkeypatch, pickup_reply):
    """Fixed 640x480 pixel proposals. The actual image, depth and fit must pass."""

    def locate(cli, image, prompt, spec, **kwargs):
        answers = {
            "grounds": dict(u=311, v=141),
            "switch": dict(u=601, v=77, mount="handle_top", evidence="Button above the handle"),
            "mug": dict(u=399, v=314),
        }
        return {
            k: dict(answers[k], visible=True, confidence=95)
            for k in json.loads(spec.read_text())["required"]
        }

    def plan(cli, image, *args, **kwargs):
        assert image.name == "head.png"
        obs = json.loads((image.parent / "observation.json").read_text())
        if "example_batches" not in obs:
            return pickup_reply
        index = len(obs["prior_decisions"])
        if obs["task"] == TASKS[2].title and index == 1:
            measured = obs["measured"]
            assert measured["heating"] and measured["seated"] and measured["kettle_upright"]
            assert measured["switch_mm"] < 0.8 and measured["temperature_c"] > 25
        if obs["task"] == TASKS[4].title and index == 1:
            # The wrist has reached the high approach. No grasp yet.
            measured = obs["measured"]
            assert measured["seated"] and measured["kettle_upright"]
            assert measured["handle_force_n"] == 0
        if obs["verified"]:
            return dict(action="finish", commands=[], evidence="Verified test fixture.")
        if index >= len(obs["example_batches"]) or (
            index and "rejected_before_motion" in obs["prior_decisions"][-1]
        ):
            return dict(
                action="stop",
                commands=[],
                evidence="No more test batches. Check the sensor evidence.",
            )
        return dict(
            action="act", commands=obs["example_batches"][index], evidence="Offline test proposal."
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("Physical I/O is disabled in simulator tests")

    monkeypatch.setattr(robot_io, "Bridge", forbidden)
    monkeypatch.setattr(robot_io, "RealCamera", forbidden)
    for module, fn in ((head_vision, locate), (gpt_cli, plan)):
        monkeypatch.setattr(module, "codex", fn)
        monkeypatch.setattr(module, "resolve_codex", lambda: "offline")


def _trial(simulator, tasks, folder, *, preboiled=False):
    # Use built-in simulated defaults even if the operator has a private profile.
    opts = cli_config.DEFAULTS | dict(real_robot=False, simulator=simulator, execute=True)
    opts["scene"] = opts["scene"] | {"preboiled-kettle": preboiled}
    args = robot_io.settings(opts, execute=True)
    assert args.sim and not args.real
    with robot_io.open_robot(args, folder) as robot:
        app = Workflow(robot, robot_io.controller_settings(args), folder, tasks)
        runner = threading.Thread(target=app.operate, daemon=True)
        runner.start()
        stop_video = threading.Event()
        video = threading.Thread(
            target=record_head, args=(robot.camera, folder, stop_video), daemon=True
        )
        video.start()
        try:
            start = app.snapshot()
            assert start["bridge"]["right_pose"] == "rest", start["bridge"]
            assert start["pose_challenge"], start["pose_block"]
            Image.fromarray(robot.camera.latest().rgb).save(folder / "rest.png")
            if start["camera"]["has_front"]:
                for _ in range(40):
                    try:
                        front = robot.camera.front_rgb()
                        break
                    except CameraError:
                        time.sleep(0.05)
                else:
                    pytest.fail("No front camera exposure")
                assert front.shape == robot.camera.latest().rgb.shape == (480, 640, 3)
                Image.fromarray(front).save(folder / "front.png")
            app.command("/api/initial-pose", start["pose_challenge"])
            deadline = time.monotonic() + 1000
            last_message = None
            while time.monotonic() < deadline:
                with app.lock:
                    phase = app.info["phase"]
                    if phase == "waiting" and app.info["step"] != last_message:
                        last_message = app.info["step"]
                        if last_message and last_message.endswith("0.0 °C"):
                            print(last_message, flush=True)
                    if phase in ("blocked", "stopped", "error", "unconfirmed", "rejected"):
                        pytest.fail(app.servo_fault or app.info["message"])
                    if app.info["pose_lease"]:
                        app.command("/api/pose-heartbeat", app.info["pose_lease"])
                    if phase == "reported" and not app.started.is_set():
                        current = app.snapshot()
                        assert current["init_token"], current["init_block"]
                        app.command("/api/init-tasks", current["init_token"])
                    if app.started.is_set() and app.info["challenge"]:
                        app.command("/api/heartbeat", app.info["challenge"])
                    if phase == "finished":
                        assert app.machine.current is None and app.bridge.armed
                        assert not app.bridge.telemetry().panic
                        Image.fromarray(robot.camera.latest().rgb).save(folder / "finished.png")
                        break
                time.sleep(0.06)
            else:
                pytest.fail("Timed out waiting for verified completion")
        finally:
            stop_video.set()
            if runner.is_alive():
                app.command("/api/stop")
                runner.join(10)
            video.join(2)
            assert not runner.is_alive()
        report = json.loads((folder / "report.json").read_text())
        assert not report["stop_pending"] and report["bridge"]["panic"]


def test_isaac_nine_tasks(monkeypatch, pickup_reply):
    _fixtures(monkeypatch, pickup_reply)
    folder = Path("runs") / f"isaacsim-test-{time.time_ns()}"
    folder.mkdir(parents=True)
    print("Isaac Sim offline decision test", folder, flush=True)
    _trial("isaacsim", TASKS, folder)


def test_isaac_handle_switch(monkeypatch, pickup_reply):
    """Exercise camera localization, press and release without waiting for a boil."""
    _fixtures(monkeypatch, pickup_reply)
    folder = Path("runs") / f"isaacsim-handle-{time.time_ns()}"
    folder.mkdir(parents=True)
    _trial("isaacsim", TASKS[:3], folder)
    assert (folder / "checkpoints" / "03-turn_on_kettle.json").is_file()


def test_isaac_preboiled_kettle(monkeypatch, pickup_reply):
    """Go from placing the mug directly to the verified lift and pour."""
    _fixtures(monkeypatch, pickup_reply)
    folder = Path("runs") / f"isaacsim-preboiled-{time.time_ns()}"
    folder.mkdir(parents=True)
    _trial("isaacsim", (*TASKS[:2], *TASKS[4:]), folder, preboiled=True)
    ids = [int(p.name[:2]) for p in sorted((folder / "checkpoints").glob("*.json"))]
    assert ids == [1, 2, 5, 6, 7, 8, 9]


def test_isaac_poses_without_front_camera(monkeypatch, pickup_reply):
    """Exercise both console buttons without allowing task execution."""
    _fixtures(monkeypatch, pickup_reply)
    folder = Path("runs") / f"isaacsim-poses-{time.time_ns()}"
    folder.mkdir(parents=True)
    opts = cli_config.DEFAULTS | {
        "real_robot": False,
        "simulator": "isaacsim",
        "isaacsim": cli_config.DEFAULTS["isaacsim"] | {"front-camera": False},
        "enable-poses": True,
    }
    args = robot_io.settings(opts, execute=False)
    assert args.sim and not args.real
    with robot_io.open_robot(args, folder) as robot:
        app = Workflow(robot, robot_io.controller_settings(args), folder, TASKS[:1])
        runner = threading.Thread(target=app.operate, daemon=True)
        runner.start()
        try:
            status = app.snapshot()
            assert not status["camera"]["has_front"] and status["camera"]["has_depth"]
            assert status["bridge"]["right_pose"] == "rest"
            for target in ("initial", "rest"):
                app.command(f"/api/{target}-pose", status["pose_challenge"])
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    with app.lock:
                        if app.info["pose_lease"]:
                            app.command("/api/pose-heartbeat", app.info["pose_lease"])
                        if app.info["phase"] == "reported":
                            status = app.snapshot()
                            assert status["bridge"]["right_pose"] == target
                            assert not app.bridge.armed and not app.started.is_set()
                            break
                        if app.info["phase"] not in ("checking", "moving"):
                            pytest.fail(app.info["message"])
                    time.sleep(0.06)
                else:
                    pytest.fail(f"Timed out moving to {target}")
        finally:
            if runner.is_alive():
                app.command("/api/stop")
                runner.join(10)
            assert not runner.is_alive()
        assert robot.body.telemetry().panic
