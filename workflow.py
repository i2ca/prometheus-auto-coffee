"""Run the coffee state machine from a resolved profile and one selected I/O adapter."""

import json
import secrets
import threading
import time
import webbrowser
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import cv2

from simulators import simulator
from station import Console
from task_machine import Blocked, Machine, plan


class Workflow:
    files = {
        "/": "workflow.html",
        "/workflow.js": "workflow.js",
        "/workflow.css": "workflow.css",
        "/station.css": "station.css",
    }

    def __init__(self, options, directory):
        self.options = options
        self.directory = directory
        self.hardware = options["real_robot"]
        self.backend = "real" if self.hardware else "sim"
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.confirmed = threading.Event()
        self.camera = self
        self.frame = self.writer = None
        self.pending_decision = None
        self.state = dict(
            backend=self.backend,
            device="Prometheus" if self.hardware else simulator(options).label,
            phase="idle",
            action="",
            metrics={},
            message="",
            policy="External observation" if self.hardware else options["policy"],
            recording=False,
            execute=options["execute"] and not self.hardware,
            challenge=None,
            can_start=False,
            attestation=None,
            confirm_path=None,
        )

    def latest(self):
        if self.frame is None:
            raise RuntimeError("No camera frame")
        return self.frame

    def publish(self, action, metrics, rgb):
        self.frame = SimpleNamespace(rgb=rgb, timestamp=time.time())
        self.update(action=action, metrics=metrics)
        if self.options["video"]:
            if self.writer is None:
                h, w = rgb.shape[:2]
                self.writer = cv2.VideoWriter(
                    str(self.directory / "head.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h)
                )
                if not self.writer.isOpened():
                    raise RuntimeError("Unable to create head.mp4")
                self.update(recording=True)
            self.writer.write(rgb[:, :, ::-1])

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def snapshot(self):
        with self.lock:
            data = self.state.copy()
            if (
                self.pending_decision is not None
                and data["phase"] == "running"
                and not self.cancelled.is_set()
            ):
                event, started = self.pending_decision
                data["thinking_s"] = time.monotonic() - started
                data["decisions"] = [*data.get("decisions", []), event]
        if self.hardware:
            data["metrics"] = self.port.metrics()
        return data

    def decision(self, event):
        with self.lock:
            # A pending request is transient. Localization and failed requests
            # must never become extra rounds in the recorded decision history.
            if event["action"] == "thinking":
                self.pending_decision = (event, time.monotonic())
                return
            self.pending_decision = None
            decisions = self.state.get("decisions", [])
            if decisions and (decisions[-1]["task"], decisions[-1]["round"]) == (
                event["task"],
                event["round"],
            ):
                decisions = decisions[:-1]
            self.update(decisions=decisions + [event])

    def refresh(self):
        current = self.machine.current
        values = dict(tasks=self.machine.rows(), current=current.id if current else None)
        if current and self.machine.status[current.id] == "running":
            values["message"] = current.title
        self.update(**values)

    def command(self, path, challenge=None, *, measured_mm=None):
        with self.lock:
            if path == "/api/stop" and not self.hardware:
                self.cancelled.set()
                return
            if (
                not challenge
                or challenge != self.state["challenge"]
                or path != self.state["confirm_path"]
                or self.cancelled.is_set()
            ):
                raise RuntimeError("Invalid or expired task confirmation")
            self.update(challenge=None, confirm_path=None, attestation=None, can_start=False)
            self.confirmed.set()

    def confirm(self, path, text):
        with self.lock:
            self.confirmed.clear()
            self.update(
                confirm_path=path,
                challenge=secrets.token_urlsafe(24),
                attestation=text if self.hardware else None,
                can_start=not self.hardware,
            )
        while not self.confirmed.wait(0.1):
            if self.cancelled.is_set():
                raise InterruptedError("Stopped while awaiting confirmation.")

    def _setup(self, stack):
        if self.hardware:
            from real import parse, record_head
            from robot_io import open_robot
            from task_hardware import HardwareTasks

            # The observation station never opens a writable command socket.
            args = parse(
                ["--real"]
                + [
                    f"--{k}={self.options[k]}"
                    for k in ("robot-host", "calibration", "bench")
                    if self.options[k] is not None
                ]
            )
            robot = stack.enter_context(open_robot(args))
            self.camera = robot.camera
            self.port = HardwareTasks(robot, self.directory, self.options["resume"], self.confirm)
            if self.options["video"]:
                stop = threading.Event()
                recorder = threading.Thread(
                    target=record_head, args=(self.camera, self.directory, stop), daemon=True
                )
                recorder.start()
                stack.callback(recorder.join, 2)
                stack.callback(stop.set)
                self.update(recording=True)
        else:
            self.port = stack.enter_context(
                simulator(self.options).open_tasks(
                    self.options, self.directory, self.cancelled, self.publish, self.decision
                )
            )
        selected = plan(self.options["tasks"], self.options["start-at"], self.port.after)
        self.machine = Machine(selected, self.refresh)
        self.refresh()
        if not selected:
            raise Blocked("No enabled tasks remain after the checkpoint.")

    def _operate(self, interactive):
        if self.hardware:
            self.update(
                phase="running", message="External task observations only. Motors disabled."
            )
        else:
            if not self.options["execute"]:
                self.update(message="Preview only. Use --execute to enable the simulated run.")
                return
            if interactive:
                self.update(message="Check the scene and task list before starting.")
                self.confirm("/api/start", "")
            self.update(phase="running", message="Checking the starting condition.")
        self.machine.run(self.port, external=self.hardware)
        self.update(
            phase="finished",
            message="External observations recorded. No motor commands."
            if self.hardware
            else "All enabled tasks passed their measured checks.",
        )

    def run(self):
        interactive = self.hardware or self.options["open-browser"]
        with ExitStack() as stack:
            self._setup(stack)
            if interactive:
                console = stack.enter_context(Console(self, self.options["port"]))
                print(f"Operator console: {console.url}", flush=True)
                if self.options["open-browser"]:
                    webbrowser.open(console.url)
            try:
                self._operate(interactive)
            except (KeyboardInterrupt, InterruptedError):
                self.update(phase="stopped", message="Session stopped.")
                self.cancelled.set()
                interactive = False
            except Exception as exc:
                phase = "blocked" if isinstance(exc, Blocked) else "error"
                self.update(phase="stopped" if self.cancelled.is_set() else phase, message=str(exc))
            finally:
                if self.writer is not None:
                    self.writer.release()
                    self.update(recording=False)
                self.update(challenge=None, attestation=None, confirm_path=None, can_start=False)
                report = self.snapshot()
                report["assistance"] = getattr(self.port, "assistance", [])
                if not self.hardware:
                    from gpt_cli import MODEL
                    from primitives import VERSION

                    report["planner"] = dict(
                        protocol=VERSION,
                        model=MODEL if self.options["policy"] == "astra" else None,
                        examples=self.options["examples"]
                        if self.options["policy"] == "astra"
                        else True,
                        max_decisions=self.options["max-decisions"],
                        allowlist=self.options["primitives"],
                        simulator=self.options["simulator"],
                    )
                    report["measurements"] = self.port.measurements()
                (self.directory / "report.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
                print(report["message"], flush=True)
            if interactive:
                try:
                    while True:
                        time.sleep(0.5)
                except KeyboardInterrupt:
                    pass
            return 0 if report["phase"] in ("finished", "idle") else 1


def run(options):
    backend = "real" if options["real_robot"] else "sim"
    directory = Path("runs") / f"{backend}-coffee-{time.time_ns()}"
    directory.mkdir(parents=True, mode=0o700)
    print(f"Logs: {directory}", flush=True)
    return Workflow(options, directory).run()
