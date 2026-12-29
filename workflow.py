"""One state machine and one local console, independent of the selected robot."""

import json
import secrets
import signal
import threading
import time
import webbrowser
from contextlib import ExitStack
from pathlib import Path

import bench_vision
import robot_io
from initial_pose import preflight_pose
from real import Station, check_table_offset, record_head
from real_motion import check_pose, opposing_pads, right_pose
from robot_limits import limits
from simulators import execution_enabled
from station import Console
from task_hardware import check_reference, save_pickup_reference, save_task_reference
from task_machine import TASKS, Blocked, Machine


class Workflow(Station):
    """Own the I/O lease for the whole run. Only the owner thread advances tasks."""

    def __init__(self, robot, args, directory, selected, resume=None, *, allowed=None):
        super().__init__(robot, args, directory)
        self.machine = Machine(selected, self.refresh)
        self.started = threading.Event()
        self.planning_done = threading.Event()
        self.previewed = False
        self.supervised = self.execute
        self.allowed = allowed
        self.resume = resume
        self.init_until = 0.0
        self._pending_offset_mm = None
        self._height_issue = ""
        self.table = None
        self.origins = {}
        self.landmarks = {}
        if self.execute and resume:
            raise Blocked("A saved observation cannot authorize motion.")
        if self.execute and (robot.bench_port is None or robot.requires_lift_review):
            # Instrument integration never removes a required visual lift review.
            self.review_enabled = True
        self.info.update(
            task_controls=True,
            recording=False,
            running=False,
            init_token=None,
            review_enabled=self.review_enabled,
            sequence_notice=(
                f"Only the mug lift and hold are available. {robot.sequence_block}"
                if self.execute and robot.bench_port is None and any(t.number > 1 for t in selected)
                else ""
            ),
        )
        self.refresh()

    def refresh(self):
        current = self.machine.current
        with self.lock:
            self.info.update(tasks=self.machine.rows(), current=current.id if current else None)

    def _cancel_check(self):
        if self.cancelled.is_set():
            raise InterruptedError(self.servo_fault or "Session stopped.")

    def _refresh_height(self):
        """Fit once per challenge on the owner thread, outside the HTTP and servo locks."""
        with self.lock:
            if (not self.execute or self.started.is_set() or self.cancelled.is_set()
                    or self.info["phase"] not in ("idle", "reported", "preview")
                    or (self._pending_offset_mm is not None and time.monotonic() < self.init_until)):
                return
            self.info["init_token"] = None
            self._pending_offset_mm = None
        try:
            if right_pose(self.bridge.telemetry()) != "initial":
                return
            offset_mm = float(bench_vision.observe_table(self.robot).offset_m) * 1000
            check_table_offset(offset_mm)
        except (RuntimeError, ValueError, OSError) as exc:
            with self.lock:
                self._height_issue = f"Table measurement unavailable. {exc}"
            return
        with self.lock:
            if (not self.cancelled.is_set() and not self.started.is_set()
                    and self.info["phase"] in ("idle", "reported", "preview")):
                self._pending_offset_mm = offset_mm
                self._height_issue = ""
                self.init_until = time.monotonic() + limits.station.plan_ttl_s

    def snapshot(self):
        data = super().snapshot()
        with self.lock:
            block = ""
            if (
                self.started.is_set()
                or self.cancelled.is_set()
                or not self.info["task_controls"]
                or self.info["phase"] not in ("idle", "reported", "preview")
            ):
                block = "Finish the current operation first."
            elif not data["camera"]["ok"]:
                block = "Waiting for the head camera."
            elif self.execute and data["bridge"].get("right_pose") != "initial":
                block = "Move to the initial pose before starting the sequence."
            elif self.execute and data["pickup_blocks"]:
                block = data["pickup_blocks"][0]
            elif self.execute and (self._pending_offset_mm is None or time.monotonic() >= self.init_until):
                block = self._height_issue or "Measuring the tabletop with D435i and IMU…"
            elif not self.execute and self.machine.current != TASKS[0] and not self.resume:
                block = "Read-only session. Later tasks require an instrumented control session."
            if block:
                self.info["init_token"] = None
                self._pending_offset_mm = None
            elif not self.info["init_token"] or time.monotonic() >= self.init_until:
                self.info["init_token"] = secrets.token_urlsafe(32)
                if not self.execute:
                    self.init_until = time.monotonic() + limits.station.plan_ttl_s
            return dict(data, init_block=block, init_token=self.info["init_token"])

    def command(self, path, challenge=None):
        with self.lock:
            if path == "/api/stop":
                self.info.update(init_token=None, running=False)
                if self.execute or self.poses_enabled or self.info["stop_pending"]:
                    return super().command(path)
                self.cancelled.set()
                self.info.update(phase="stopped", message="Observation cancelled.")
                return
            if path in ("/api/heartbeat", "/api/pose-heartbeat"):
                return super().command(path, challenge)
            if self.started.is_set() or self.cancelled.is_set() or not self.info["task_controls"]:
                raise RuntimeError("Session already started or closed.")
            if path in self.pose_paths:
                self.info["init_token"] = None
                self._pending_offset_mm = None
                return super().command(path, challenge)
            if path != "/api/init-tasks":
                raise RuntimeError("Unknown task control.")
            if (
                not challenge
                or challenge != self.info["init_token"]
                or time.monotonic() >= self.init_until
            ):
                raise RuntimeError("Invalid or expired sequence request.")
            if self.info["phase"] not in ("idle", "reported", "preview"):
                raise RuntimeError("Another action is still running.")
            if self.execute:
                # Bind this single-use challenge to the initial live measurement.
                check_table_offset(self._pending_offset_mm)
                self.initial_table_offset_mm = self._pending_offset_mm
                self.info["initial_table_offset_mm"] = self.initial_table_offset_mm
                self.heartbeat_received.clear()
                self.lease_until = time.monotonic() + limits.station.heartbeat_lease_s
            self._pending_offset_mm = None
            self.pose_challenge = None
            self.info.update(
                task_controls=False,
                init_token=None,
                running=True,
                challenge=challenge if self.execute else None,
                phase="checking",
                step=None,
                progress=0,
                duration_s=None,
                message="Checking the selected tasks…",
            )
            self.started.set()

    def _watch_planning(self):
        """Enforce the initiating tab's heartbeat even during the first model call."""
        while not self.planning_done.wait(0.05):
            if self.cancelled.is_set() or self.hold_ready.is_set():
                return  # The servo now checks the same lease on every send.
            if time.monotonic() >= self.lease_until:
                with self.lock:
                    if not self.cancelled.is_set() and time.monotonic() >= self.lease_until:
                        self.servo_fault = "Dashboard heartbeat lost."
                        self.command("/api/stop")
                return

    def _prepare(self):
        if not self.execute:
            if self.resume:
                check_reference(self.robot, self.resume, self.machine.current)
                self.event("preview", "Live measurements match the saved observation. No motion.")
            else:
                self.plan_pickup()
            self.previewed = self.resume is not None or self.plan is not None
            return
        if not self.heartbeat_received.wait(limits.station.heartbeat_lease_s):
            raise Blocked("Dashboard heartbeat not confirmed.")
        self.guard()
        threading.Thread(target=self._watch_planning, daemon=True).start()
        check_pose(self.bridge.read(), initial_pose=True, check_support=True)
        if self.robot.bench_port is not None:
            self.robot.bench_port.connect_bench()
        self.table = bench_vision.observe_table(self.robot)
        self._verify_height({"table_offset_mm": 1000 * self.table.offset_m})
        self._check_offset(self.initial_table_offset_mm, 1000 * self.table.offset_m)
        if self.robot.bench_port is not None:
            from sequence_control import landmarks

            kinds = landmarks(self.machine.selected)
            if kinds:
                self.event("locating", "Astra is locating the fixed bench landmarks…")
                self.origins = bench_vision.locate(
                    self.robot,
                    self.table,
                    kinds,
                    self.directory / "bench",
                    self.cancelled,
                    report=self.landmarks.update,
                )
        self.guard()

    @staticmethod
    def _check_offset(reference, current):
        limit = limits.station.offset_drift_mm
        if abs(reference - current) > limit:
            raise Blocked(
                f"Table offset changed from {reference:.2f} to {current:.2f} mm "
                f"(limits.station.offset_drift_mm = {limit:g} mm)."
            )

    def _begin_stream(self):
        if self.plan is None and self.robot.bench_port is None:
            raise Blocked("Bilateral arm control and bench instruments unavailable.")
        target = self.info["target"] if self.plan is not None else {
            "table_offset_mm": 1000 * bench_vision.observe_table(self.robot).offset_m
        }
        self._verify_height(target)
        self._check_offset(1000 * self.table.offset_m, target["table_offset_mm"])
        if self.robot.bench_port is not None:
            from sequence_control import Sequence

            self.sequence = Sequence(self, self.origins, self.allowed)
        if self.plan is not None:
            self.guard()
            if self.info["phase"] != "ready" or time.monotonic() >= self.expires:
                raise Blocked("Pickup plan expired or was not approved.")
            self.move()
            return
        # A later start has no earlier finger targets to restore. Require
        # an empty initial posture and independently measured prerequisites.
        self.sequence.baseline = self.bridge.read().pressure.copy()
        self.sequence.begin(self.machine.current)
        self.servo = threading.Thread(target=self._start_empty, name="task-servo", daemon=True)
        self.servo.start()
        self.hold_ready.wait()
        self._cancel_check()
        self.update(holding=True, poses_enabled=False)

    def _start_empty(self):
        try:
            self.guard()
            check_pose(self.bridge.read(), initial_pose=True, check_support=True)
            if self.presets:
                self.presets.handoff(self)
            state = self.bridge.arm()
            self.baseline = state.pressure.copy()

            def report(**feedback):
                self.update(**feedback)
                self.hold_ready.set()

            self.sequence.serve(self.baseline, report)
        except BaseException as exc:
            with self.lock:
                if not self.cancelled.is_set():
                    self.servo_fault = str(exc)
                self.cancelled.set()
                self.hold_ready.set()
                if self.bridge.armed and not self.info["stop_pending"]:
                    self.request_latch()

    def check(self, task, *, before):
        self._cancel_check()
        self.guard()
        if task == TASKS[0]:
            if before:
                if self.finished or self.bridge.armed:
                    raise Blocked("A fresh start is required.")
            else:
                if not self.lift_completed:
                    raise Blocked("No completed lift.")
                self.verify_grip(self.bridge.telemetry())
                review = self.info.get("astra_review")
                if self.review_enabled and (not review or review.get("outcome") != "lift_observed"):
                    raise Blocked("Astra could not confirm the lift.")
            return
        if self.sequence is None:
            raise Blocked(f"Task {task.number} ({task.title}) blocked. {self.robot.sequence_block}")
        if before:
            self.sequence.begin(task)
        else:
            self.verify_result(self.bridge.read())

    def perform(self, task):
        if task == TASKS[0]:
            self.plan_pickup()
            if self.plan is None:
                raise Blocked(self.info["message"])
            self._begin_stream()
        else:
            self.sequence.run()
        self._cancel_check()

    def verify_result(self, state):
        self._cancel_check()
        self.guard()
        if (
            not self.info["holding"]
            or not self.bridge.armed
            or state.panic is not False
            or not state.ready
        ):
            raise Blocked("Active control was interrupted.")
        if self.sequence and not self.sequence.condition(self.machine.current.number, state):
            raise Blocked(f"Missing evidence. {self.machine.current.result}")

    def verify_grip(self, state):
        self.verify_result(state)
        if min(opposing_pads(self.baseline, state.pressure)) < self.bench.contact_kpa:
            raise Blocked("Opposing contact lost during the hold.")

    def commit(self, task):
        self.event("verifying", f"Checking fresh feedback · {task.title}")
        if task == TASKS[0]:
            save_pickup_reference(self.robot, self.directory, verify=self.verify_grip)
            self.update(retention_confirmed=True)
        else:
            save_task_reference(self.robot, self.directory, task, verify=self.verify_result)
        self._cancel_check()
        self.event("holding", f"Task {task.number} complete · {task.title}", progress=1)

    def _inspect_rest_path(self):
        """Report one geometry check in observation mode. Never retain a plan."""
        try:
            state = self.bridge.telemetry()
        except RuntimeError:
            return False
        if (
            right_pose(state) != "rest"
            or not self.camera.status().get("has_depth")
            or max(abs(state.dq[12:36])) > limits.posture.upper_body_speed_rad_s
        ):
            return False
        try:
            preflight_pose(self, state, "initial", self._cancel_check)
            result = "No modeled obstruction in this sample. This does not authorize motion."
        except InterruptedError:
            raise
        except (ValueError, RuntimeError, OSError) as exc:
            result = str(exc)
        with self.lock:
            if not self.started.is_set() and not self.cancelled.is_set():
                self.event("idle", f"Read-only arm path check. {result}")
        return True

    def _operate(self):
        inspect_path = (
            not self.execute
            and not self.poses_enabled
            and not self.resume
            and self.machine.current == TASKS[0]
            and self.bench is not None
        )
        while not self.started.is_set():
            self.process()
            self._cancel_check()
            if self.info["phase"] in ("stopped", "unconfirmed", "rejected", "error"):
                raise Blocked(self.info["message"])
            if self.execute:
                self._refresh_height()
            if inspect_path and not self.started.is_set():
                inspect_path = not self._inspect_rest_path()
        self._prepare()
        if not self.execute:
            return
        if self.machine.current != TASKS[0]:
            self._begin_stream()
        self.machine.run(self)
        self._cancel_check()
        self.event("finished", "All selected tasks completed. Holding the last targets until Stop.")

    def operate(self):
        try:
            try:
                self._operate()
            except (KeyboardInterrupt, InterruptedError):
                raise
            except Exception as exc:
                if self.cancelled.is_set():
                    self._cancel_check()
                suffix = (
                    " Holding position until Stop."
                    if self.info["holding"] or self.info["pose_holding"]
                    else ""
                )
                self.event("blocked" if isinstance(exc, Blocked) else "error", str(exc) + suffix)
            if self.info["holding"] or self.info["pose_holding"]:
                self.cancelled.wait()
                self._cancel_check()
        except (KeyboardInterrupt, InterruptedError):
            self.cancelled.set()
            self.event("stopped", self.servo_fault or "Session stopped.")
        finally:
            self.planning_done.set()
            self.close_motion()
            if self.presets:
                self.presets.close(self)
            with self.lock:
                self.info.update(
                    task_controls=False,
                    poses_enabled=False,
                    challenge=None,
                    running=False,
                    init_token=None,
                )
                self.pose_challenge = None
                self.poses_enabled = self.execute = False
                self.pose_paths = ()
            if self.info["stop_pending"]:
                if not self.confirm_latch():
                    self.event("stopped", "Stop not confirmed. Use the physical emergency stop.")
                elif self.info["phase"] == "stopped":
                    # Keep the cause in the report without printing the whole fault twice.
                    reason = self.info["message"]
                    self.event("stopped", "Stop confirmed.")
                    with self.lock:
                        self.info["message"] = f"{reason}\nStop confirmed."
            with self.lock:
                report = self.snapshot()
                report["supervised"] = self.supervised
                (self.directory / "report.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
        completed = (self.machine.current is None or self.previewed) and not self.servo_fault
        return 0 if completed and not report["stop_pending"] else 1


def run(options, selected):
    """Prepare a single adapter. No checkpoint, skipped task or UI can grant a motor lease."""
    execute = execution_enabled(options, selected)
    args = robot_io.settings(
        options, execute=bool(execute), needs_sequence=any(task.number > 1 for task in selected)
    )
    directory = Path("runs") / f"{args.backend}-coffee-{time.time_ns()}"
    directory.mkdir(parents=True, mode=0o700)
    print(f"Logs: {directory}", flush=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with ExitStack() as stack:
        robot = stack.enter_context(robot_io.open_robot(args, directory))
        app = Workflow(
            robot,
            robot_io.controller_settings(args),
            directory,
            selected,
            options["resume"],
            allowed=options["primitives"],
        )
        console = stack.enter_context(Console(app, args.port))
        print(f"Operator console: {console.url}", flush=True)
        if args.video:
            stop = threading.Event()
            video = threading.Thread(
                target=record_head, args=(app.camera, directory, stop), daemon=True
            )
            video.start()
            stack.callback(video.join, 2)
            stack.callback(stop.set)
            app.update(recording=True)
        if args.open_browser:
            webbrowser.open(console.url)
        result = app.operate()
        if args.video:
            stop.set()
            video.join(2)
            app.update(recording=False)
        # Keep the live view and results accessible after completion.
        try:
            # Do not tear down the independent stop monitor on cancellation
            # while it is still waiting for positive feedback.
            while app.info["stop_pending"]:
                if app.confirm_latch():
                    app.event("stopped", "Stop confirmed. Verify the robot locally.")
                    break
                time.sleep(0.5)
            while not app.cancelled.wait(0.5):
                pass
        except KeyboardInterrupt:
            pass
        return result
