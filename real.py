"""Supervised stage 1 using the WLA camera publisher and v3 G1 bridge."""

import argparse
import ipaddress
import json
import queue
import secrets
import signal
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import head_vision
from gpt_cli import dump
from real_bridge import Bridge, contact_kpa
from real_camera import Frame, RealCamera
from real_motion import BenchSetup, MugPlan, run_trial, unchanged
from real_projection import load_camera
from rim_fit import refine
from stages import STAGES
from station import Console

DEMO = Path(__file__).resolve().parent / "demo/head"
LEASE_S = 0.5
PLAN_TTL = 30.0


class RecordedHead:
    """Offline UI fixture with the archived model observation. No robot sockets."""

    def __init__(self):
        self.image = np.array(
            Image.open(DEMO / "nominal-input.png").convert("RGB").resize((640, 480))
        )
        self.reply = json.loads((DEMO / "nominal.json").read_text())["raw_reply"]
        for key in ("u", "v"):
            self.reply["mug"][key] = round(self.reply["mug"][key] * 640 / 960)

    def latest(self):
        return Frame(self.image, time.time(), time.monotonic())

    def status(self):
        return dict(ok=True, age_ms=0, error=None)


def project_mug(frame, uv, setup, camera):
    z = setup.table_z_m + setup.mug_height_m
    seed = camera.unproject(uv, z)
    xy, support = refine(
        frame.rgb, seed, setup.mug_diameter_m / 2, lambda points: camera.project(points, z)
    )
    return xy, camera.project(xy, z), support


class Station:
    """One owner thread controls the bridge. The web server can only enqueue intents."""

    def __init__(self, camera, bridge, args, directory):
        self.camera, self.bridge, self.args = camera, bridge, args
        self.directory = directory
        self.lock = threading.RLock()
        self.jobs = queue.SimpleQueue()
        self.cancelled = threading.Event()
        self.hold_received = threading.Event()
        self.execute = args.execute
        self.plan = None
        self.expires = self.held_until = 0.0
        self.attempt = 0
        self.finished = False
        self.info = dict(
            mode="demo" if args.dashboard_demo else "execute" if self.execute else "shadow",
            robot="Recorded head camera" if args.dashboard_demo else args.robot_host,
            events=[],
            challenge=None,
            progress=0,
        )
        self.event(
            "idle",
            "Inspect the saved mug pickup scene."
            if args.dashboard_demo
            else "Find the mug center before planning a pickup.",
        )

    def event(self, phase, message, **values):
        with self.lock:
            entry = dict(time=time.strftime("%H:%M:%S"), phase=phase, message=message)
            self.info.update(phase=phase, message=message, **values)
            self.info["events"] = [*self.info["events"][-19:], entry]
        print(entry["time"], message, flush=True)
        with (self.directory / "events.jsonl").open("a") as out:
            print(json.dumps(entry), file=out)

    def update(self, **values):
        with self.lock:
            self.info.update(values)

    def snapshot(self):
        camera = self.camera.status()
        try:
            if self.bridge is None:
                raise RuntimeError("Offline demo")
            s = self.bridge.telemetry()
            bridge = dict(
                ok=True,
                ready=s.ready,
                mode=s.mode,
                panic=s.panic,
                gpio_ok=s.gpio_ok,
                reason=s.reason,
                temperature=s.temperature,
            )
        except RuntimeError as exc:
            bridge = dict(
                ok=False, ready=False, mode=None, panic=None, reason=str(exc), temperature=None
            )
        with self.lock:
            return dict(self.info, camera=camera, bridge=bridge)

    def command(self, path, challenge=None):
        now = time.monotonic()
        with self.lock:
            phase = self.info["phase"]
            if path == "/api/stop":
                self.cancelled.set()
                self.held_until = 0
                self.info["challenge"] = None
                return
            if path == "/api/hold" and self.finished and self.info["challenge"] is None:
                # A last browser heartbeat may arrive while the bridge confirms
                # its stop. It must neither renew control nor obscure the result.
                return
            if path == "/api/locate":
                if self.finished or phase in ("locating", "planning", "moving"):
                    raise RuntimeError("Cannot localize during this trial")
                self.camera.latest()
                self.cancelled.clear()
                self.info.update(phase="locating", target=None, challenge=None, duration_s=None)
                self.jobs.put("locate")
                return
            if (
                not self.execute
                or not challenge
                or challenge != self.info.get("challenge")
                or self.cancelled.is_set()
            ):
                raise RuntimeError("Motion disabled or plan expired")
            if path == "/api/start" and phase == "ready" and now < self.expires:
                self.hold_received.clear()
                self.held_until = now + LEASE_S
                self.info["phase"] = "moving"
                self.jobs.put("move")
            elif path == "/api/hold" and phase == "moving" and now < self.held_until:
                self.held_until = now + LEASE_S
                self.hold_received.set()
            else:
                raise RuntimeError("Control lease expired or invalid action")

    def locate(self):
        self.plan = None
        self.attempt += 1
        folder = self.directory / f"capture-{self.attempt:02d}"
        folder.mkdir()
        frame = self.camera.latest()
        if self.bridge is None:
            uv, score = head_vision.pixel(frame.rgb, "mug", self.camera.reply)
            self.event(
                "preview",
                "The crosshair marks the recorded GPT-6.3 detection.",
                target=dict(uv=uv.tolist(), confidence=score),
            )
            return

        try:
            start = self.bridge.read()
        except RuntimeError:
            start = None
        self.event("locating", "Locating the mug rim with GPT-6.3…")
        uv, score = head_vision.locate_gpt(frame.rgb, "mug", out=folder)
        if self.cancelled.is_set():
            raise RuntimeError("Localization cancelled")
        target = dict(uv=uv.tolist(), confidence=score)
        self.update(target=target)
        if self.args.bench is None or start is None or not self.args.calibration.is_file():
            missing = []
            if self.args.bench is None:
                missing.append("--bench")
            if start is None:
                missing.append("fresh v3 state")
            if not self.args.calibration.is_file():
                missing.append("ZED calibration")
            self.event(
                "preview", "Image coordinates only. Missing " + ", ".join(missing) + ". No motion."
            )
            return
        self.event("planning", "Checking the current rim, measured pose and arm path…")
        setup = self.args.bench
        cam = load_camera(self.args.calibration, start.q, frame)
        xy, center, support = project_mug(frame, uv, setup, cam)
        target = dict(target, xy_m=xy.tolist(), uv=center.tolist(), support=support)
        self.update(target=target)
        dump(folder / "estimate.json", target)
        current = self.bridge.read()
        unchanged(start, current)
        self.plan = MugPlan(current, xy, setup)
        self.recheck()
        dump(
            folder / "plan.json",
            dict(
                start_q=current.q.tolist(),
                segments=[
                    dict(
                        label=s.label,
                        duration=s.duration,
                        times=s.times.tolist()
                        if s.times is not None
                        else np.linspace(0, s.duration, len(s.samples)).tolist(),
                        targets=s.samples.tolist(),
                    )
                    for s in self.plan.segments
                ],
            ),
        )
        self.update(duration_s=round(self.plan.duration, 1))
        if not self.execute:
            self.event("preview", "Path checked. Read-only mode sends no commands.")
            return
        if not self.bridge.read().ready:
            raise RuntimeError(
                "Bridge interlock active. Check the operator panel and locate again."
            )
        contact_kpa(current.pressure, current.pressure)
        if self.cancelled.is_set():
            raise RuntimeError("Planning cancelled")
        self.expires = time.monotonic() + PLAN_TTL
        self.event(
            "ready",
            "Verify the empty mug and clear workspace. Lift 55 mm, then lower in place.",
            challenge=secrets.token_urlsafe(24),
        )

    def recheck(self):
        current = self.bridge.read()
        unchanged(self.plan.start, current)
        frame = self.camera.latest()
        target = self.info["target"]
        camera = load_camera(self.args.calibration, current.q, frame)
        xy, _, _ = project_mug(frame, target["uv"], self.args.bench, camera)
        if np.linalg.norm(xy - target["xy_m"]) > 0.004:
            raise RuntimeError("Mug moved or rim estimate changed. Locate again.")

    def guard(self):
        if self.cancelled.is_set() or time.monotonic() >= self.held_until:
            raise RuntimeError("Operator hold released or connection lost")
        self.camera.latest()

    def move(self):
        self.finished = True
        try:
            self.guard()
            if not self.hold_received.wait(LEASE_S):
                raise RuntimeError("Operator hold not confirmed. No motion started.")
            self.guard()
            self.recheck()
            self.event("moving", "Keep holding to run. Release to request a stop.")
            self.guard()
            run_trial(self.plan, self.bridge, self.guard, self.update)
        finally:
            self.update(challenge=None)
            if self.bridge.armed and not self.bridge.stop():
                raise RuntimeError(
                    "Stop not confirmed. Check the robot and physical emergency stop."
                )
        self.event(
            "finished", "Trial ended. Bridge hold confirmed. Check the mug visually.", progress=1
        )

    def process(self):
        try:
            job = self.jobs.get(timeout=0.1)
        except queue.Empty:
            if self.info["phase"] == "ready" and (
                time.monotonic() >= self.expires or self.cancelled.is_set()
            ):
                self.event("idle", "Plan expired or cancelled. Locate again.", challenge=None)
            return
        try:
            if job == "locate":
                self.locate()
            else:
                self.move()
        except Exception as exc:
            self.event("stopped" if self.finished else "error", str(exc), challenge=None)


def parse(argv=None):
    parser = argparse.ArgumentParser(
        prog="./prometheus head", description=__doc__, allow_abbrev=False
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--real", action="store_true", help="Read the real ZED and bridge, stage 1 only"
    )
    mode.add_argument(
        "--dashboard-demo", action="store_true", help="Try the console with an offline recording"
    )
    parser.add_argument(
        "--robot-host",
        type=str,
        default="192.168.123.164",
        help="Jetson IPv4 address (default %(default)s)",
    )
    parser.add_argument(
        "--port", type=int, default=8091, help="Local dashboard port (default %(default)s)"
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path.home() / "servo_camera.json",
        help="ZED calibration (default ~/servo_camera.json)",
    )
    parser.add_argument(
        "--bench", type=Path, help="Measured mug and bench JSON, enables metric planning"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Enable one operator-held physical trial"
    )
    parser.add_argument(
        "--headless", action="store_true", help="No desktop window (default for the console)"
    )
    parser.add_argument(
        "--video", action="store_true", help="Record head frames in the run directory"
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--through", type=int, choices=(1,), help="Stop after the mug trial")
    stage.add_argument("--stages", type=int, choices=(1,), help="Only stage 1 is supported")
    parser.add_argument("--list-stages", action="store_true", help="Preview without connecting")
    args = parser.parse_args(argv)
    if not 0 <= args.port < 65536:
        parser.error("Invalid dashboard port")
    if args.execute and (
        not args.real or not args.bench or not args.calibration.expanduser().is_file()
    ):
        parser.error("--execute requires --real, --bench FILE and a ZED calibration file")
    try:
        host = ipaddress.IPv4Address(args.robot_host)
        if host.is_unspecified or host.is_multicast or host.is_reserved:
            raise ValueError("Use the unicast IPv4 address of the Jetson")
        args.robot_host = str(host)
        args.calibration = args.calibration.expanduser()
        if args.bench:
            args.bench = BenchSetup.load(args.bench)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return args


def record_head(camera, directory, stop):
    writer = None
    last = None
    try:
        while not stop.wait(0.1):
            try:
                frame = camera.latest()
            except RuntimeError:
                continue
            if frame.timestamp == last:
                continue
            last = frame.timestamp
            if writer is None:
                h, w = frame.rgb.shape[:2]
                writer = cv2.VideoWriter(
                    str(directory / "head.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h)
                )
                if not writer.isOpened():
                    raise RuntimeError("Could not open the head recording")
            writer.write(frame.rgb[:, :, ::-1])
    finally:
        if writer is not None:
            writer.release()


def main():
    args = parse()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    print(
        f"Stage 1 · {STAGES[0][1]} · "
        + (
            "Offline replay"
            if args.dashboard_demo
            else "Supervised physical trial"
            if args.execute
            else "Real camera / motion disabled"
        ),
        flush=True,
    )
    if args.list_stages:
        return
    directory = Path("runs") / f"{'real' if args.real else 'dashboard'}-{time.time_ns()}"
    directory.mkdir(parents=True, mode=0o700)
    print(f"Logs: {directory}", flush=True)
    with ExitStack() as stack:
        camera = stack.enter_context(RealCamera(args.robot_host)) if args.real else RecordedHead()
        bridge = (
            stack.enter_context(Bridge(args.robot_host, writable=args.execute))
            if args.real
            else None
        )
        station = Station(camera, bridge, args, directory)
        console = stack.enter_context(Console(station, args.port))
        print(f"Operator console: {console.url}", flush=True)
        if args.video:
            stop = threading.Event()
            video = threading.Thread(
                target=record_head, args=(camera, directory, stop), daemon=True
            )
            video.start()
            stack.callback(video.join, 2)
            stack.callback(stop.set)
        try:
            while True:
                station.process()
        except KeyboardInterrupt:
            station.cancelled.set()


if __name__ == "__main__":
    main()
