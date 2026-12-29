"""Host side of the Isaac Sim port. The controller never imports Kit or receives its stage."""

import os
import socket
import subprocess
import threading
import time
from contextlib import ExitStack, contextmanager, suppress
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

import isaac_transport as wire
import sim_camera
from engine import OPEN, SCENE
from isaac_arm import JOINTS
from real_motion import REST_LEFT, REST_RIGHT
from real_projection import D435I_PADDING
from robot_io import IsaacSimIO
from robot_limits import limits
from robot_signals import (
    CameraError,
    Frame,
    bounded_gravity,
    bounded_pose,
    bounded_targets,
    check_armable,
    check_control,
    check_pose_control,
    finite_array,
)
from sim_dex3 import Dex3Drive
from sim_fixture import FILTER_XY, KETTLE_XY, MUG_XY
from sim_telemetry import MOTORS, SimTelemetry

ROOT = Path(__file__).resolve().parent
ARMS = np.r_[15:22, 29:36]
REST = np.r_[np.zeros(15), REST_LEFT, -OPEN, REST_RIGHT, OPEN]


def _support_limits():
    # Mechanical stops in the controller's detached G1 model, in radians.
    model = ElementTree.parse(SCENE)
    return np.array(
        [
            np.fromstring(model.find(f".//joint[@name='{name}']").attrib["range"], sep=" ")
            for name in JOINTS[22:29]
        ]
    ).T


_LEFT_MIN, _LEFT_MAX = _support_limits()


def _path(value):
    return ROOT / Path(value).expanduser()


def _settings(args):
    s = args.isaacsim
    robot = _path(s["robot-usd"])
    objects = _path(s["objects-dir"])
    for path in (
        robot,
        *(
            objects / (name + ".usda")
            for name in ("copo", "chaleira", "base_eletrica", "coador", "pote", "tampa")
        ),
    ):
        if not path.is_file():
            raise RuntimeError(f"Missing Isaac Sim asset {path}. See docs/isaacsim.md")
    return dict(
        robot=str(robot),
        objects=str(objects),
        rest=REST.tolist(),
        cup=args.cup or MUG_XY,
        filter_xy=args.filter_xy or FILTER_XY,
        kettle=args.kettle or KETTLE_XY,
        table_z=args.bench.table_z_m,
        mount=sim_camera.CALIBRATION,
        physics_hz=s["physics-hz"],
        camera_fps=s["camera-fps"],
        front=s["front-camera"],
        watchdog=limits.bridge.command_silence_s,
        gravity_nm=list(limits.motor.gravity_nm),
        preboiled=args.preboiled_kettle,
        writable=args.enable_poses or args.execute,
    )


def _padded_rgb(image):
    """Keep both RTX views on the same 640 × 480 canvas without rescaling."""
    padded = np.pad(image, ((D435I_PADDING, D435I_PADDING), (0, 0), (0, 0)))
    padded.flags.writeable = False
    return padded


class IsaacCamera:
    """A separate receiver keeps the RTX frame stream out of the servo path."""

    def __init__(self, stream):
        self._stream = stream
        self._frame = self._front = self._error = None
        self._rng = np.random.default_rng(1)
        self._thread = threading.Thread(target=self._receive, name="isaac-camera", daemon=True)
        self._thread.start()

    def _receive(self):
        try:
            while True:
                exposure, stamp, rgb, depth, front = wire.read_frame(self._stream)
                if not np.isfinite([exposure, stamp]).all() or exposure > time.monotonic():
                    raise CameraError("Invalid RTX exposure time")
                # RTX uses infinity for rays that miss the scene.
                depth[~np.isfinite(depth)] = 0
                frame = Frame(
                    _padded_rgb(rgb),
                    stamp,
                    exposure,
                    config=sim_camera._CONFIG.copy(),
                    intrinsics=deepcopy(sim_camera._INTRINSICS),
                    depth_png=sim_camera._depth_png(depth, self._rng),
                )
                if front is not None:
                    self._front = exposure, _padded_rgb(front)
                self._frame = frame
        except Exception as exc:
            self._error = f"Isaac Sim camera disconnected. {exc}"
        finally:
            # Never leave the worker blocked writing a partially consumed frame.
            with suppress(OSError):
                self._stream.shutdown(socket.SHUT_RD)

    def latest(self):
        frame = self._frame
        if self._error:
            raise CameraError(self._error)
        if frame is None or frame.age() > limits.telemetry.camera_age_s:
            raise CameraError("Waiting for a fresh Isaac Sim RGB-D image")
        return frame

    def front_rgb(self):
        front = self._front
        if (
            not front
            or self._error
            or 1000 * (time.monotonic() - front[0]) > limits.console.frame_age_ms
        ):
            raise CameraError("No fresh Isaac Sim front image")
        return front[1]

    def status(self):
        try:
            f = self.latest()
            return dict(
                ok=True,
                key=f.key,
                sensor=f.sensor,
                has_depth=True,
                has_front=self._front is not None,
                timestamp=f.timestamp,
                age_ms=round(1000 * f.age()),
                error=None,
            )
        except CameraError as exc:
            return dict(
                ok=False,
                key="head_stereo_left",
                sensor=None,
                timestamp=None,
                age_ms=None,
                error=str(exc),
            )


class IsaacBody:
    """One command lease with an independent, latched stop at both ends."""

    def __init__(self, channel, *, writable, poses, preboiled=False):
        self.writable = writable
        self._motion = writable or poses
        self._socket = channel
        self._lock = threading.RLock()
        self._ack = threading.Event()
        self._preboiled = preboiled
        self._bench_sample = threading.Event()
        self._ready = threading.Event()
        self._sensors = SimTelemetry()
        self._drive = Dex3Drive()
        self._support = Dex3Drive()
        self._pose = self._owner = self._start = self._fault = None
        self._latched = self._bench = self._sequence = False
        self._target = REST.copy()
        self._time = None
        self._thread = threading.Thread(target=self._listen, name="isaac-telemetry", daemon=True)
        self._thread.start()

    def _listen(self):
        try:
            while True:
                msg = wire.receive(self._socket)
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                with self._lock:
                    self._sample(msg)
                    self._ready.set()
                    if self._motion and not self._latched and (self.armed or self.pose_active):
                        try:
                            self.read()
                        except RuntimeError as exc:
                            self._trip(str(exc))
        except (OSError, EOFError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            with self._lock:
                self._fault = f"Isaac Sim telemetry unavailable. {exc}"
                self._ready.set()

    def _sample(self, msg):
        stamp, seconds = finite_array([msg["stamp"], msg["time"]], (2,))
        if stamp > time.monotonic() or (self._time is not None and seconds <= self._time):
            raise RuntimeError("Out-of-order Isaac Sim sample")
        q, dq, torque = [finite_array(msg[k], (43,)) for k in ("q", "dq", "tau")]
        if self._time is not None:
            dt = seconds - self._time
            self._sensors.heat.advance(dt, torque[MOTORS], dq[MOTORS])
            self._drive.advance(dt, torque[36:], dq[36:])
            self._support.advance(dt, torque[22:29], dq[22:29])
        self._time = seconds
        # PhysX can oscillate by a few nanoradians across a zero-angle stop.
        # Quantize the support encoders before using them for the first hold.
        self._instruments = dict(msg["bench"], left_rad=q[22:29].round(6).tolist())
        if msg.get("bench_connected"):
            self._bench_sample.set()
        if msg["stopped"] is True:
            self._latched = self._sensors.panic = True
            self._sensors.reason = msg["reason"]
        ack = self._sensors.sample_joints(
            q,
            dq,
            finite_array(msg["imu"], (4,)),
            finite_array(msg["pressure"], (9, 12)),
            seconds,
            stamp,
        )
        if ack and time.monotonic() - stamp < limits.telemetry.panic_age_s:
            self._ack.set()

    @property
    def armed(self):
        return self._start is not None

    @property
    def pose_active(self):
        return self._pose is not None

    @property
    def stop_connected(self):
        return self._motion and not self._fault and not self._latched

    def telemetry(self):
        with self._lock:
            if self._fault:
                raise RuntimeError(self._fault)
            return self._sensors.state(time.monotonic())

    def read(self, timeout=0.0):
        if not self._ready.wait(timeout):
            raise RuntimeError("Waiting for Isaac Sim telemetry")
        with self._lock:
            state = self.telemetry()
            if self._latched:
                raise RuntimeError(self._sensors.reason or "Isaac Sim stop latched")
            ref = self._start or self._pose
            if ref:
                elapsed = time.monotonic() - self._last
                if self._pose or self._sequence:
                    check_pose_control(state, ref, self._target[ARMS], elapsed, self.stop_connected)
                else:
                    check_control(state, ref, self._target[29:36], elapsed, self.stop_connected)
            return state

    def begin_pose(self):
        with self._lock:
            if not self._motion or self.armed or self.pose_active:
                raise RuntimeError("Read-only or already controlling arms")
            state = self.read()
            check_armable(state)
            arms = bounded_pose(state.q[ARMS], state.q[ARMS], 0)
            check_pose_control(state, state, arms, 0, self.stop_connected)
            self._target[ARMS] = arms
            self._pose, self._owner = state, threading.current_thread()
            self._last = time.monotonic()
            return state

    def release_pose(self):
        with self._lock:
            if self._owner and self._owner is not threading.current_thread():
                raise RuntimeError("Only the pose owner can release the arms")
            self._owner = None

    def arm(self):
        with self._lock:
            if not self.writable or self.armed or self._owner:
                raise RuntimeError("No exclusive Isaac Sim command lease")
            state = self.read()
            check_armable(state)
            if not self.pose_active:
                self._last = time.monotonic()
            self._target[12:22] = state.q[12:22]
            self._target[29:] = state.q[29:]
            self._start, self._pose = state, None
            return state

    def send_pose(self, arms, *, gravity):
        with self._lock:
            if self._owner is not threading.current_thread():
                raise RuntimeError("No pose stream on this thread")
            return self._send(arms, None, gravity)

    def send(self, arm, hand, *, gravity):
        with self._lock:
            if not self.armed or self._sequence:
                raise RuntimeError("No pickup lease")
            return self._send(np.r_[self._start.q[15:22], arm], hand, gravity)

    def connect_bench(self):
        if self._preboiled and not self._bench:
            with self._lock:
                self.read()
                if not self.writable:
                    raise RuntimeError("Cannot prepare a read-only bench")
                wire.send(self._socket, {"connect_bench": True})
            # Keep the posture thread free to renew commands while waiting for
            # the first measurement after the simulated bench was prepared.
            if not self._bench_sample.wait(limits.telemetry.body_age_s):
                raise RuntimeError("Missing Isaac Sim bench startup sample")
            if not self.instruments()["boiled"]:
                raise RuntimeError("Could not prepare the simulated kettle. Check base and tilt.")
        self._bench = True

    def instruments(self):
        with self._lock:
            self.read()
            return dict(self._instruments)

    def send_sequence(self, target, *, gravity, handle=False):
        with self._lock:
            if not self.armed or not self._bench:
                raise RuntimeError("No instrumented command lease")
            try:
                target = finite_array(target, (43,))
                self._sequence = True
                return self._send(
                    target[ARMS], target[36:], gravity, handle=handle, left=target[22:29]
                )
            except RuntimeError as exc:
                self._trip(str(exc))
                raise

    def _send(self, arms, hand, gravity, *, handle=False, left=None):
        try:
            state = self.read()
            now = time.monotonic()
            dt = now - self._last
            target = self._target.copy()
            target[ARMS] = bounded_pose(arms, self._target[ARMS], dt)
            tau = bounded_gravity(gravity)
            packet = target.copy()
            if left is not None:
                if np.any((left < _LEFT_MIN) | (left > _LEFT_MAX)):
                    raise RuntimeError("Left hand outside joint range")
                measured = np.asarray(self._instruments["left_rad"])
                motor = limits.motor
                step = min(motor.max_step_s, dt) * motor.hand_speed_rad_s
                error = target[22:29] + np.clip(left - target[22:29], -step, step) - measured
                if np.max(np.abs(error)) > motor.hand_tracking_rad + step:
                    raise RuntimeError("Left hand tracking error")
                target[22:29] = measured + np.clip(
                    error, -motor.hand_tracking_rad, motor.hand_tracking_rad
                )
                packet[22:29] = self._support.target(target[22:29], measured, dt)
            if hand is not None:
                _, fingers = bounded_targets(
                    arms[7:],
                    hand,
                    self._target[29:36],
                    self._target[36:],
                    state.q[36:],
                    dt,
                    handle=handle,
                )
                target[36:] = fingers
                packet[36:] = self._drive.target(fingers, state.q[36:], dt)
            hands = int(hand is not None) + int(left is not None)
            wire.send(
                self._socket, dict(q=packet.tolist(), gravity=tau.tolist(), stamp=now, hands=hands)
            )
            self._last, self._target = now, target
            return state
        except (OSError, ValueError, RuntimeError) as exc:
            self._trip(str(exc))
            raise RuntimeError(f"Isaac Sim command rejected. {exc}") from exc

    def _trip(self, reason):
        if not self._latched:
            self._latched = True
            try:
                wire.send(self._socket, dict(stop=reason))
            except OSError as exc:
                self._fault = str(exc)

    def request_stop(self):
        with self._lock:
            if not self._motion:
                raise RuntimeError("No simulation stop channel")
            self._trip("Operator stop requested")

    def stop(self):
        with self._lock:
            if not (self._latched or self.armed or self.pose_active):
                return False
            self._trip("Stopped")
        return self._ack.wait(limits.bridge.stop_ack_s)


def _shutdown(proc, channel):
    try:
        wire.send(channel, {"close": True})
        proc.wait(timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@contextmanager
def open_isaacsim(args, directory):
    """Launch one isolated local Kit process. There is no fallback to another device."""
    cfg = _settings(args)
    python = _path(args.isaacsim["isaac-python"])
    if not python.is_file():
        raise RuntimeError(f"Missing Isaac Sim Python at {python}. See docs/isaacsim.md")
    log = Path(directory or ROOT / ".cache") / "isaacsim.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Starting Isaac Sim. Startup and shader logs in {log}", flush=True)
    with ExitStack() as stack:

        def pair(kind):
            a, b = socket.socketpair(type=kind)
            return stack.enter_context(a), stack.enter_context(b)

        control, child = pair(socket.SOCK_SEQPACKET)
        images, source = pair(socket.SOCK_STREAM)
        output = stack.enter_context(log.open("wb"))
        fds = (child.fileno(), source.fileno())
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")
        }
        env.update(PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")
        # On hybrid laptops Vulkan may list Intel before the discrete RTX.
        # Respect explicit driver selection and keep these changes inside Kit.
        icd = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
        if icd.exists() and not {"VK_DRIVER_FILES", "VK_ICD_FILENAMES"} & env.keys():
            env["VK_DRIVER_FILES"] = str(icd)
        compat = ROOT / ".cache/isaac-compat/usr/lib/x86_64-linux-gnu"
        if (compat / "libxml2.so.2").is_file():
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                filter(None, (str(compat), env.get("LD_LIBRARY_PATH")))
            )
        proc = subprocess.Popen(
            [str(python), str(ROOT / "isaac_worker.py"), *map(str, fds)],
            cwd=ROOT,
            env=env,
            pass_fds=fds,
            stdout=output,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        stack.callback(_shutdown, proc, control)
        child.close()
        source.close()
        wire.send(control, cfg)
        camera = IsaacCamera(images)
        body = IsaacBody(
            control, writable=args.execute, poses=args.enable_poses, preboiled=cfg["preboiled"]
        )
        end = time.monotonic() + args.isaacsim["startup-timeout-s"]
        while time.monotonic() < end:
            if body._fault or proc.poll() is not None or camera._error:
                detail = body._fault or camera._error or "Worker exited"
                raise RuntimeError(f"{detail}. See {log} and docs/isaacsim.md")
            if body._ready.is_set() and camera.status()["ok"]:
                body.read()
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(f"Isaac Sim startup timed out. See {log}")
        try:
            yield IsaacSimIO(camera, body, args)
        finally:
            if body.stop_connected and (body.armed or body.pose_active):
                body.stop()
