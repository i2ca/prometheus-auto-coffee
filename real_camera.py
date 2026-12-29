"""Read-only subscriber for the Prometheus cameras_wla_server.py publisher."""

import base64
import io
import json
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import zmq
from PIL import Image


class CameraError(RuntimeError):
    """No trustworthy current observation is available."""


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    timestamp: float  # Unix seconds from the selected sensor on the Jetson
    received: float  # local monotonic time
    config: dict = field(default_factory=dict)
    key: str = "head_stereo_left"
    intrinsics: dict | None = None
    depth_png: str | None = field(default=None, repr=False)

    @property
    def sensor(self):
        # The publisher uses the same head_stereo_left key for two cameras.
        if self.config.get("cabeca_realsense_como_zed") is True:
            return "D435i"
        if self.config.get("zed") is True:
            return "ZED"
        return "Unknown"

    def age(self):
        # A clock correction must not make an old, disconnected stream appear live.
        return max(time.time() - self.timestamp, time.monotonic() - self.received)


def decode_frame(packet, key="head_stereo_left"):
    """Decode the first ZMQ part. Unrelated binary depth parts are ignored."""
    received = time.monotonic()
    try:
        message = json.loads(packet)
        timestamp = message["timestamps"][key]
        encoded = message["images"][key]
        server = message.get("servidor", {})
        config = server.get("config", {})
        optics = server.get("intrinsecos")
        intrinsics = optics.get("CabecaRealSenseComoZed") if isinstance(optics, dict) else None
        if not isinstance(config, dict) or not isinstance(encoded, str):
            raise CameraError("Invalid WLA camera metadata or image")
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp <= 0:
            raise CameraError(f"Invalid {key} timestamp")
        with Image.open(
            io.BytesIO(base64.b64decode(encoded, validate=True)), formats=["JPEG"]
        ) as im:
            if im.size != (640, 480) or im.mode != "RGB":
                raise CameraError(f"Expected a 640x480 color JPEG from {key}")
            # The Jetson sends RGB arrays directly to OpenCV's BGR JPEG encoder.
            # Reverse the channels decoded by Pillow to recover the source RGB.
            rgb = np.asarray(im)[:, :, ::-1].copy()
    except KeyError as exc:
        raise CameraError(f"Missing image or timestamp for {key}") from exc
    except (
        OSError,
        TypeError,
        ValueError,
        OverflowError,
        AttributeError,
        RecursionError,
        Image.DecompressionBombError,
    ) as exc:
        raise CameraError(f"Invalid WLA camera packet for {key}") from exc
    rgb.flags.writeable = False
    depth = message["images"].get("head_d435_depth")
    if not isinstance(depth, str) or message["timestamps"].get("head_d435_depth") != timestamp:
        depth = None
    return Frame(rgb, timestamp, received, config, key, intrinsics, depth)


class RealCamera:
    """A single SUB socket, owned by one worker, shared by readers via snapshots.

    Synchronize the Jetson and workstation clocks. The publisher can repeat
    the same frame at 30 Hz even after the camera stops acquiring images.
    """

    def __init__(self, host, port=5555, key="head_stereo_left", max_age=0.5):
        if not math.isfinite(max_age) or max_age <= 0:
            raise ValueError("Camera max_age must be finite and positive")
        self.endpoint = f"tcp://{host}:{port}"
        self.key = key
        self.max_age = max_age
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="head-camera", daemon=True)
        self._frame = None
        self._error = f"Waiting for {key} on {self.endpoint}"

    def start(self):
        self._thread.start()
        return self

    def close(self):
        with self._condition:
            self._stop.set()
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()

    def _run(self):
        try:
            with zmq.Context.instance().socket(zmq.SUB) as socket:
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.RCVHWM, 2)
                socket.setsockopt(zmq.MAXMSGSIZE, 8 * 1024 * 1024)
                socket.setsockopt(zmq.SUBSCRIBE, b"")
                socket.connect(self.endpoint)
                while not self._stop.is_set():
                    if not socket.poll(100, zmq.POLLIN):
                        continue
                    # The sensor protocol can append binary depth parts. CONFLATE
                    # would discard the JSON header of multipart messages.
                    packet = socket.recv_multipart()[0]
                    while not self._stop.is_set() and socket.poll(0, zmq.POLLIN):
                        packet = socket.recv_multipart()[0]
                    self._update(packet)
        except zmq.ZMQError as exc:
            with self._condition:
                self._error = f"Camera subscriber stopped: {exc}"
                self._condition.notify_all()

    def _update(self, packet):
        try:
            frame = decode_frame(packet, self.key)
            if frame.timestamp > time.time() + 0.1:
                raise CameraError("Camera timestamp in the future. Synchronize both clocks.")
            if self._frame is not None:
                if frame.timestamp == self._frame.timestamp:
                    return  # Never renew the local receipt time of repeated images.
                if frame.timestamp < self._frame.timestamp:
                    raise CameraError("Out-of-order camera timestamp")
        except CameraError as exc:
            with self._condition:
                self._error = str(exc)
                self._condition.notify_all()
        else:
            with self._condition:
                self._frame = frame
                self._error = None
                self._condition.notify_all()

    def latest(self):
        """Return a fresh, read-only frame or raise CameraError immediately."""
        with self._condition:
            if self._stop.is_set():
                raise CameraError("Camera subscriber closed")
            if self._error:
                raise CameraError(self._error)
            if self._frame.age() > self.max_age:
                raise CameraError(f"Stale {self.key} frame. Check the camera and clock sync.")
            return self._frame

    def wait(self, timeout=5.0):
        """Wait at most timeout seconds for a fresh frame."""
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                try:
                    return self.latest()
                except CameraError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or self._stop.is_set():
                        raise
                    self._condition.wait(remaining)

    def status(self):
        with self._condition:
            error = None
            try:
                self.latest()
            except CameraError as exc:
                error = str(exc)
            return {
                "ok": error is None,
                "key": self.key,
                "sensor": self._frame.sensor if self._frame and not error else None,
                "timestamp": self._frame.timestamp if self._frame else None,
                "age_ms": round(1000 * self._frame.age()) if self._frame else None,
                "error": error,
            }
