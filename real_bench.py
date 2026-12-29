"""Read one installation's physical bench sensor stream on local ZeroMQ IPC.

The instrument gateway binds a PUB socket and sends single-part UTF-8 JSON
samples. Each sample has exactly these fields:

    {"schema": "prometheus-bench/1", "station_id": <profile station_id>,
     "sequence": <increasing nonnegative integer>, "timestamp": <Unix seconds>,
     "sensors": <all flags and numbers below>}

The timestamp is the acquisition time of the oldest required measurement.
Publish complete, calibrated, live measurements. The gateway must detect
missing instruments and faults. An absent signal cannot be represented as
zero. Optional scale_g and temperature_c diagnostics may be omitted, sent as
numbers from this exposure, or sent as {"value": <number>, "timestamp": <Unix
seconds>} when acquired separately. Omit old readings or retain their actual
acquisition timestamps. Diagnostics never provide evidence for control.
Left-hand state belongs to the robot transport, never to this publisher.
"""

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass

import zmq

from robot_limits import limits


SCHEMA = "prometheus-bench/1"
MAX_BYTES = 8192
_FLAGS = {
    "seated", "heating", "boiled", "drained", "filter_supported", "mug_supported",
    "service_supported", "mug_upright", "kettle_upright", "handle_load",
}
# Wire-format bounds, inclusive. The gateway must additionally enforce each
# installed instrument's calibrated range. Never clip a reading into range.
_RANGES = {
    "water_ml": (0, 10_000),
    "received_ml": (0, 2_000),
    "spilled_ml": (0, 10_000),
    "flow_ml_s": (0, 10_000),
    "switch_mm": (0, 100),
    "handle_force_n": (0, 1_000),
    "handle_fingers_n": (0, 1_000),
    "handle_palm_n": (0, 1_000),
}
_OPTIONAL = {"scale_g": (0, 50_000), "temperature_c": (0, 120)}
_FIELDS = _FLAGS | _RANGES.keys()


def validate_source(profile):
    """Check the source descriptor without opening a device or resolving a path."""
    if not isinstance(profile, dict) or profile.keys() != {"station_id", "endpoint"}:
        raise ValueError("Expected a bench station_id and endpoint")
    station = profile["station_id"]
    if not isinstance(station, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", station):
        raise ValueError("Invalid bench station_id")
    endpoint = profile["endpoint"]
    if not isinstance(endpoint, str) or not endpoint.startswith("ipc:///"):
        raise ValueError("Expected an absolute local bench IPC endpoint")
    path = endpoint[len("ipc://"):]
    if (not path.isprintable() or any(part in ("", ".", "..") for part in path.split("/")[1:])
            or "*" in path or len(os.fsencode(path)) > 107):
        raise ValueError("Invalid local bench IPC path")
    return dict(profile)


def validate_sensors(values):
    if not isinstance(values, dict) or not _FIELDS <= values.keys() <= _FIELDS | _OPTIONAL.keys():
        raise ValueError("Missing or unexpected bench sensor fields")
    for key in _FLAGS:
        if type(values[key]) is not bool:
            raise ValueError(f"Expected a boolean bench signal for {key}")
    for key, (lo, hi) in _RANGES.items():
        value = values[key]
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f"Invalid bench reading for {key}")
    stand, pad = values["filter_supported"], values["service_supported"]
    if (stand and pad) or ((stand or pad) and not values["mug_supported"]):
        raise ValueError("Inconsistent mug support switches")
    if values["drained"] and values["flow_ml_s"] > 0:
        raise ValueError("Filter still flowing while reporting drained")
    if values["heating"] and (
        values["boiled"] or not values["seated"] or not values["kettle_upright"] or not values["water_ml"]
    ):
        raise ValueError("Inconsistent kettle heating signals")
    fingers, palm = values["handle_fingers_n"], values["handle_palm_n"]
    if (values["handle_load"] != (fingers > 0 and palm > 0)
            or not math.isclose(values["handle_force_n"], fingers + palm, rel_tol=1e-6)):
        raise ValueError("Inconsistent handle force signals")


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate bench field")
    return record


@dataclass(frozen=True)
class _Sample:
    sequence: int
    timestamp: float
    received: float
    sensors: dict

    def check_age(self, now, wall):
        telemetry = limits.telemetry
        if not (
            0 <= now - self.received < telemetry.body_age_s
            and -telemetry.clock_lead_s <= wall - self.timestamp < telemetry.body_age_s
        ):
            raise ValueError("Stale bench sample or clock offset")

    def readings(self, wall):
        """Copy control signals and include only credible, current diagnostics."""
        result = self.sensors.copy()
        for key, (lo, hi) in _OPTIONAL.items():
            value = result.pop(key, None)
            if isinstance(value, dict):
                if value.keys() != {"value", "timestamp"}:
                    continue
                stamp = value["timestamp"]
                if not (
                    type(stamp) in (int, float) and 0 < stamp < 10**12
                    and -limits.telemetry.clock_lead_s <= wall - stamp < limits.telemetry.body_age_s
                ):
                    continue
                value = value["value"]
            if type(value) in (int, float) and lo <= value <= hi:
                result[key] = value
        return result


def _decode(packet, station_id, received):
    if not 0 < len(packet) <= MAX_BYTES:
        raise ValueError("Empty or oversized bench sample")
    data = json.loads(packet.decode("utf-8"), object_pairs_hook=_unique)
    if (not isinstance(data, dict)
            or data.keys() != {"schema", "station_id", "sequence", "timestamp", "sensors"}
            or data["schema"] != SCHEMA or data["station_id"] != station_id):
        raise ValueError("Unexpected bench schema or station")
    seq, stamp = data["sequence"], data["timestamp"]
    if type(seq) is not int or not 0 <= seq < 2**63:
        raise ValueError("Invalid bench sequence")
    if type(stamp) not in (int, float) or not 0 < stamp < 10**12:
        raise ValueError("Invalid bench timestamp")
    validate_sensors(data["sensors"])
    return _Sample(seq, stamp, received, data["sensors"])


class BenchReceiver:
    """One SUB worker, nonblocking snapshot reads and a latched stream fault."""

    def __init__(self, profile):
        source = validate_source(profile)
        self._station_id = source["station_id"]
        self._endpoint = source["endpoint"]
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="bench-instruments", daemon=True)
        self._latest = None
        self._fault = None

    def __enter__(self):
        if self._stop.is_set():
            raise RuntimeError("Bench receiver closed")
        self._thread.start()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join()

    def _run(self):
        try:
            # libzmq drops overlong frames before Python can inspect them.
            # A disconnected publisher must invalidate the previous reading too.
            with (
                zmq.Context.instance().socket(zmq.SUB) as socket,
                socket.get_monitor_socket(events=zmq.EVENT_DISCONNECTED) as disconnect,
            ):
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.RCVHWM, 4)
                socket.setsockopt(zmq.MAXMSGSIZE, MAX_BYTES)
                socket.setsockopt(zmq.SUBSCRIBE, b"")
                poller = zmq.Poller()
                poller.register(socket, zmq.POLLIN)
                poller.register(disconnect, zmq.POLLIN)
                socket.connect(self._endpoint)
                while not self._stop.is_set():
                    ready = dict(poller.poll(10))
                    if disconnect in ready:
                        raise RuntimeError("Bench publisher disconnected")
                    if socket not in ready:
                        if self._latest is not None:
                            self._latest.check_age(time.monotonic(), time.time())
                        continue
                    packet = socket.recv(zmq.NOBLOCK)
                    received = time.monotonic()
                    if socket.getsockopt(zmq.RCVMORE):
                        raise ValueError("Multipart bench sample")
                    sample = _decode(packet, self._station_id, received)
                    previous = self._latest
                    if previous is not None:
                        previous.check_age(received, time.time())
                        if sample.sequence <= previous.sequence or sample.timestamp <= previous.timestamp:
                            raise ValueError("Repeated or out-of-order bench sample")
                    sample.check_age(time.monotonic(), time.time())
                    with self._lock:
                        self._latest = sample
        except Exception as exc:
            # No malformed packet or transport failure may leave a usable old reading.
            with self._lock:
                self._fault = self._fault or f"Bench receiver failed. {exc}"
                self._stop.set()

    def read(self):
        """Return only controller signals, isolated from mutation by the caller."""
        with self._lock:
            if self._fault:
                raise RuntimeError(self._fault)
            if self._stop.is_set():
                raise RuntimeError("Bench receiver closed")
            if self._latest is None:
                raise RuntimeError("Waiting for a complete bench sample")
            wall = time.time()
            try:
                self._latest.check_age(time.monotonic(), wall)
            except ValueError as exc:
                self._fault = str(exc)
                self._stop.set()
                raise RuntimeError(self._fault) from exc
            return self._latest.readings(wall)
