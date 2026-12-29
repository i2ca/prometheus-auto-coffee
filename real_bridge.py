"""I2CA G1 v3 JSON/ZMQ transport for a right-handed mug trial.

Wire format: UnifoLM-WLA-Prometheus/lerobot-ext/robo_g1/{teste_cotovelo,
dex3_g1_server_v3_panico}.py and wla/{roda_wla_real,tato_dex3}.py.
No leg, walking, left hand, gain override or remote rearm interface.
"""

from threading import Condition, Event, Thread
from time import monotonic, time

import numpy as np
import zmq

from real_thermal import Temperatures as Temperatures
from real_thermal import read_temperatures
from robot_limits import limits
from robot_signals import (
    ARM_KD,
    ARM_KP,
    HAND_KD,
    HAND_KP,
    State,
    bounded_gravity,
    bounded_targets,
    hand_bounds,
)
from robot_signals import contact_kpa as contact_kpa
from robot_signals import finite_array as _array

# SDK right hand = thumb, index, middle. In the MJCF it is thumb, middle, index.
_HAND_ORDER = [0, 1, 2, 5, 6, 3, 4]  # self-inverse
_ARM = slice(29, 36)
_HAND = slice(36, 43)
_INPUT_PORTS = (6001, 6002, 6004, 6007)


def __getattr__(name):
    """Keep the bridge's historical exports tied to the active profile."""
    if name == "ARM_SPEED":
        return limits.motor.arm_speed_rad_s
    if name == "HAND_SPEED":
        return limits.motor.hand_speed_rad_s
    if name in ("HAND_MIN", "HAND_MAX"):
        return hand_bounds()[0 if name == "HAND_MIN" else 1]
    raise AttributeError(name)


def _fresh_panic(stamp):
    # A queued status cannot make the bridge ready or confirm a latched stop.
    return -limits.telemetry.clock_lead_s <= time() - stamp < limits.telemetry.panic_age_s


def _state(messages, now, thermal):
    telemetry = limits.telemetry
    ages = (telemetry.body_age_s, telemetry.hand_age_s, telemetry.mode_age_s, telemetry.panic_age_s)
    for port, limit in zip(_INPUT_PORTS, ages, strict=True):
        if port not in messages or now - messages[port][0] >= limit:
            raise RuntimeError(f"Missing or stale bridge data on port {port}")
    body, hand, mode, panic = (messages[p][1] for p in _INPUT_PORTS)
    if not _fresh_panic(panic["t"]):
        raise RuntimeError("Stale panic status or Jetson clock offset")
    motors = body["motor_state"]
    right = hand["motor_state"]
    pads = hand.get("press_sensor_state")
    pressure = _array([pad["pressure"] for pad in pads], (9, 12)) if pads else None

    def joints(key):
        q = _array([m[key] for m in motors[:29]], (29,))
        fingers = _array([m[key] for m in right], (7,))
        return np.concatenate((q[:22], np.zeros(7), q[22:], fingers[_HAND_ORDER]))

    temperatures = _array([m["temperature"] for m in motors[12:29]], (17,))
    block = thermal.block(temperatures, now) if thermal else "Motor temperatures unavailable."
    machine = body["mode_machine"]
    if type(machine) is not int or not 0 <= machine <= 255:
        raise RuntimeError("Invalid G1 mode_machine")
    return State(
        q=joints("q"),
        dq=joints("dq"),
        mode=mode["robot_mode"],
        mode_machine=machine,
        panic=panic["panico"] is not False,
        gpio_ok=panic["gpio"] == "ok" and panic["botao_ok"] is True,
        reason=str(panic["motivo"]),
        rpy=_array(body["imu_state"]["rpy"], (3,)),
        temperature=float(temperatures.max()),
        thermal=thermal if thermal and now < thermal.expires else None,
        thermal_block=block,
        pressure=pressure,
        hand_time=messages[6002][0],
    )


def _motor(q=0.0, kp=0.0, kd=0.0, tau=0.0, mode=0):
    return dict(mode=mode, q=float(q), dq=0.0, kp=kp, kd=kd, tau=float(tau))


def _commands(start, arm, fingers, gravity):
    # The arm_sdk weight is slot 29. Do not acquire the legs or use rt/lowcmd.
    mc = [_motor() for _ in range(35)]
    mc[29]["q"] = 1.0
    for i, (kp, kd) in enumerate(((300, 3), (100, 4), (300, 3)), 12):
        mc[i] = _motor(start.q[i], kp, kd, mode=1)
    # arm_sdk takes both arms. Hold the measured left pose with the panel's
    # gains. Never target the nominal left preset or energize passive joint 20.
    tau = bounded_gravity(gravity)
    for i in range(15, 29):
        if i == 20:
            mc[i] = _motor(start.q[i], mode=1)
            continue
        j = (i - 15) % 7
        q = start.q[i] if i < 22 else arm[j]
        mc[i] = _motor(q, ARM_KP[j], ARM_KD[j], tau[i - 15], mode=1)
    body = dict(mode_pr=1, mode_machine=start.mode_machine, motor_cmd=mc)
    hand = [_motor(q, HAND_KP, HAND_KD, mode=16 | i) for i, q in enumerate(fingers[_HAND_ORDER])]
    return {"topic": "rt/arm_sdk", "data": body}, {
        "topic": "rt/dex3/right/cmd",
        "data": {"motor_cmd": hand},
    }


def _endpoint(host, port):
    return f"tcp://{host}:{port}"


def _socket(host, port, kind):
    sock = zmq.Context.instance().socket(kind)
    try:
        sock.linger = 0
        if kind == zmq.SUB:
            sock.rcvhwm = 4
            sock.maxmsgsize = 64 * 1024
            sock.subscribe(b"")
        else:
            sock.sndhwm = 2
            sock.immediate = 1  # never enqueue movements for a future connection
        sock.connect(_endpoint(host, port))
        return sock
    except BaseException:
        sock.close()
        raise


class Bridge:
    """One trial. Use arm/send/close on one control thread. stop() is thread-safe.

    The monitor owns its SUB and panic sockets, including the independent
    software watchdog. A lost network can still prevent a stop from reaching
    the bridge. Always have the physical emergency stop available.
    """

    def __init__(self, host, *, writable=False, panic_only=False):
        if writable and panic_only:
            raise ValueError("A stop-only session cannot stream arm targets")
        self.host = host
        self.writable = writable
        self._can_stop = writable or panic_only
        self._panic_connected = False
        self._lock = Condition()
        self._closed = Event()
        self._stopped = Event()
        self._ack = Event()
        self._messages = {}
        self._start = None
        self._fault = ""
        self._outputs = []
        self._thermal = None
        try:
            if writable:
                for port in (6000, 6003):
                    self._outputs.append(_socket(host, port, zmq.PUSH))
            self._worker = Thread(target=self._watch, daemon=True, name="v3-bridge")
            self._thermometer = Thread(target=self._watch_thermal, daemon=True, name="g1-thermal")
            self._thermometer.start()
            self._worker.start()
        except BaseException:
            self._closed.set()
            for sock in self._outputs:
                sock.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _trip(self, reason):
        # Requires _lock. A tripped session cannot be reused, even if the
        # operator subsequently rearms the bridge from a separate console.
        self._fault = self._fault or str(reason)
        if self._start is not None:
            self._stopped.set()
        self._lock.notify_all()

    def _check(self):
        if self._closed.is_set() or self._fault:
            raise RuntimeError(self._fault or "Bridge closed")
        now = monotonic()
        state = _state(self._messages, now, self._thermal)
        if self._start is not None:
            if now - self._last >= limits.bridge.command_silence_s:
                raise RuntimeError("G1 command watchdog expired")
            if not self._panic_connected:
                raise RuntimeError("Lost panic channel")
            if not state.ready or state.mode_machine != self._start.mode_machine:
                raise RuntimeError(f"G1 interlock changed: {state.thermal_block or state.reason or state.mode}")
            tracking = limits.bridge.right_arm_tracking_rad
            if np.max(np.abs(state.q[_ARM] - self._arm)) > tracking:
                raise RuntimeError(f"Right arm tracking error exceeds {tracking:g} rad")
            left_drift = np.max(np.abs(state.q[15:22] - self._start.q[15:22]))
            if left_drift > limits.motion.left_arm_drift_rad:
                raise RuntimeError("Left arm moved during pickup")
        return state

    def _watch_thermal(self):
        # HTTP must never delay the ZMQ command watchdog or stop requests.
        while not self._closed.is_set():
            try:
                sample = read_temperatures(self.host)
            except Exception:
                sample = None
            with self._lock:
                self._thermal = sample
                self._lock.notify_all()
            self._closed.wait(0.25)

    def _watch(self):
        sockets = {}
        panic = None
        try:
            if self._can_stop:
                panic = _socket(self.host, 6006, zmq.PUSH)
            poller = zmq.Poller()
            for port in _INPUT_PORTS:
                sock = _socket(self.host, port, zmq.SUB)
                sockets[sock] = port
                poller.register(sock, zmq.POLLIN)
            next_stop = 0
            while not self._closed.is_set():
                try:
                    for sock, _ in poller.poll(5):
                        port = sockets[sock]
                        msg = sock.recv_json(zmq.NOBLOCK)
                        if port == 6002:
                            if msg["data"]["side"] != "right":
                                continue
                            if msg["topic"] != "rt/dex3/right/state":
                                raise RuntimeError("Unexpected right hand topic")
                            msg = msg["data"]
                        if port == 6001:
                            if msg["topic"] != "rt/lowstate":
                                raise RuntimeError("Unexpected lowstate topic")
                            msg = msg["data"]
                        with self._lock:
                            self._messages[port] = (monotonic(), msg)
                            if (
                                port == 6007
                                and self._stopped.is_set()
                                and msg["panico"] is True
                                and _fresh_panic(msg["t"])
                            ):
                                self._ack.set()
                            self._lock.notify_all()
                    with self._lock:
                        if panic is not None:
                            self._panic_connected = bool(panic.poll(0, zmq.POLLOUT))
                        if self._start is not None and not self._fault:
                            self._check()
                except Exception as exc:
                    with self._lock:
                        self._trip(f"Bridge monitor: {exc}")
                if self._stopped.is_set() and not self._ack.is_set() and monotonic() >= next_stop:
                    try:
                        panic.send_json({"panico": True}, zmq.NOBLOCK)
                    except zmq.Again:
                        pass
                    next_stop = monotonic() + 0.05
        except Exception as exc:
            with self._lock:
                self._trip(f"Bridge disconnected: {exc}")
        finally:
            for sock in sockets:
                sock.close()
            if panic is not None:
                panic.close()

    @property
    def armed(self):
        """Whether the trial acquired control, even if it has since tripped.

        Call stop() to confirm a latched panic in either case. This flag
        never grants permission to send commands.
        """
        with self._lock:
            return self._start is not None

    @property
    def stop_connected(self):
        """The local stop socket is writable. Delivery still requires a live network."""
        with self._lock:
            return (self._can_stop and self._panic_connected
                    and not self._closed.is_set() and not self._fault)

    def telemetry(self):
        """For the dashboard only. Observe live status even after a local stop."""
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Bridge closed")
            try:
                return _state(self._messages, monotonic(), self._thermal)
            except Exception as exc:
                raise RuntimeError(f"Cannot read G1 telemetry: {exc}") from exc

    def read(self, timeout=0.0):
        deadline = monotonic() + timeout
        with self._lock:
            while True:
                try:
                    return self._check()
                except Exception as exc:
                    if self._start is not None:
                        self._trip(exc)
                    remaining = deadline - monotonic()
                    if self._fault or self._closed.is_set() or remaining <= 0:
                        raise RuntimeError(f"Cannot read G1 state: {exc}") from exc
                    self._lock.wait(remaining)

    def arm(self):
        """Accept an independently rearmed, stationary bridge. Send nothing."""
        with self._lock:
            if not self.writable or self._start is not None:
                raise RuntimeError("Read-only or already armed")
            state = self.read()
            if (
                not state.ready
                or np.max(np.abs(state.dq[12:36])) > limits.posture.upper_body_speed_rad_s
            ):
                raise RuntimeError(
                    "Need a stationary G1, loco, cool joints and a released GPIO stop"
                )
            if not self._panic_connected or not all(s.poll(0, zmq.POLLOUT) for s in self._outputs):
                raise RuntimeError("Bridge command sockets are not connected")
            self._arm = state.q[_ARM].copy()
            self._hand = state.q[_HAND].copy()
            self._last = monotonic()
            self._start = state
            return self.read()

    def send(self, arm, hand, *, gravity=None):
        """Rate-limit one target. Call continuously at ~50 Hz after arm()."""
        with self._lock:
            if self._start is None:
                raise RuntimeError("Arm the writable bridge before sending commands")
            try:
                state = self._check()
                now = monotonic()
                arm, hand = bounded_targets(
                    arm, hand, self._arm, self._hand, state.q[_HAND], now - self._last
                )
                messages = _commands(self._start, arm, hand, gravity)
                for sock, msg in zip(self._outputs, messages):
                    sock.send_json(msg, zmq.NOBLOCK, allow_nan=False)
                self._arm, self._hand, self._last = arm, hand, now
                return state
            except Exception as exc:
                self._trip(f"G1 command rejected: {exc}")
                raise RuntimeError(self._fault) from exc

    def request_stop(self):
        """Immediately request the v3 latch, including during a Jetson pose."""
        with self._lock:
            if not self._can_stop or self._closed.is_set():
                raise RuntimeError("No software stop channel. Use the physical stop.")
            self._trip("Operator stop requested")
            self._stopped.set()

    def stop(self):
        """Latch the trial. True only on a positive live v3 panic status."""
        with self._lock:
            self._trip("Stopped")
            if self._start is None:
                return False
        return self._ack.wait(limits.bridge.stop_ack_s)

    def close(self):
        if not self._closed.is_set():
            self.stop()
            self._closed.set()
            self._worker.join(timeout=0.5)
            self._thermometer.join(timeout=0.6)
            for sock in self._outputs:
                sock.close()
