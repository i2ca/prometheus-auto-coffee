"""I2CA G1 v3 JSON/ZMQ transport for bilateral posture and a right-handed mug trial.

Wire format: UnifoLM-WLA-Prometheus/lerobot-ext/robo_g1/{teste_cotovelo,
dex3_g1_server_v3_panico}.py and wla/{roda_wla_real,tato_dex3}.py.
No leg, walking, gain override or remote rearm interface. The optional
instrumented transport can only hold the left hand at its measured posture.
"""

import http.client
import json
from threading import Condition, Event, Thread, current_thread
from time import monotonic, time

import numpy as np
import zmq

from real_bench import validate_sensors
from real_thermal import Temperatures as Temperatures
from real_thermal import read_temperatures
from robot_limits import limits
from robot_signals import (
    ARM_KD,
    ARM_KP,
    HAND_KD,
    HAND_KP,
    THERMAL_POLL_S,
    bounded_gravity,
    bounded_pose,
    bounded_targets,
    check_armable,
    check_control,
    check_pose_control,
    check_streams,
    fresh_panic,
    hand_bounds,
    sensed_state,
)
from robot_signals import State as State
from robot_signals import contact_kpa as contact_kpa
from robot_signals import finite_array as _array

# SDK right hand = thumb, index, middle. In the MJCF it is thumb, middle, index.
_HAND_ORDER = [0, 1, 2, 5, 6, 3, 4]  # self-inverse
# The SDK left hand already uses thumb, middle, index order. Physical
# travel per G1 Dex3-1 joint limits in lerobot-ext/robot/unitree_g1/g1_utils.py.
_LEFT_MIN = np.array([-1.047, -0.724, 0.0, -1.57, -1.74, -1.57, -1.74])
_LEFT_MAX = np.array([1.047, 0.920, 1.74, 0.0, 0.0, 0.0, 0.0])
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
    return fresh_panic(time() - stamp)


def _left_state(packet):
    hand = packet["data"]
    if packet["topic"] != "rt/dex3/left/state" or hand["side"] != "left":
        raise ValueError("Unexpected left Dex3 topic or side")
    motors = hand["motor_state"]
    if not isinstance(motors, list) or len(motors) != 7:
        raise ValueError("Expected seven left Dex3 joints")
    pairs = [[motor["q"], motor["dq"]] for motor in motors]
    if any(type(value) not in (float, int) for pair in pairs for value in pair):
        raise ValueError("Invalid left Dex3 joint reading")
    q, dq = _array(pairs, (7, 2)).T
    if np.any((q < _LEFT_MIN) | (q > _LEFT_MAX)):
        raise ValueError("Left Dex3 outside joint limits")
    return q, dq


def _state(messages, now, thermal, left=None):
    check_streams(((port, messages.get(port, (None,))[0]) for port in _INPUT_PORTS), now)
    body, hand, mode, panic = (messages[p][1] for p in _INPUT_PORTS)
    if not _fresh_panic(panic["t"]):
        raise RuntimeError("Stale panic status or Jetson clock offset")
    motors = body["motor_state"]
    right = hand["motor_state"]
    pads = hand.get("press_sensor_state")
    pressure = _array([pad["pressure"] for pad in pads], (9, 12)) if pads else None

    def joints(key, index):
        q = _array([m[key] for m in motors[:29]], (29,))
        fingers = _array([m[key] for m in right], (7,))
        left_fingers = left[index] if left is not None else np.zeros(7)
        return np.concatenate((q[:22], left_fingers, q[22:], fingers[_HAND_ORDER]))

    return sensed_state(
        now=now,
        q=joints("q", 0),
        dq=joints("dq", 1),
        mode=mode["robot_mode"],
        mode_machine=body["mode_machine"],
        panic=panic["panico"] is not False,
        gpio_ok=panic["gpio"] == "ok" and panic["botao_ok"] is True,
        reason=str(panic["motivo"]),
        rpy=_array(body["imu_state"]["rpy"], (3,)),
        averages=[m["temperature"] for m in motors[12:29]],
        thermal=thermal,
        pressure=pressure,
        hand_time=messages[6002][0],
    )


def _motor(q=0.0, kp=0.0, kd=0.0, tau=0.0, mode=0):
    return dict(mode=mode, q=float(q), dq=0.0, kp=kp, kd=kd, tau=float(tau))


def _body_command(start, arms, gravity):
    # The arm_sdk weight is slot 29. Do not acquire the legs or use rt/lowcmd.
    mc = [_motor() for _ in range(35)]
    mc[29]["q"] = 1.0
    for i, (kp, kd) in enumerate(((300, 3), (100, 4), (300, 3)), 12):
        mc[i] = _motor(start.q[i], kp, kd, mode=1)
    tau = bounded_gravity(gravity)
    for i in range(15, 29):
        if i == 20:
            mc[i] = _motor(start.q[i], mode=1)
            continue
        j = (i - 15) % 7
        mc[i] = _motor(arms[i - 15], ARM_KP[j], ARM_KD[j], tau[i - 15], mode=1)
    body = dict(mode_pr=1, mode_machine=start.mode_machine, motor_cmd=mc)
    return {"topic": "rt/arm_sdk", "data": body}


def _commands(start, arm, fingers, gravity):
    # The pickup stream always holds the measured left-arm pose.
    body = _body_command(start, np.concatenate((start.q[15:22], arm)), gravity)
    hand = [_motor(q, HAND_KP, HAND_KD, mode=16 | i) for i, q in enumerate(fingers[_HAND_ORDER])]
    return body, {
        "topic": "rt/dex3/right/cmd",
        "data": {"motor_cmd": hand},
    }


def _check_panel_idle(host):
    """Reject conflicting panel control. The panel never receives a motion request."""
    connection = http.client.HTTPConnection(host, 8095, timeout=limits.posture.preset_http_timeout_s)
    try:
        connection.request("GET", "/cintura.json")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Jetson panel returned HTTP {response.status}")
        payload = response.read(8193)
        if len(payload) > 8192:
            raise RuntimeError("Oversized Jetson response")
        data = json.loads(payload)
        if (not isinstance(data, dict) or type(data.get("rodando")) is not bool
                or not isinstance(data.get("estado"), str)):
            raise RuntimeError("Invalid Jetson pose status")
        if data["rodando"]:
            raise RuntimeError("A pose or waist routine is already running.")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise RuntimeError("Could not verify Jetson pose status") from exc
    finally:
        connection.close()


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
    """One trial. The pose and pickup owners use separate command sockets.

    The monitor owns its SUB and panic sockets, including the independent
    software watchdog. A lost network can still prevent a stop from reaching
    the bridge. Always have the physical emergency stop available.
    """

    def __init__(self, host, *, writable=False, poses=False, panic_only=False, bench=None):
        if (writable or poses) and panic_only:
            raise ValueError("A stop-only session cannot stream arm targets")
        self.host = host
        self.writable = writable
        self._can_pose = writable or poses
        self._can_stop = self._can_pose or panic_only
        self._panic_connected = False
        self._lock = Condition()
        self._closed = Event()
        self._stopped = Event()
        self._ack = Event()
        self._messages = {}
        # A validated receiver must be explicitly bound by the adapter. Hearing
        # both hands on port 6002 never authorizes additional commands.
        self._bench = bench
        self._bench_active = False
        self._left_sample = None
        self._fixed_target = None
        self._owner = None
        self._start = None
        self._pose_start = None
        self._pose_socket = self._pose_owner = None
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
        if self._start is not None or self._pose_start is not None:
            self._stopped.set()
        self._lock.notify_all()

    def _check(self):
        if self._closed.is_set() or self._fault:
            raise RuntimeError(self._fault or "Bridge closed")
        now = monotonic()
        left = self._bench_sample(now)[0] if self._bench_active else None
        state = _state(self._messages, now, self._thermal, left)
        if self._start is not None:
            check_control(state, self._start, self._arm, now - self._last, self._panic_connected)
            if self._fixed_target is not None:
                self._check_sequence(state, now)
        elif self._pose_start is not None:
            check_pose_control(
                state, self._pose_start, self._pose_target, now - self._last, self._panic_connected
            )
        return state

    def _left(self, now):
        if self._left_sample is None or not (
            0 <= now - self._left_sample[0] < limits.telemetry.hand_age_s
        ):
            raise RuntimeError("Missing, invalid or stale left Dex3 state on port 6002")
        return self._left_sample[1]

    def left_hand(self):
        """Return only independently fresh measured left-hand angles, even in observation mode."""
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Bridge closed")
            return self._left(monotonic())[0].copy()

    def _bench_sample(self, now):
        """The receiver validates the instrument payload and age without waiting for I/O."""
        if self._bench is None:
            raise RuntimeError("No physical instrument receiver configured")
        left = self._left(now)
        if self._start is not None:
            error = abs(left[0] - self._start.q[22:29])
            if np.max(error) > limits.motor.hand_tracking_rad:
                raise RuntimeError("Left Dex3 moved outside the stationary hold envelope")
        measurements = self._bench.read()
        try:
            validate_sensors(measurements)
        except ValueError as exc:
            raise RuntimeError(f"Invalid physical bench measurements. {exc}") from exc
        return left, measurements

    @property
    def bench_ready(self):
        """Advisory status only. The command path checks its own live evidence."""
        with self._lock:
            if self._closed.is_set() or self._fault or self._bench is None:
                return False
            try:
                now = monotonic()
                left, _ = self._bench_sample(now)
                _state(self._messages, now, self._thermal, left)
            except (KeyError, TypeError, ValueError, OverflowError, RuntimeError):
                return False
            return True

    def connect_bench(self):
        """Bind independent instruments and both hand streams before acquiring task control."""
        with self._lock:
            if not self.writable or self._bench is None or self._start is not None:
                raise RuntimeError("No authorized physical bench session")
            try:
                state = self._check()
                check_armable(state)
                (_, rates), _ = self._bench_sample(monotonic())
                if np.max(np.abs(rates)) > limits.posture.initial_finger_speed_rad_s:
                    raise RuntimeError("Wait for the left Dex3 to be stationary")
                self._bench_active = True
            except Exception as exc:
                self._trip(f"Physical bench unavailable: {exc}")
                raise RuntimeError(self._fault) from exc

    def instruments(self):
        with self._lock:
            if not self._bench_active or self._closed.is_set() or self._fault:
                raise RuntimeError(self._fault or "No active physical bench session")
            try:
                (angles, _), measurements = self._bench_sample(monotonic())
                return dict(measurements, left_rad=angles.tolist())
            except Exception as exc:
                self._trip(f"Physical instruments unavailable: {exc}")
                raise RuntimeError(self._fault) from exc

    def _check_sequence(self, state, now):
        targets = np.r_[self._start.q[15:22], self._arm]
        check_pose_control(state, self._start, targets, now - self._last, self._panic_connected)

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
            self._closed.wait(THERMAL_POLL_S)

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
                            if msg.get("topic") == "rt/dex3/left/state" or msg["data"]["side"] == "left":
                                try:
                                    sample = (monotonic(), _left_state(msg))
                                except (KeyError, TypeError, ValueError, OverflowError, RuntimeError):
                                    sample = None
                                with self._lock:
                                    self._left_sample = sample
                                    self._lock.notify_all()
                                continue  # Never renew the right-hand timestamp.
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
                        active = self._bench_active or self._start is not None or self._pose_start is not None
                        if active and not self._fault:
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
    def pose_active(self):
        """A posture stream requires supervision until pickup takes over or stop is confirmed."""
        with self._lock:
            return self._pose_start is not None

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
                now = monotonic()
                left = self._left(now) if self._bench_active else None
                return _state(self._messages, now, self._thermal, left)
            except Exception as exc:
                raise RuntimeError(f"Cannot read G1 telemetry: {exc}") from exc

    def read(self, timeout=0.0):
        deadline = monotonic() + timeout
        with self._lock:
            while True:
                try:
                    return self._check()
                except Exception as exc:
                    if self._start is not None or self._pose_start is not None:
                        self._trip(exc)
                    remaining = deadline - monotonic()
                    if self._fault or self._closed.is_set() or remaining <= 0:
                        raise RuntimeError(f"Cannot read G1 state: {exc}") from exc
                    self._lock.wait(remaining)

    def _check_pose_access(self):
        if not self._can_pose or self._start is not None or self._pose_start is not None:
            raise RuntimeError("Read-only or already controlling arms")
        if self._closed.is_set() or self._fault:
            raise RuntimeError(self._fault or "Bridge closed")

    def begin_pose(self):
        """Acquire both arms on the pose thread. Recheck feedback after all blocking I/O."""
        with self._lock:
            self._check_pose_access()
        sock = _socket(self.host, 6000, zmq.PUSH)
        try:
            if not sock.poll(int(1000 * limits.posture.preset_http_timeout_s), zmq.POLLOUT):
                raise RuntimeError("Bridge posture socket is not connected")
            _check_panel_idle(self.host)
            with self._lock:
                self._check_pose_access()
                state = self.read()
                check_armable(state)
                measured = np.concatenate((state.q[15:22], state.q[_ARM]))
                self._pose_target = bounded_pose(measured, measured, 0)
                check_pose_control(state, state, self._pose_target, 0, self._panic_connected)
                self._last = monotonic()
                self._pose_start = state
                self._pose_socket, self._pose_owner = sock, current_thread()
                return self.read()
        except BaseException:
            sock.close()
            raise

    def send_pose(self, arms, *, gravity):
        """One waist hold and two arm targets. Never address the fingers or legs."""
        with self._lock:
            if self._pose_owner is not current_thread():
                raise RuntimeError("No posture command stream on this thread")
            try:
                state = self._check()
                now = monotonic()
                target = bounded_pose(arms, self._pose_target, now - self._last)
                message = _body_command(self._pose_start, target, gravity)
                self._pose_socket.send_json(message, zmq.NOBLOCK, allow_nan=False)
                self._pose_target, self._last = target, now
                return state
            except Exception as exc:
                self._trip(f"G1 posture command rejected: {exc}")
                raise RuntimeError(self._fault) from exc

    def release_pose(self):
        """Close the pose thread's socket. The watchdog remains live through handoff."""
        with self._lock:
            if self._pose_socket is None:
                return
            if self._pose_owner is not current_thread():
                raise RuntimeError("Only the posture owner may release its socket")
            self._pose_socket.close()
            self._pose_socket = self._pose_owner = None

    def arm(self):
        """Accept an independently rearmed, stationary bridge. Send nothing."""
        with self._lock:
            if not self.writable or self._start is not None:
                raise RuntimeError("Read-only or already armed")
            if self._pose_socket is not None:
                raise RuntimeError("Posture control has not been released")
            if self._bench is not None and not self._bench_active:
                raise RuntimeError("Instrumented control requires a connected bench")
            state = self.read()
            check_armable(state)
            if self._bench_active:
                measured = np.r_[state.q[15:22], state.q[_ARM]]
                bounded_pose(measured, measured, 0)
            if not self._panic_connected or not all(s.poll(0, zmq.POLLOUT) for s in self._outputs):
                raise RuntimeError("Bridge command sockets are not connected")
            self._arm = state.q[_ARM].copy()
            self._hand = state.q[_HAND].copy()
            # Handing off a posture stream does not renew the command deadline.
            if self._pose_start is None:
                self._last = monotonic()
            self._start = state
            self._owner = current_thread()
            self._pose_start = None
            return self.read()

    def send(self, arm, hand, *, gravity=None):
        """Rate-limit one target. Call continuously at ~50 Hz after arm()."""
        return self._send(arm, hand, gravity)

    def send_sequence(self, target, *, gravity, handle=False):
        """Continue the acquired stream with the measured left side held fixed."""
        return self._send(None, None, gravity, target=target, handle=handle)

    def _send(self, arm, hand, gravity, *, target=None, handle=False):
        with self._lock:
            if self._start is None:
                raise RuntimeError("Arm the writable bridge before sending commands")
            try:
                if self._owner is not current_thread():
                    raise RuntimeError("Only the task owner thread may send targets")
                if target is None and self._fixed_target is not None:
                    raise RuntimeError("Cannot return to pickup control after sequence handoff")
                state = self._check()
                now = monotonic()
                if target is not None:
                    if not self._bench_active:
                        raise RuntimeError("No authorized physical bench session")
                    target = _array(target, (43,))
                    gravity = _array(gravity, (14,))
                    left = target[15:29]
                    if self._fixed_target is None:
                        # The planner captures the stationary pose before the servo
                        # acquires the arm. Only encoder drift can separate them.
                        if np.max(abs(left - self._start.q[15:29])) > limits.capture.upper_body_drift_rad:
                            raise RuntimeError("Left target differs from the measured starting pose")
                        if np.max(abs(state.q[22:29] - self._start.q[22:29])) > limits.capture.upper_body_drift_rad:
                            raise RuntimeError("Left hand moved before sequence handoff")
                        self._check_sequence(state, now)
                        self._fixed_target = left.copy()
                    elif not np.array_equal(left, self._fixed_target):
                        raise RuntimeError("Left arm and hand targets must remain fixed")
                    arm, hand = target[_ARM], target[_HAND]
                arm, hand = bounded_targets(
                    arm, hand, self._arm, self._hand, state.q[_HAND], now - self._last, handle=handle
                )
                messages = _commands(self._start, arm, hand, gravity)
                for sock, msg in zip(self._outputs, messages):
                    sock.send_json(msg, zmq.NOBLOCK, allow_nan=False)
                if target is not None:
                    # The same PUSH socket carries both hands. Never queue a
                    # retry if a partial delivery fails. Latch the trial instead.
                    fingers = [_motor(q, HAND_KP, HAND_KD, mode=16 | i)
                               for i, q in enumerate(self._start.q[22:29])]
                    self._outputs[1].send_json(
                        {"topic": "rt/dex3/left/cmd", "data": {"motor_cmd": fingers}},
                        zmq.NOBLOCK, allow_nan=False,
                    )
                self._arm, self._hand, self._last = arm, hand, now
                return state
            except Exception as exc:
                self._trip(f"G1 command rejected: {exc}")
                raise RuntimeError(self._fault) from exc

    def request_stop(self):
        """Immediately request the v3 latch, including during a posture move."""
        with self._lock:
            if not self._can_stop or self._closed.is_set():
                raise RuntimeError("No software stop channel. Use the physical stop.")
            self._trip("Operator stop requested")
            self._stopped.set()

    def stop(self):
        """Await a live latch for a servo trial or an explicit stop request.

        Keep the emergency channel alive until acknowledgement, without
        issuing a stop on an idle session's close.
        """
        with self._lock:
            self._trip("Stopped")
            if not self._stopped.is_set():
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
