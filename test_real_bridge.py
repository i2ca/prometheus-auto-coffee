"""Exercise the G1 v3 transport against in-process mock sockets. No TCP connections."""

from threading import Event, Thread
from time import monotonic, sleep, time
from uuid import uuid4

import numpy as np
import pytest
import zmq

import real_bridge as rb
import real_thermal as thermal


class Robot:
    """A v3-shaped publisher and command recorder with a latching stop."""

    def __init__(self):
        self.status = dict(panico=False, motivo="", gpio="ok", botao_ok=True)
        self.mode = "loco"
        self.hand = dict(
            side="right",
            motor_state=[dict(q=v, dq=0) for v in (0, 0.1, 0, 0.03, 0.04, 0.05, 0.06)],
            press_sensor_state=[dict(pressure=[100000] * 12) for _ in range(9)],
        )
        self.body = dict(
            mode_machine=5,
            motor_state=[dict(q=i * 0.001, dq=0.0, temperature=35) for i in range(35)],
            imu_state=dict(rpy=[0.0, 0.0, 0.0]),
        )
        self.silent = set()
        self.delay = 0
        self.commands = {6000: [], 6003: [], 6006: []}
        self.done = Event()

    def run(self):
        sockets = {}
        try:
            for port in (6000, 6001, 6002, 6003, 6004, 6006, 6007):
                kind = zmq.PULL if port in self.commands else zmq.PUB
                sock = zmq.Context.instance().socket(kind)
                sock.bind(rb._endpoint("mock", port))
                sockets[port] = sock
            while not self.done.wait(0.005):
                for port, commands in self.commands.items():
                    while sockets[port].poll(0, zmq.POLLIN):
                        cmd = sockets[port].recv_json()
                        commands.append(cmd)
                        if port == 6006 and cmd == {"panico": True}:
                            self.status["panico"] = True
                # The left hand shares 6002 and must not refresh the right hand.
                sockets[6002].send_json({"topic": "rt/dex3/left/state", "data": {"side": "left"}})
                for port, msg in (
                    (6001, dict(topic="rt/lowstate", data=self.body)),
                    (6002, dict(topic="rt/dex3/right/state", data=self.hand)),
                    (6004, dict(robot_mode=self.mode)),
                    (6007, dict(**self.status, t=time() - self.delay)),
                ):
                    if port not in self.silent:
                        sockets[port].send_json(msg)
        finally:
            for sock in sockets.values():
                sock.close(0)


@pytest.fixture
def robot(monkeypatch):
    prefix = f"inproc://{uuid4()}"
    monkeypatch.setattr(rb, "_endpoint", lambda host, port: f"{prefix}-{port}")
    robot = Robot()
    robot.thermal = rb.Temperatures(np.full((17, 2), 35.0), monotonic() + 60)
    monkeypatch.setattr(rb, "read_temperatures", lambda host: robot.thermal)
    worker = Thread(target=robot.run, daemon=True)
    worker.start()
    try:
        yield robot
    finally:
        robot.done.set()
        worker.join(1)


def test_read_only_state(robot):
    with rb.Bridge("mock") as b:
        state = b.read(1)
        assert not b.armed and b.telemetry().ready
        assert state.ready and state.mode_machine == 5 and state.temperature == 35
        np.testing.assert_allclose(state.q[29:36], np.arange(22, 29) * 0.001)
        np.testing.assert_allclose(state.q[36:], [0, 0.1, 0, 0.05, 0.06, 0.03, 0.04])
        assert state.pressure.shape == (9, 12)
        assert np.all(state.dq == 0)
        with pytest.raises(RuntimeError, match="Read-only"):
            b.arm()
        with pytest.raises(RuntimeError, match="writable"):
            b.send(np.zeros(7), np.zeros(7))
    assert not any(robot.commands.values())


def test_right_arm_packet_and_stop(robot):
    with rb.Bridge("mock", writable=True) as b:
        b.read(1)
        initial = b.arm()
        assert b.armed
        sleep(0.02)
        target = initial.q[36:].copy()
        target[3:] += [0.001, 0.002, 0.003, 0.004]
        b.send(np.ones(7), target, gravity=np.full(14, 20.0))
        assert b.stop()
        assert b.telemetry().panic
        with pytest.raises(RuntimeError, match="Stopped"):
            b.read()
        with pytest.raises(RuntimeError, match="Stopped"):
            b.send(np.zeros(7), np.zeros(7))
        with pytest.raises(RuntimeError):
            b.arm()
    assert robot.commands[6006] and all(m == {"panico": True} for m in robot.commands[6006])
    (body,) = robot.commands[6000]
    assert body["topic"] == "rt/arm_sdk"
    assert body["data"]["mode_machine"] == 5 and body["data"]["mode_pr"] == 1
    mc = body["data"]["motor_cmd"]
    assert len(mc) == 35 and mc[29]["q"] == 1
    assert all(m["mode"] == 0 for m in mc[:12] + mc[29:])
    assert [m["q"] for m in mc[12:15]] == initial.q[12:15].tolist()
    assert [m["q"] for m in mc[15:22]] == initial.q[15:22].tolist()
    assert all(mc[i]["mode"] == 1 and mc[i]["kp"] > 0 for i in (15, 16, 17, 18, 19, 21))
    assert mc[20]["kp"] == mc[20]["kd"] == mc[20]["tau"] == 0
    assert mc[22]["tau"] == 10 and mc[26]["tau"] == 3
    delta = np.array([m["q"] for m in mc[22:29]]) - initial.q[29:36]
    assert np.all(delta > 0) and np.max(delta) <= rb.ARM_SPEED * 0.05 + 1e-9
    (hand,) = robot.commands[6003]
    assert hand["topic"] == "rt/dex3/right/cmd"
    fingers = hand["data"]["motor_cmd"]
    assert [m["mode"] for m in fingers] == list(range(16, 23))
    np.testing.assert_allclose([m["q"] for m in fingers], target[[0, 1, 2, 5, 6, 3, 4]])


@pytest.mark.parametrize("issue", ["debug", "gpio", "panic", "hot", "moving"])
def test_refuse_arming_without_sending(robot, issue):
    if issue == "debug":
        robot.mode = "debug"
    elif issue == "gpio":
        robot.status.update(gpio="desativado")
    elif issue == "panic":
        robot.status.update(panico=True)
    elif issue == "hot":
        robot.body["motor_state"][12]["temperature"] = 70
    elif issue == "moving":
        robot.body["motor_state"][28]["dq"] = 0.4
    with rb.Bridge("mock", writable=True) as b:
        b.read(1)
        with pytest.raises(RuntimeError, match="stationary"):
            b.arm()
        assert not b.armed
    assert not any(robot.commands.values())


@pytest.mark.parametrize("issue", [6001, 6002, 6004, 6007, "stale", "nan"])
def test_reject_missing_or_invalid_inputs(robot, issue):
    if issue == "stale":
        robot.delay = 1.0
    elif issue == "nan":
        robot.body["motor_state"][15]["q"] = float("nan")
    else:
        robot.silent.add(issue)
    with rb.Bridge("mock", writable=True) as b, pytest.raises(RuntimeError):
        b.read(0.05)
    assert not any(robot.commands.values())


@pytest.mark.parametrize("issue", ["hand", "arm", "torque"])
def test_fault_latches_before_any_motion(robot, issue):
    with rb.Bridge("mock", writable=True) as b:
        b.read(1)
        b.arm()
        arm, hand, tau = np.zeros(7), np.zeros(7), np.zeros(14)
        if issue == "arm":
            arm[2] = 10
        elif issue == "hand":
            hand[6] = 1.65
        else:
            tau[2] = float("inf")
        with pytest.raises(RuntimeError, match="rejected"):
            b.send(arm, hand, gravity=tau)
        assert b.stop()
    assert not robot.commands[6000] and not robot.commands[6003]


@pytest.mark.parametrize("issue", ["stalled", "mode", "tracking", "stale hand"])
def test_watchdog_and_live_interlocks(robot, issue):
    with rb.Bridge("mock", writable=True) as b:
        b.read(1)
        state = b.arm()
        if issue == "mode":
            robot.mode = "debug"
        if issue == "tracking":
            robot.body["motor_state"][26]["q"] += 0.3
        if issue == "stale hand":
            robot.silent.add(6002)
        deadline = monotonic() + 1
        while not robot.commands[6006] and monotonic() < deadline:
            if issue == "stale hand":
                try:
                    b.send(state.q[29:36], state.q[36:])
                except RuntimeError:
                    break
            sleep(0.015)
        # The receiver must stop an unresponsive caller independently.
        if issue == "stalled":
            assert robot.commands[6006]
        with pytest.raises(RuntimeError, match="watchdog|interlock|tracking|6002"):
            b.read()
        assert b.armed
        assert b.stop()


def test_dashboard_keeps_freshness_checks_after_stop(robot):
    with rb.Bridge("mock", writable=True) as b:
        b.read(1)
        b.arm()
        assert b.stop() and b.telemetry().panic
        robot.silent.add(6002)
        sleep(0.25)
        with pytest.raises(RuntimeError, match="6002"):
            b.telemetry()
    with pytest.raises(RuntimeError, match="closed"):
        b.telemetry()


def test_pressure_deltas_only_on_real_channels():
    ref = np.full((9, 12), 100000)
    ref[:, 3:] = 30000
    now = ref.copy()
    now[1, :3] += [500, 1000, -2000]
    now[3, 0] += 600
    now[:, 3:] = 500000
    np.testing.assert_allclose(rb.contact_kpa(ref, now), [0, 1.5, 0, 0.6, 0, 0, 0, 0, 0])
    with pytest.raises(RuntimeError):
        rb.contact_kpa(ref, None)
    with pytest.raises(RuntimeError, match="pressure channels"):
        rb.contact_kpa(ref, np.full((9, 12), 30000))


@pytest.mark.parametrize("pair, blocked", [
    ([58, 89], ""),
    ([60, 68], ""),
    ([65, 82], ""),
    ([74, 89], ""),
    ([75, 82], "casing"),
    ([51, 90], "winding"),
    ([76, 85], "casing"),
])
def test_motor_channel_limits(robot, pair, blocked):
    robot.thermal.pairs[10] = pair
    robot.body["motor_state"][22]["temperature"] = sum(pair) / 2
    with rb.Bridge("mock", writable=True) as bridge:
        state = bridge.read(1)
        assert state.ready == (not blocked)
        if blocked:
            assert blocked in state.thermal_block and "22" in state.thermal_block
            with pytest.raises(RuntimeError):
                bridge.arm()
    assert not any(robot.commands.values())


def test_missing_temperatures_keep_observation_only(robot):
    robot.thermal = None
    with rb.Bridge("mock", writable=True) as bridge:
        state = bridge.read(1)
        assert not state.ready and state.temperature == 35
        with pytest.raises(RuntimeError):
            bridge.arm()
    assert not any(robot.commands.values())


def test_stale_thermal_sample_trips_armed_watchdog(robot):
    with rb.Bridge("mock", writable=True) as bridge:
        bridge.read(1)
        bridge.arm()
        with bridge._lock:
            bridge._thermal = rb.Temperatures(robot.thermal.pairs, monotonic() - 1)
        with pytest.raises(RuntimeError, match="Stale motor temperatures"):
            bridge.read()
        assert bridge.stop()
    assert not robot.commands[6000] and not robot.commands[6003]


def test_panel_temperature_validation():
    data = dict(agora=time(), fontes=dict(low=0.01), corpo=dict(juntas=[
        dict(i=i, temp=[37, 42], erro=0) for i in range(29)
    ]))
    result = thermal.parse_temperatures(data)
    assert result.pairs.shape == (17, 2)
    assert result.block(np.full(17, 39.5), monotonic()) == ""
    assert result.block(np.full(17, 54), monotonic())
    for pair in ([], [35], [None, 40], [40, False], [30, float("nan")], [41, 0]):
        data["corpo"]["juntas"][27]["temp"] = pair
        with pytest.raises(ValueError):
            thermal.parse_temperatures(data)
    data["corpo"]["juntas"][27]["temp"] = [37, 42]
    for age in (None, -1, 1, float("nan")):
        data["fontes"]["low"] = age
        with pytest.raises(ValueError):
            thermal.parse_temperatures(data)


def test_diagnostic_panel_uses_only_bounded_read(monkeypatch):
    import json
    from unittest.mock import Mock

    panel = Mock()
    monkeypatch.setattr(thermal.http.client, "HTTPConnection", panel)
    reply = panel.return_value.getresponse.return_value
    reply.status = 200
    reply.read.return_value = json.dumps(dict(agora=time(), fontes=dict(low=0), corpo=dict(
        juntas=[dict(i=i, temp=[39, 54], erro=0) for i in range(29)]))).encode()
    sample = thermal.read_temperatures("127.0.0.1")
    assert sample.pairs[0].tolist() == [39, 54]
    panel.assert_called_once_with("127.0.0.1", 8095, timeout=0.5)
    panel.return_value.request.assert_called_once_with("GET", "/estado.json")
    reply.read.assert_called_once_with(thermal.MAX_BYTES + 1)
    panel.return_value.close.assert_called_once()


@pytest.mark.parametrize("writable", [False, True])
def test_close_waits_for_explicit_stop_before_arm_stream(robot, writable):
    with rb.Bridge("mock", writable=writable, panic_only=not writable) as bridge:
        bridge.read(1)
        assert not bridge.armed
        bridge.request_stop()
    # Immediate context exit must leave the independent monitor enough time
    # to send the request and observe its positive, fresh acknowledgement.
    assert bridge._ack.is_set() and robot.status["panico"]
    assert robot.commands[6006] and not robot.commands[6000] and not robot.commands[6003]


def test_preset_session_close_sends_nothing_without_a_request(robot):
    with rb.Bridge("mock", panic_only=True) as bridge:
        bridge.read(1)
    assert not bridge._ack.is_set()
    assert not any(robot.commands.values())


@pytest.fixture
def panel(monkeypatch):
    """The Jetson panel only reports whether another controller is busy."""
    from unittest.mock import Mock

    connection = Mock()
    monkeypatch.setattr(rb.http.client, "HTTPConnection", connection)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"rodando":false,"estado":"parada"}'
    return connection


@pytest.mark.parametrize("panic_only", [False, True])
def test_read_only_and_stop_only_cannot_acquire_arms(robot, panel, panic_only):
    with rb.Bridge("mock", panic_only=panic_only) as bridge:
        bridge.read(1)
        with pytest.raises(RuntimeError, match="Read-only"):
            bridge.begin_pose()
        assert not bridge.pose_active and not bridge.armed
    panel.assert_not_called()
    assert not any(robot.commands.values())


@pytest.mark.parametrize("reply", [
    b'{"rodando":true,"estado":"girando"}',
    b'{"rodando":0,"estado":"parada"}',
    b'{"rodando":false}',
    b"not json",
    b" " * 8193,
    TimeoutError(),
    500,
])
def test_pose_requires_fresh_unambiguous_idle_panel(robot, panel, reply):
    response = panel.return_value.getresponse.return_value
    if isinstance(reply, bytes):
        response.read.return_value = reply
    elif isinstance(reply, Exception):
        response.read.side_effect = reply
    else:
        response.status = reply
    with rb.Bridge("mock", poses=True) as bridge:
        bridge.read(1)
        with pytest.raises(RuntimeError):
            bridge.begin_pose()
        assert not bridge.pose_active and not bridge.armed
    assert not any(robot.commands.values())
    panel.return_value.request.assert_called_once_with("GET", "/cintura.json")
    panel.return_value.close.assert_called_once()


def test_stop_during_panel_read_prevents_acquisition(robot, panel):
    with rb.Bridge("mock", poses=True) as bridge:
        bridge.read(1)
        panel.return_value.request.side_effect = lambda *_: bridge.request_stop()
        with pytest.raises(RuntimeError, match="stop requested"):
            bridge.begin_pose()
        assert bridge.stop() and not bridge.pose_active
    assert not robot.commands[6000] and not robot.commands[6003]


def test_pose_uses_only_arm_sdk_and_keeps_wrist_passive(robot, panel):
    with rb.Bridge("mock", poses=True) as bridge:
        bridge.read(1)
        initial = bridge.begin_pose()
        assert bridge.pose_active and not bridge.armed and not bridge.writable
        sleep(0.02)
        targets = np.r_[initial.q[15:22], initial.q[29:36]] + 0.1
        try:
            bridge.send_pose(targets, gravity=np.full(14, -20.0))
            with pytest.raises(RuntimeError, match="writable"):
                bridge.send(np.zeros(7), np.zeros(7))
        finally:
            bridge.release_pose()
        with pytest.raises(RuntimeError, match="Read-only"):
            bridge.arm()
        assert bridge.stop()
    panel.return_value.request.assert_called_once_with("GET", "/cintura.json")
    assert not robot.commands[6003]
    (message,) = robot.commands[6000]
    assert message["topic"] == "rt/arm_sdk"
    mc = message["data"]["motor_cmd"]
    assert mc[29]["q"] == 1.0 and all(m["mode"] == 0 for m in mc[:12] + mc[29:])
    assert [m["q"] for m in mc[12:15]] == initial.q[12:15].tolist()
    assert mc[20]["q"] == initial.q[20] and mc[20]["kp"] == mc[20]["kd"] == mc[20]["tau"] == 0
    for i in set(range(15, 29)) - {20}:
        j = (i - 15) % 7
        assert mc[i]["mode"] == 1 and mc[i]["tau"] == -rb.limits.motor.gravity_nm[j]
        assert mc[i]["kp"] == rb.ARM_KP[j] and mc[i]["kd"] == rb.ARM_KD[j]
        delta = mc[i]["q"] - initial.q[i if i < 22 else i + 7]
        assert 0 < delta <= rb.ARM_SPEED * rb.limits.motor.max_step_s + 1e-9


def test_posture_and_pickup_are_exclusive_across_threads(robot, panel):
    from concurrent.futures import ThreadPoolExecutor

    with rb.Bridge("mock", writable=True) as bridge, ThreadPoolExecutor(max_workers=1) as owner:
        bridge.read(1)
        state = owner.submit(bridge.begin_pose).result()
        targets = np.r_[state.q[15:22], state.q[29:36]]
        try:
            with pytest.raises(RuntimeError, match="released"):
                bridge.arm()
            with pytest.raises(RuntimeError, match="owner"):
                bridge.release_pose()
            with pytest.raises(RuntimeError, match="thread"):
                bridge.send_pose(targets, gravity=np.zeros(14))
            owner.submit(bridge.send_pose, targets, gravity=np.zeros(14)).result()
        finally:
            owner.submit(bridge.release_pose).result()
        assert bridge.pose_active and not bridge.armed
        last = bridge._last
        state = bridge.arm()
        assert not bridge.pose_active and bridge.armed
        assert bridge._last == last
        bridge.send(state.q[29:36], state.q[36:])
        with pytest.raises(RuntimeError):
            bridge.begin_pose()
        assert bridge.stop()
    assert len(robot.commands[6000]) == 2
    assert len(robot.commands[6003]) == 1


@pytest.mark.parametrize(("fault", "reason"), [
    ("released", "watchdog"),
    ("left", "Left arm tracking"),
    ("right", "Right arm tracking"),
    ("passive", "Passive left wrist"),
    ("base", "Base or waist"),
    ("leg", "Base or waist"),
    ("waist", "Base or waist"),
    ("mode", "interlock"),
    ("overheat", "interlock"),
    ("invalid", "outside arm joint limits"),
    ("torque", "finite"),
])
def test_posture_interlocks_latch_and_prevent_handoff(robot, panel, fault, reason):
    with rb.Bridge("mock", writable=True) as bridge:
        bridge.read(1)
        bridge.begin_pose()
        try:
            if fault == "released":
                bridge.release_pose()  # expiry between the owner's release and the pickup
            elif fault == "mode":
                robot.mode = "debug"
            elif fault == "base":
                robot.body["imu_state"]["rpy"][0] = 0.1
            elif fault == "overheat":
                robot.body["motor_state"][15]["temperature"] = 95
            elif fault in ("invalid", "torque"):
                target, tau = np.zeros(14), np.zeros(14)
                if fault == "invalid":
                    target[1] = -2.0
                else:
                    tau[10] = float("inf")
                with pytest.raises(RuntimeError, match="rejected"):
                    bridge.send_pose(target, gravity=tau)
            else:
                joint = {"left": 15, "right": 26, "waist": 12, "leg": 5, "passive": 20}[fault]
                robot.body["motor_state"][joint]["q"] += 0.4
            assert bridge._ack.wait(1) and bridge.telemetry().panic
            assert reason in bridge._fault
            with pytest.raises(RuntimeError):
                bridge.send_pose(np.zeros(14), gravity=np.zeros(14))
        finally:
            bridge.release_pose()
        with pytest.raises(RuntimeError):
            bridge.arm()
        with pytest.raises(RuntimeError):
            bridge.begin_pose()
    assert robot.commands[6006] and not robot.commands[6000] and not robot.commands[6003]


def test_bilateral_profile_mirrors_shoulders_and_preserves_passive_target():
    from robot_limits import session_limits

    with session_limits({"motor": {"arm_speed_rad_s": 0.08, "max_step_s": 0.03}}):
        targets = np.zeros(14)
        targets[[1, 5, 8]] = [+2.0, 0.7, -2.0]
        limited = rb.bounded_pose(targets, np.zeros(14), 0.1)
        np.testing.assert_allclose(limited[[1, 5, 8]], [0.0024, 0, -0.0024])
        assert targets[5] == 0.7
        for joint, value in ((1, -2.0), (8, 2.0), (3, -1.1), (10, -1.1), (5, float("nan"))):
            bad = targets.copy()
            bad[joint] = value
            with pytest.raises(RuntimeError):
                rb.bounded_pose(bad, np.zeros(14), 0.01)
