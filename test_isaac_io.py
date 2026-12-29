"""Offline contract checks for the Isaac adapter. No Kit import or robot traffic."""

import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pytest

import cli_config
import isaac_io
import isaac_transport as wire
import robot_io
from isaac_worker import Commands
from robot_signals import CameraError
from simulators import device_label, supports_bench


def test_simulator_selection_is_local_and_independent(tmp_path):
    profile = tmp_path / "isaac.yaml"
    profile.write_text("simulator: isaacsim\nisaacsim:\n  camera-fps: 12\n")
    opts = cli_config.resolve(
        "coffee", cli_config.load(profile), ["--no-front-camera", "--physics-hz", "500"]
    )
    assert opts["isaacsim"]["camera-fps"] == 12
    assert opts["isaacsim"]["front-camera"] is False
    assert opts["isaacsim"]["physics-hz"] == 500
    assert supports_bench(opts) and device_label(opts) == "Isaac Sim"
    sim = robot_io.settings(opts, execute=True)
    base = robot_io.settings(cli_config.DEFAULTS, execute=True)
    assert robot_io.controller_settings(sim) == robot_io.controller_settings(base)
    assert sim._open_io != base._open_io
    assert not hasattr(base, "isaacsim")
    hardware = robot_io.settings(opts | {"real_robot": True, "list-stages": True}, execute=False)
    assert hardware.real and not hasattr(hardware, "isaacsim")
    assert not supports_bench(opts | {"real_robot": True})
    assert device_label(cli_config.DEFAULTS) == "MuJoCo"
    sim.isaacsim["robot-usd"] = str(tmp_path / "missing.usd")
    with pytest.raises(RuntimeError, match="Missing Isaac Sim asset"), robot_io.open_robot(sim):
        pytest.fail("Missing assets must never fall back to another device")


@pytest.mark.parametrize(
    "bad",
    [
        "physics-hz: 123",
        "physics-hz: 0",
        "camera-fps: false",
        "camera-fps: 55",
        "startup-timeout-s: -2",
        "objects-dir: 123",
    ],
)
def test_invalid_isaac_config(tmp_path, bad):
    profile = tmp_path / "bad.yaml"
    profile.write_text("isaacsim:\n  " + bad + "\n")
    with pytest.raises(ValueError, match="isaacsim"):
        cli_config.load(profile)


def test_rgbd_and_front_are_distinct():
    a, b = socket.socketpair()
    with a, b:
        camera = isaac_io.IsaacCamera(a)
        rgb = np.full((360, 640, 3), 81, np.uint8)
        front = 255 - rgb
        depth = np.full((360, 640), 0.53, dtype=np.float32)
        depth[0, 0] = np.inf
        wire.send_frame(b, rgb, depth, front, time.monotonic())
        end = time.monotonic() + 1
        while not camera.status()["ok"] and time.monotonic() < end:
            time.sleep(0.01)
        f = camera.latest()
        assert f.depth_png and f.sensor == "D435i" and camera.status()["has_front"]
        # The console rejects a differently sized frame during a view change.
        for image, source in ((f.rgb, rgb), (camera.front_rgb(), front)):
            assert image.shape == (480, 640, 3) and not image.flags.writeable
            assert not image[:60].any() and not image[-60:].any()
            np.testing.assert_array_equal(image[60:-60], source)
        b.shutdown(socket.SHUT_WR)
        camera._thread.join(1)
        with pytest.raises(CameraError):
            camera.latest()


def _sample(stamp=0.02, stopped=False):
    return dict(
        q=isaac_io.REST.tolist(),
        dq=[0] * 43,
        tau=[0] * 43,
        imu=[1, 0, 0, 0],
        stamp=time.monotonic(),
        time=stamp,
        pressure=np.full((9, 12), 101325.0).tolist(),
        bench=dict(mug_supported=True, seated=True),
        stopped=stopped,
        reason="stop" if stopped else "",
    )


@contextmanager
def channel(writable=True, *, preboiled=False):
    a, b = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with a, b:
        b.settimeout(1)
        body = isaac_io.IsaacBody(a, writable=writable, poses=False, preboiled=preboiled)
        wire.send(b, _sample())
        assert body.read(timeout=1).ready
        yield body, b


@pytest.mark.parametrize("boiled", [False, True])
def test_preboiled_bench_waits_for_new_worker_sample(boiled):
    with channel(preboiled=True) as (body, peer), ThreadPoolExecutor(1) as pool:
        motor = Commands(dict(watchdog=0.1, rest=isaac_io.REST.tolist(), writable=True))
        result = pool.submit(body.connect_bench)
        msg = wire.receive(peer)
        assert msg == {"connect_bench": True}
        motor.accept(msg, time.monotonic(), isaac_io.REST)
        assert motor.bench_requested and motor.stamp is None
        assert not result.done()
        sample = _sample(0.04)
        sample["bench_connected"] = True
        sample["bench"]["boiled"] = boiled
        wire.send(peer, sample)
        if not boiled:
            with pytest.raises(RuntimeError, match="prepare the simulated kettle"):
                result.result(timeout=1)
            return
        result.result(timeout=1)
        body.connect_bench()
        peer.settimeout(0.03)
        with pytest.raises(socket.timeout):
            wire.receive(peer)


def test_command_lease_and_positive_stop_ack():
    with channel() as (body, peer):
        assert not body.armed and body.stop_connected
        start = body.begin_pose()
        body.send_pose(start.q[isaac_io.ARMS], gravity=np.ones(14))
        cmd = wire.receive(peer)
        assert cmd["gravity"][5] == 0
        with pytest.raises(RuntimeError, match="exclusive"):
            body.arm()
        body.release_pose()
        body.arm()
        body.send(start.q[29:36], start.q[36:], gravity=np.zeros(14))
        np.testing.assert_allclose(wire.receive(peer)["q"], isaac_io.REST)
        body.connect_bench()
        assert body.instruments()["seated"]
        body.send_sequence(isaac_io.REST, gravity=np.zeros(14))
        np.testing.assert_allclose(wire.receive(peer)["q"], isaac_io.REST)
        body.request_stop()
        assert "stop" in wire.receive(peer)
        assert not body._ack.is_set()
        wire.send(peer, _sample(0.04, stopped=True))
        assert body.stop() and body.telemetry().panic
        with pytest.raises(RuntimeError):
            body.send_sequence(isaac_io.REST, gravity=np.zeros(14))
        peer.settimeout(0.03)
        with pytest.raises(socket.timeout):
            wire.receive(peer)


def test_observer_cannot_send_commands():
    with channel(False) as (body, peer):
        assert not body.stop()
        for denied in (body.begin_pose, body.arm, body.request_stop):
            with pytest.raises(RuntimeError):
                denied()
        assert not body.stop_connected


@pytest.mark.parametrize("hands", [None, 0, 1, 2])
def test_stop_preserves_uncommanded_joints(hands):
    rest = isaac_io.REST
    motor = Commands(dict(watchdog=0.1, rest=rest.tolist(), writable=True))
    measured = rest + 0.01
    expected = rest.copy()
    if hands is not None:
        motor.accept(dict(q=rest.tolist(), gravity=[0] * 14, stamp=1, hands=hands), 1, measured)
        expected[12] = measured[12]
        expected[isaac_io.ARMS] = measured[isaac_io.ARMS]
        if hands:
            expected[36:] = measured[36:]
        if hands == 2:
            expected[22:29] = measured[22:29]
    motor.accept({"stop": "operator"}, 1.01, measured)
    assert motor.reason == "operator"
    assert (motor.gravity is None) == (hands is None)
    np.testing.assert_array_equal(motor.target, expected)


def test_support_fingers_are_rate_limited_and_bad_targets_latch_stop():
    with channel() as (body, peer):
        body.connect_bench()
        body.arm()
        command = isaac_io.REST.copy()
        command[25] = -0.2
        body.send_sequence(command, gravity=None)
        assert -0.2 < wire.receive(peer)["q"][25] < 0
        command[25] = 0.2
        with pytest.raises(RuntimeError, match="outside joint range"):
            body.send_sequence(command, gravity=None)
        assert "stop" in wire.receive(peer)


def test_worker_watchdog_and_latch_are_independent_of_host():
    rest = isaac_io.REST
    cfg = dict(watchdog=0.1, rest=rest.tolist(), writable=True)
    msg = dict(q=rest.tolist(), gravity=[0] * 14, stamp=10.0)
    for writable, now in ((False, 10.0), (True, 10.2)):
        motor = Commands(cfg | dict(writable=writable))
        motor.accept(msg, now, rest)
        assert motor.reason
    motor = Commands(cfg)
    motor.accept(msg, 10.0, rest)
    assert motor.stamp == 10 and not motor.reason
    motor.accept({"stop": "operator"}, 10.01, rest)
    motor.accept(msg | dict(q=[0] * 43, stamp=10.02), 10.02, rest)
    assert motor.reason == "operator"
    np.testing.assert_allclose(motor.target, rest)
