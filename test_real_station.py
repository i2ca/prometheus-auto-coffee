"""Exercise operator state and CLI interlocks without network sockets or a robot."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

import real
import robot_io
from cli_config import DEFAULTS
from robot_io import PrometheusIO
from robot_signals import Frame
from station import Handler


def offline_camera():
    return SimpleNamespace(
        latest=lambda: Frame(np.zeros((480, 640, 3), np.uint8), time.time(), time.monotonic()),
        status=lambda: dict(ok=True),
    )


@pytest.fixture
def offline(tmp_path):
    args = robot_io.settings(DEFAULTS | {"real_robot": True, "list-stages": True}, execute=False)
    body = SimpleNamespace(armed=False, request_stop=lambda: None)
    app = real.Station(PrometheusIO(offline_camera(), body, args), args, tmp_path)
    cmd = SimpleNamespace(as_dict=lambda: {"op": "hold"})
    app.plan = SimpleNamespace(shadow=False, primitives=[cmd], height_samples=[])
    app.initial_table_offset_mm = 32.0
    app.info.update(primitives=[cmd.as_dict()], target={"table_offset_mm": 32.0})
    return app


@pytest.mark.parametrize(
    "path",
    ["/api/mode/gpt", "/api/coffee/1", "/api/simulate/1", "/api/simulate-gpt/1", "/api/scene"],
)
def test_no_legacy_shortcuts_or_mode_changes(offline, path):
    with pytest.raises(RuntimeError):
        offline.command(path)
    assert offline.jobs.empty()


def test_auth_requires_token_and_local_origin():
    request = SimpleNamespace(
        headers={"Host": "127.0.0.1:8091", "X-Station": "test"},
        server=SimpleNamespace(server_port=8091, token="test"),
    )
    assert Handler.authorized(request)
    for headers in (
        {"Host": "untrusted.example"},
        {"Origin": "https://untrusted.example"},
        {"X-Station": "other"},
    ):
        bad = SimpleNamespace(server=request.server, headers={**request.headers, **headers})
        assert not Handler.authorized(bad)


def test_operator_lease_and_stop(offline):
    offline.execute = True
    offline.expires = real.time.monotonic() + 1
    offline.info.update(phase="ready", challenge="trial")
    with pytest.raises(RuntimeError):
        offline.command("/api/start", "stale")
    offline.command("/api/start", "trial")
    offline.command("/api/heartbeat", "trial")
    offline.guard()
    offline.lease_until = 0
    with pytest.raises(RuntimeError):
        offline.command("/api/heartbeat", "trial")
    with pytest.raises(RuntimeError):
        offline.guard()
    offline.command("/api/stop")
    assert offline.info["challenge"] is None
    with pytest.raises(RuntimeError):
        offline.command("/api/start", "trial")


def test_stop_while_start_pending(offline):
    offline.execute = True
    offline.expires = real.time.monotonic() + 1
    offline.info.update(phase="ready", challenge="trial")
    offline.bridge = SimpleNamespace(armed=False, request_stop=lambda: None)
    offline.command("/api/start", "trial")
    offline.command("/api/stop")
    offline.process()
    assert offline.info["phase"] == "stopped" and offline.finished
    with pytest.raises(RuntimeError):
        offline.command("/api/locate")
    offline.command("/api/heartbeat", "trial")  # late packet cannot renew a stopped trial
    assert offline.lease_until == 0


def test_click_without_heartbeat_never_arms(offline, monkeypatch):
    offline.execute = True
    offline.expires = real.time.monotonic() + 1
    offline.info.update(phase="ready", challenge="trial")
    offline.bridge = SimpleNamespace(armed=False, request_stop=lambda: None)
    monkeypatch.setattr(offline, "recheck", lambda: pytest.fail("Motion started on click"))
    offline.command("/api/start", "trial")
    offline.process()
    assert offline.info["phase"] == "stopped"
    assert "heartbeat not confirmed" in offline.info["message"]


def test_shadow_without_calibration_keeps_pixel_preview(tmp_path, monkeypatch):
    def offline_detection(frame, kind, out, *, cancelled):
        assert not cancelled.is_set()
        assert frame.shape == (480, 640, 3) and kind == "mug"
        return np.array([250, 300]), 0.97

    monkeypatch.setattr(real.head_vision, "locate_gpt", offline_detection)

    def no_state():
        raise RuntimeError("no telemetry")

    bridge = SimpleNamespace(read=no_state, telemetry=no_state)
    args = robot_io.settings(DEFAULTS | {"real_robot": True, "list-stages": True}, execute=False)
    app = real.Station(PrometheusIO(offline_camera(), bridge, args), args, tmp_path)
    app.command("/api/locate")
    app.process()
    s = app.snapshot()
    assert not s["challenge"] and not s["bridge"]["ready"]
    assert s["target"] == {"uv": [250, 300], "confidence": 0.97}
    assert s["phase"] == "preview"
    assert "Image coordinates only" in s["message"]
    json.dumps(s, allow_nan=False)


@pytest.mark.parametrize("path", ["/api/coffee.jpg", "/api/replay/1", "/api/replay/5"])
def test_live_console_has_no_archive_or_simulation_endpoints(path):
    replies = []
    request = SimpleNamespace(
        path=path, authorized=lambda: True, reply=lambda code, body: replies.append(code)
    )
    Handler.do_GET(request)
    assert replies == [404]


def test_stop_discards_queued_localization(offline, monkeypatch):
    monkeypatch.setattr(offline, "locate", lambda: pytest.fail("Cancelled image transfer"))
    offline.command("/api/locate")
    offline.cancelled.set()
    offline.process()
    assert offline.jobs.empty()


@pytest.mark.parametrize("failure", ["lost_heartbeat", "lost_contact", "operator_stop"])
def test_hold_faults_retire_the_original_lease(offline, monkeypatch, failure):
    """A pending verification never suspends the command watchdog or permits restart."""
    from threading import Event, current_thread
    from unittest.mock import Mock

    offline.execute = True
    offline.expires = time.monotonic() + 5
    offline.info.update(phase="ready", challenge="trial")
    offline.bridge = SimpleNamespace(armed=False, request_stop=Mock(), stop=Mock(return_value=True))
    monkeypatch.setattr(offline, "recheck", lambda: None)
    release = Event()
    running = Event()
    owner = []

    def lift(plan, bridge, guard, report, **options):
        owner.append(current_thread())
        bridge.armed = True
        return "baseline"

    def hold(plan, bridge, guard, report, baseline):
        assert baseline == "baseline" and owner == [current_thread()]
        report(contact_kpa=[3.0, 3.0])
        running.set()
        assert release.wait(3)
        guard()
        if failure == "lost_contact":
            raise RuntimeError("Opposing finger contact lost")
        pytest.fail("Command attempted after cancellation or heartbeat expiry")

    monkeypatch.setattr(real, "run_trial", lift)
    monkeypatch.setattr(real, "maintain_target", hold)
    offline.command("/api/start", "trial")
    offline.command("/api/heartbeat", "trial")
    try:
        offline.process()
        assert running.wait(1) and offline.info["holding"]
        assert offline.servo.is_alive()
        offline.bridge.request_stop.assert_not_called()
        offline.bridge.stop.assert_not_called()
        offline.event("verifying", "Verify grip")
        offline.command("/api/heartbeat", "trial")
        with pytest.raises(RuntimeError):
            offline.command("/api/heartbeat", "forged")
        with pytest.raises(RuntimeError):
            offline.command("/api/start", "trial")
        if failure == "lost_heartbeat":
            offline.lease_until = 0
            with pytest.raises(RuntimeError):
                offline.command("/api/heartbeat", "trial")
        if failure == "operator_stop":
            offline.command("/api/stop")
        release.set()
        offline.servo.join(timeout=2)
        assert not offline.servo.is_alive()
        if failure == "lost_heartbeat":
            assert "heartbeat lost" in offline.servo_fault
        elif failure == "lost_contact":
            assert "contact lost" in offline.servo_fault
        else:
            assert offline.servo_fault is None
    finally:
        release.set()
        offline.close_motion()
    offline.bridge.request_stop.assert_called_once()
    assert offline.confirm_latch()
    assert not offline.info["holding"] and not offline.info["challenge"]
    offline.command("/api/heartbeat", "trial")
    assert not offline.lease_until
