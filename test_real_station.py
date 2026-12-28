"""Exercise operator state and CLI interlocks without network sockets or a robot."""

import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import real
from station import Handler


@pytest.fixture
def offline(tmp_path):
    args = real.parse(["--dashboard-demo"])
    return real.Station(real.RecordedHead(), None, args, tmp_path)


def test_demo_no_live_actions(offline, monkeypatch):
    monkeypatch.setattr(real.head_vision, "request", lambda *a, **k: pytest.fail("GPT request"))
    offline.command("/api/locate")
    offline.process()
    snapshot = offline.snapshot()
    assert snapshot["mode"] == "demo" and snapshot["phase"] == "preview"
    assert snapshot["target"]["uv"] == [471, 235]
    assert offline.camera.latest().rgb.shape == (480, 640, 3)
    assert not snapshot["bridge"]["ready"]
    with pytest.raises(RuntimeError):
        offline.command("/api/start", "guess")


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
    offline.command("/api/hold", "trial")
    offline.guard()
    offline.held_until = 0
    with pytest.raises(RuntimeError):
        offline.command("/api/hold", "trial")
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
    offline.bridge = SimpleNamespace(armed=False)
    offline.command("/api/start", "trial")
    offline.command("/api/stop")
    offline.process()
    assert offline.info["phase"] == "stopped" and offline.finished
    with pytest.raises(RuntimeError):
        offline.command("/api/locate")
    offline.command("/api/hold", "trial")  # late packet cannot renew a stopped trial
    assert offline.held_until == 0


def test_click_without_hold_never_arms(offline, monkeypatch):
    offline.execute = True
    offline.expires = real.time.monotonic() + 1
    offline.info.update(phase="ready", challenge="trial")
    offline.bridge = SimpleNamespace(armed=False)
    monkeypatch.setattr(offline, "recheck", lambda: pytest.fail("Motion started on click"))
    offline.command("/api/start", "trial")
    offline.process()
    assert offline.info["phase"] == "stopped"
    assert "hold not confirmed" in offline.info["message"]


def test_shadow_without_calibration_keeps_pixel_preview(tmp_path, monkeypatch):
    def offline_detection(frame, kind, out):
        assert frame.shape == (480, 640, 3) and kind == "mug"
        return np.array([250, 300]), 0.97

    monkeypatch.setattr(real.head_vision, "locate_gpt", offline_detection)

    def no_state():
        raise RuntimeError("no telemetry")

    bridge = SimpleNamespace(read=no_state, telemetry=no_state)
    app = real.Station(real.RecordedHead(), bridge, real.parse(["--real"]), tmp_path)
    app.command("/api/locate")
    app.process()
    s = app.snapshot()
    assert not s["challenge"] and not s["bridge"]["ready"]
    assert s["target"] == {"uv": [250, 300], "confidence": 0.97}
    assert s["phase"] == "preview"
    assert "Image coordinates only" in s["message"]
    json.dumps(s, allow_nan=False)


@pytest.mark.parametrize(
    "args",
    [
        ["--real", "--execute"],
        ["--real", "--stages", "1,2"],
        ["--real", "--through", "5"],
        ["--real", "--robot-host", "0.0.0.0"],
        ["--dashboard-demo", "--execute"],
        ["--real", "--dashboard-demo"],
        ["--real", "--wait-for-human"],
    ],
)
def test_invalid_flags(args):
    with pytest.raises(SystemExit):
        real.parse(args)


def test_launcher_real_mode_is_opt_in():
    def invoke(*args):
        return subprocess.check_output(["./prometheus", "head", *args, "--list-stages"], text=True)

    assert "MuJoCo" in invoke("--stages", "1")
    assert "motion disabled" in invoke("--real", "--stages", "1")
    assert "motion disabled" in subprocess.check_output(
        ["./prometheus", "gpt", "--real", "--stages", "1", "--list-stages"], text=True
    )
    assert "Offline replay" in invoke("--dashboard-demo")
