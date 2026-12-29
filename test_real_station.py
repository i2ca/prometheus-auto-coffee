"""Exercise operator state and CLI interlocks without network sockets or a robot."""

import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import real
import real_config
from robot_io import PrometheusIO
from station import Handler


@pytest.fixture
def offline(tmp_path):
    args = real.parse(["--dashboard-demo"])
    return real.Station(None, args, tmp_path)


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
    def offline_detection(frame, kind, out):
        assert frame.shape == (480, 640, 3) and kind == "mug"
        return np.array([250, 300]), 0.97

    monkeypatch.setattr(real.head_vision, "locate_gpt", offline_detection)

    def no_state():
        raise RuntimeError("no telemetry")

    bridge = SimpleNamespace(read=no_state, telemetry=no_state)
    args = real.parse(["--real"])
    app = real.Station(PrometheusIO(real.RecordedHead(), bridge, args), args, tmp_path)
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


@pytest.mark.parametrize("action", ["initial", "rest", 1, 2, 3, 4, 5])
def test_coffee_console_actions_are_simulation_only(action, tmp_path, monkeypatch):
    import sim_dashboard

    monkeypatch.setattr(real_config, "default_bench", lambda: None)
    args = real.parse(["--real", "--coffee-console"])
    app = real.Station(PrometheusIO(real.RecordedHead(), None, args), args, tmp_path)
    calls = []

    def run(selected, folder, cancelled, publish):
        calls.append(selected)
        publish(np.zeros((480, 640, 3), np.uint8), "Simulating")
        return "Complete"

    monkeypatch.setattr(sim_dashboard, "run_coffee", run)
    app.command(f"/api/coffee/{action}")
    for path in ("/api/initial-pose", "/api/rest-pose", "/api/start", "/api/coffee/1",
                 "/api/coffee/6", "/api/locate", "/api/simulate/1"):
        with pytest.raises(RuntimeError):
            app.command(path)
    app.process()
    assert calls == [action] and app.coffee_frame
    assert app.info["simulation"]["passed"] and not app.info["simulation"]["running"]
    assert app.info["challenge"] is None and app.plan is None
    app.command("/api/coffee/rest")
    app.command("/api/coffee/stop")
    assert app.sim_cancel.is_set() and not app.cancelled.is_set()


@pytest.mark.parametrize("stage", range(1, 6))
def test_coffee_buttons_isolate_simulation(offline, monkeypatch, stage):
    import run

    calls = []
    key = real.SIM_METRICS[stage][0]

    class Episode:
        def __init__(self, folder, mode):
            assert folder.parent == offline.directory and mode == "local"

        def run(self, through):
            calls.append(through)
            return [dict(passed=True, **{key: 5.14})]

    monkeypatch.setattr(run, "Episode", Episode)
    offline.command(f"/api/simulate/{stage}")
    assert offline.snapshot()["simulation"]["running"]
    for path in ("/api/locate", "/api/simulate/1"):
        with pytest.raises(RuntimeError):
            offline.command(path)
    offline.process()
    status = offline.snapshot()
    assert calls == [stage] and len(status["tasks"]) == 5
    assert status["phase"] == "idle" and status["challenge"] is None
    assert status["simulation"]["passed"] and "5.14" in status["simulation"]["metric"]
    assert not status["simulation"]["running"] and offline.plan is None
    offline.execute = True
    with pytest.raises(RuntimeError):
        offline.command(f"/api/simulate/{stage}")
    assert offline.jobs.empty()


def test_replays_require_auth_and_exact_stage():
    replies = []
    request = SimpleNamespace(authorized=lambda: False, path="/api/replay/1",
                              reply=lambda *args: replies.append(args))
    Handler.do_GET(request)
    assert replies.pop()[0] == 403
    request.authorized = lambda: True
    for path in ("/api/replay/0", "/api/replay/6", "/api/replay/../report.json"):
        request.path = path
        Handler.do_GET(request)
        assert replies.pop()[0] == 404
    for stage in range(1, 6):
        request.path = f"/api/replay/{stage}"
        Handler.do_GET(request)
        status, data, mime = replies.pop()
        assert status == 200 and mime == "video/mp4" and data[4:8] == b"ftyp"
