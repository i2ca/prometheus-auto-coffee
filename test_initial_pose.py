"""Offline initial-pose checks with a fake camera, bridge and Jetson panel."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import initial_pose
import real
from real_camera import Frame
from real_motion import INITIAL_RIGHT, REST_RIGHT, RIGHT
from robot_io import PrometheusIO


def simulated_station(directory):
    args = real.parse(["--real", "--initial-pose", "--execute", "--robot-host", "127.0.0.1"])
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = cv2.imencode(".png", np.full((360, 640), 778, np.uint16))[1]
    frame = Frame(image, 0, 0, config=dict(zed=False, cabeca_realsense_como_zed=True,
                  cabeca_realsense_enquadramento="largo"),
                  intrinsics=dict(largura=640, altura=360, cx=319, cy=180, fx=425, fy=425,
                                  modelo="distortion.inverse_brown_conrady", distorcao=[0]*5),
                  depth_png=base64.b64encode(depth).decode())
    camera = SimpleNamespace(latest=Mock(return_value=frame),
                             status=lambda: dict(ok=True, age_ms=20, sensor="D435i"))
    state = SimpleNamespace(ready=True, mode="loco", gpio_ok=True, panic=False,
                            reason="", temperature=36, dq=np.zeros(43),
                            thermal=None, thermal_block="")
    bridge = SimpleNamespace(read=lambda: state, telemetry=lambda: state, stop_connected=True)
    return real.Station(PrometheusIO(camera, bridge, args), args, directory)


def test_pose_reports_separate_thermal_channels(tmp_path):
    station = simulated_station(tmp_path)
    state = station.bridge.read()
    state.ready = False
    state.thermal = SimpleNamespace(pairs=np.array([[55, 85], [48, 90]]))
    state.thermal_block = "Joint 13 reached the winding limit of 90 °C."
    result = station.snapshot()
    assert result["bridge"]["casing"] == {"peak": 55, "limit": 75, "warning": 60}
    assert result["bridge"]["winding"] == {"peak": 90, "limit": 90}
    assert result["bridge"]["thermal_block"] == state.thermal_block
    assert result["challenge"] is None and result["pose_block"]


@pytest.fixture
def session(tmp_path, monkeypatch):
    station = simulated_station(tmp_path)
    panel = Mock()
    monkeypatch.setattr(initial_pose.http.client, "HTTPConnection", panel)
    monkeypatch.setattr(initial_pose.time, "sleep", lambda _: None)
    return station, panel


def reply(**data):
    return SimpleNamespace(status=200, read=lambda _: json.dumps(data).encode())


def test_pose_requires_explicit_session(tmp_path):
    assert real.parse(["--real", "--initial-pose", "--execute"]).initial_pose
    for flags in (["--real"], ["--real", "--pickup", "--execute"], ["--dashboard-demo"]):
        with pytest.raises(SystemExit):
            real.parse([*flags, "--enable-poses"])
    for flags in [["--real"], ["--dashboard-demo"], ["--real", "--execute", "--stages", "1"]]:
        with pytest.raises(SystemExit):
            real.parse(flags + ["--initial-pose"])
    for flags in (["--real"], ["--dashboard-demo"]):
        args = real.parse(flags)
        robot = PrometheusIO(real.RecordedHead(), None, args) if args.real else None
        station = real.Station(robot, args, tmp_path)
        with pytest.raises(RuntimeError):
            station.command("/api/initial-pose", "forged")


def test_pose_requires_stop_connection(session):
    station, panel = session
    token = station.snapshot()["challenge"]
    station.bridge.stop_connected = False
    with pytest.raises(RuntimeError, match="stop channel"):
        station.command("/api/initial-pose", token)
    assert station.snapshot()["challenge"] is None
    panel.assert_not_called()


def test_pose_confirmation_cannot_start_pickup(session, tmp_path):
    old, panel = session
    args = real.parse(["--real", "--pickup", "--enable-poses", "--list-stages"])
    state = old.bridge.read()
    state.q = np.zeros(43)
    state.rpy = np.zeros(3)
    state.q[RIGHT] = REST_RIGHT
    state.rpy[1] = -0.070
    app = real.Station(PrometheusIO(old.camera, old.bridge, args), args, tmp_path)
    data = app.snapshot()
    assert data["bridge"]["base_tilt"] == {"peak": 0.070, "limit": 0.075}
    token = data["pose_challenge"]
    assert data["mode"] == "pose_plan" and token and not data["challenge"]
    for path in ("/api/start", "/api/rest-pose"):
        with pytest.raises(RuntimeError):
            app.command(path, token)
    app.command("/api/initial-pose", token)
    with pytest.raises(RuntimeError):
        app.command("/api/initial-pose", token)
    panel.return_value.getresponse.return_value = reply(rodando=False, estado="parada")
    state.q[RIGHT] = INITIAL_RIGHT
    app.process()
    assert app.snapshot()["phase"] == "error"
    panel.return_value.request.assert_called_once_with("GET", "/cintura.json")


def test_one_operator_request(session):
    station, panel = session
    state = station.snapshot()
    assert state["mode"] == "pose" and state["challenge"]
    panel.assert_not_called()
    for path in ["/api/locate", "/api/scene", "/api/start", "/api/rearm", "/api/heartbeat"]:
        with pytest.raises(RuntimeError):
            station.command(path, state["challenge"])
    with pytest.raises(RuntimeError):
        station.command("/api/initial-pose", "wrong")
    station.command("/api/initial-pose", state["challenge"])
    with pytest.raises(RuntimeError):
        station.command("/api/initial-pose", state["challenge"])
    assert station.snapshot()["challenge"] is None
    def finished():
        station.bridge.read().panic = True
        return reply(rodando=False, estado="na pose inicial (erro 0.03 rad)")
    replies = iter([lambda: reply(rodando=False, estado="parada"),
                    lambda: reply(ok=True, msg="indo"), finished])
    panel.return_value.getresponse.side_effect = lambda: next(replies)()
    station.process()
    assert station.snapshot()["phase"] == "reported"
    assert [c.args for c in panel.return_value.request.call_args_list] == [
        ("GET", "/cintura.json"), ("POST", "/pose_inicial?tipo=inicial"), ("GET", "/cintura.json")
    ]
    assert all(c.args == ("127.0.0.1", 8095) for c in panel.call_args_list)
    assert station.snapshot()["challenge"] is None


@pytest.mark.parametrize("problem", ["expired", "interlock", "stale", "busy", "moving", "bad_depth"])
def test_refuse_pose(session, problem):
    station, panel = session
    token = station.snapshot()["challenge"]
    if problem == "expired":
        station.expires = 0
        with pytest.raises(RuntimeError):
            station.command("/api/initial-pose", token)
        panel.assert_not_called()
        return
    station.command("/api/initial-pose", token)
    panel.return_value.getresponse.return_value = reply(rodando=problem == "busy", estado="...")
    if problem == "interlock":
        station.bridge.read().ready = False
    if problem == "moving":
        station.bridge.read().dq[15] = 0.8
    if problem == "stale":
        station.camera.latest.side_effect = RuntimeError("stale frame")
    if problem == "bad_depth":
        from dataclasses import replace
        station.camera.latest.return_value = replace(station.camera.latest(), depth_png="bad")
    station.process()
    assert station.snapshot()["phase"] == "error"
    panel.return_value.request.assert_called_once_with("GET", "/cintura.json")


@pytest.mark.parametrize("result,phase", [(TimeoutError(), "error"),
    (reply(ok=False, msg="bloqueada"), "rejected"), (reply(ok="true", msg="?"), "error")])
def test_no_retry_after_dispatch(session, result, phase):
    station, panel = session
    panel.return_value.getresponse.side_effect = [reply(rodando=False, estado="parada"), result]
    station.command("/api/initial-pose", station.snapshot()["challenge"])
    station.process()
    assert station.snapshot()["phase"] == phase
    assert station.snapshot()["challenge"] is None
    assert panel.return_value.request.call_count == 2
