"""Supervised preset poses on the Prometheus diagnostic panel."""

import base64
import http.client
import io
import json
import time

import numpy as np
from PIL import Image

from real_projection import d435i_matrix
from robot_limits import limits

POSES = {
    "/api/initial-pose": ("inicial", "initial pose"),
    "/api/rest-pose": ("descanso", "rest pose"),
}


def check_inputs(camera, bridge, *, verify_depth=False):
    """Check read-only inputs independently of the mug trial."""
    if not bridge.stop_connected:
        raise RuntimeError("Waiting for the v3 stop channel. Keep the physical stop in reach.")
    state = bridge.read()
    if state.panic:
        raise RuntimeError("Stop latched. Verify the robot and follow the local recovery procedure.")
    if state.thermal_block:
        raise RuntimeError(state.thermal_block)
    if not state.ready:
        raise RuntimeError("Bridge interlock active. Check Loco, stop circuit and temperature.")
    if np.max(np.abs(state.dq[12:36])) > limits.posture.upper_body_speed_rad_s:
        raise RuntimeError("Wait for the upper body to be stationary.")
    frame = camera.latest()
    if frame.sensor != "D435i" or not frame.depth_png:
        raise RuntimeError("Waiting for the D435i head image and matching raw depth.")
    d435i_matrix(frame)
    if verify_depth:
        with Image.open(io.BytesIO(base64.b64decode(frame.depth_png, validate=True)),
                        formats=["PNG"]) as depth:
            if (depth.size != (640, 360) or depth.mode != "I;16"
                    or not np.any(np.asarray(depth) > 0)):
                raise RuntimeError("Invalid D435i depth image.")
    return state


def _request(host, method, path):
    # One direct request. No redirects, environment proxies or retries.
    connection = http.client.HTTPConnection(host, 8095, timeout=limits.posture.preset_http_timeout_s)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Jetson panel returned HTTP {response.status}")
        payload = response.read(8193)
        if len(payload) > 8192:
            raise ValueError("Oversized Jetson response")
        data = json.loads(payload)
        if not isinstance(data, dict):
            raise ValueError("Invalid Jetson response")
        return data
    finally:
        connection.close()


def status(host):
    data = _request(host, "GET", "/cintura.json")
    if type(data.get("rodando")) is not bool or not isinstance(data.get("estado"), str):
        raise ValueError("Invalid Jetson pose status")
    return data["rodando"], data["estado"]


def run(station, path):
    """Called only by the station owner after a confirmed, single-use request."""
    host = station.robot.args.robot_host
    preset, label = POSES[path]
    if station.cancelled.is_set():
        return
    if status(host)[0]:
        raise RuntimeError("Jetson is already running a pose or waist routine.")
    if station.pickup:
        station._check_pose_request(path, verify_depth=True)
    else:
        check_inputs(station.camera, station.bridge, verify_depth=True)
    if station.cancelled.is_set():
        return
    if time.monotonic() >= station.expires:
        raise RuntimeError("Confirmation expired. No request sent.")
    unknown = "Pose outcome unknown. Check the robot and physical stop. Do not repeat."
    try:
        result = _request(host, "POST", f"/pose_inicial?tipo={preset}")
        if station.cancelled.is_set():
            return
        if type(result.get("ok")) is not bool or not isinstance(result.get("msg"), str):
            raise ValueError("Invalid Jetson acknowledgement")
        if not result["ok"]:
            station.event("rejected", "Jetson declined the request. " + result["msg"])
            return
        station.event("moving", "Jetson accepted the request. " + result["msg"])
        deadline = time.monotonic() + limits.posture.preset_timeout_s
        while time.monotonic() < deadline:
            time.sleep(0.4)
            if station.cancelled.is_set():
                return
            running, message = status(host)
            if station.cancelled.is_set():
                return
            if not running:
                # A returned HTTP success confirms dispatch only. Check the final
                # panel report and the independently observed v3 latch as well.
                if message.startswith(f"na pose {preset} ") and station.bridge.read().panic:
                    station.event("reported", f"Jetson reports {label}. Verify visually. " + message)
                else:
                    station.event("unconfirmed", f"Unconfirmed {label}. " + message)
                return
            station.update(message=message)
    except Exception as exc:
        raise RuntimeError(unknown) from exc
    raise RuntimeError(unknown)
