"""Loopback-only operator console. HTTP handlers never publish robot targets."""

import json
import mimetypes
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from depth_view import FAR_MM, NEAR_MM, depth_rgb

WEB = Path(__file__).resolve().with_name("web")
FILES = {"/": "index.html", "/station.css": "station.css", "/station.js": "station.js"}
LIVE_VIEWS = {"/api/frame.jpg": "rgb", "/api/depth.jpg": "depth", "/api/front.jpg": "front"}


def camera_views(camera, status):
    """Advertise optional views only to the operator, independently of the controller."""
    views = ["rgb"]
    if status.get("has_depth"):
        views.append("depth")
    if status.get("has_front", True) and callable(getattr(camera, "front_rgb", None)):
        views.append("front")
    return dict(status, views=views, depth_range_mm=[NEAR_MM, FAR_MM])


def live_image(camera, view):
    """Require a fresh head exposure even when looking through another camera."""
    frame = camera.latest()
    try:
        if view == "depth":
            return depth_rgb(frame), "depth"
        if view == "front":
            return camera.front_rgb(), "front"
    except (ValueError, RuntimeError, cv2.error):
        # Keep the actual live RGB feed visible during observer warm-up or
        # missing depth. The response header identifies the displayed view.
        pass
    return frame.rgb, "rgb"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # The console URL is a local credential. Do not log requests.
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(2)

    def reply(self, status, data, mime="application/json", *, view=None):
        if mime == "application/json":
            data = json.dumps(data, allow_nan=False).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            if view:
                self.send_header("X-Camera-View", view)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; "
                "style-src 'self' 'unsafe-inline'; "
                "frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
            )
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionError, TimeoutError):
            pass

    def authorized(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return (
            self.headers.get("Host") == host
            and self.headers.get("Origin", f"http://{host}") == f"http://{host}"
            and secrets.compare_digest(
                self.headers.get("X-Station", "").encode(), self.server.token.encode()
            )
        )

    def do_GET(self):
        if self.path in FILES:
            file = WEB / FILES[self.path]
            self.reply(200, file.read_bytes(), mimetypes.guess_type(file.name)[0])
        elif not self.authorized():
            self.reply(403, {"error": "Open the local URL printed in the terminal."})
        elif self.path == "/api/state":
            station = self.server.station
            data = station.snapshot()
            data["camera"] = camera_views(station.camera, data["camera"])
            self.reply(200, data)
        elif self.path in LIVE_VIEWS or self.path == "/api/reference.jpg":
            try:
                if self.path == "/api/reference.jpg":
                    frame = self.server.station.reference_frame
                    if frame is None:
                        return self.reply(404, {"error": "No reference image"})
                    rgb, view = frame.rgb, "rgb"
                else:
                    camera = self.server.station.camera
                    view = LIVE_VIEWS[self.path]
                    if view == "front" and not callable(getattr(camera, "front_rgb", None)):
                        return self.reply(404, {"error": "No front camera"})
                    # Pace the console's next frame request independently of
                    # background tab timers. Sample after the wait. This HTTP
                    # thread cannot renew a lease on behalf of the browser.
                    time.sleep(0.040)
                    rgb, view = live_image(camera, view)
                ok, image = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise RuntimeError("Camera encoding failed")
                self.reply(200, image.tobytes(), "image/jpeg", view=view)
            except RuntimeError as exc:
                self.reply(503, {"error": str(exc)})
        else:
            self.reply(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if not self.authorized():
            return self.reply(403, {"error": "Invalid operator session"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a small JSON request")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            if self.path in ("/api/start", "/api/init-tasks") and "measured_mm" in body:
                self.server.station.command(
                    self.path, body.get("challenge"), measured_mm=body["measured_mm"]
                )
            else:
                self.server.station.command(self.path, body.get("challenge"))
        except (ValueError, RuntimeError) as exc:
            return self.reply(409, {"error": str(exc)})
        self.reply(200, {"ok": True})


class Console(ThreadingHTTPServer):
    def __init__(self, station, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.station = station
        self.token = secrets.token_urlsafe(32)
        self.url = f"http://127.0.0.1:{self.server_port}/#{self.token}"

    def __enter__(self):
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.shutdown()
        self.server_close()
