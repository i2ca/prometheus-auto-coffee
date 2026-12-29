"""Loopback-only operator console. HTTP handlers never publish robot targets."""

import json
import mimetypes
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from stages import ALL_STAGES
from video import FILENAMES

WEB = Path(__file__).resolve().with_name("web")
FILES = {"/": "index.html", "/station.css": "station.css", "/station.js": "station.js"}
REPLAYS = {
    f"/api/replay/{n}": WEB.parent / "demo" / "videos" / FILENAMES[n] for n in ALL_STAGES
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # The console URL is a local credential. Do not log requests.
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(2)

    def reply(self, status, data, mime="application/json"):
        if mime == "application/json":
            data = json.dumps(data, allow_nan=False).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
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
        files = getattr(getattr(self, "server", None), "files", FILES)
        if self.path in files:
            file = WEB / files[self.path]
            self.reply(200, file.read_bytes(), mimetypes.guess_type(file.name)[0])
        elif not self.authorized():
            self.reply(403, {"error": "Open the local URL printed in the terminal."})
        elif self.path == "/api/state":
            self.reply(200, self.server.station.snapshot())
        elif files is not FILES and self.path != "/api/frame.jpg":
            self.reply(404, {"error": "Unknown workflow endpoint"})
        elif self.path == "/api/coffee.jpg":
            frame = self.server.station.coffee_frame
            if frame is None:
                return self.reply(404, {"error": "No simulation frame"})
            self.reply(200, frame, "image/jpeg")
        elif self.path in REPLAYS:
            try:
                clip = REPLAYS[self.path].read_bytes()
            except OSError:
                return self.reply(404, {"error": "Simulation replay unavailable."})
            self.reply(200, clip, "video/mp4")
        elif self.path in ("/api/frame.jpg", "/api/reference.jpg"):
            try:
                if self.path == "/api/reference.jpg":
                    frame = self.server.station.reference_frame
                    if frame is None:
                        return self.reply(404, {"error": "No reference image"})
                else:
                    frame = self.server.station.camera.latest()
                ok, image = cv2.imencode(
                    ".jpg", frame.rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]
                )
                if not ok:
                    raise RuntimeError("Camera encoding failed")
                self.reply(200, image.tobytes(), "image/jpeg")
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
            if self.path == "/api/start" and "measured_mm" in body:
                self.server.station.command(self.path, body.get("challenge"), measured_mm=body["measured_mm"])
            else:
                self.server.station.command(self.path, body.get("challenge"))
        except (ValueError, RuntimeError) as exc:
            return self.reply(409, {"error": str(exc)})
        self.reply(200, {"ok": True})


class Console(ThreadingHTTPServer):
    def __init__(self, station, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.station = station
        self.files = getattr(station, "files", FILES)
        self.token = secrets.token_urlsafe(32)
        self.url = f"http://127.0.0.1:{self.server_port}/#{self.token}"

    def __enter__(self):
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.shutdown()
        self.server_close()
