"""Private parent/Kit transport. No network listeners or Python object deserialization."""

import json
import struct
import time

import numpy as np

HEADER = struct.Struct("!dd?")
SHAPE = (360, 640)
PIXELS = SHAPE[0] * SHAPE[1]


def send(sock, message):
    payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    if sock.send(payload) != len(payload):
        raise RuntimeError("Incomplete Isaac Sim packet")


def receive(sock):
    payload = sock.recv(65536)
    if not payload:
        raise EOFError("Isaac Sim connection closed")
    return json.loads(payload)


def _read(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("Isaac Sim camera disconnected")
        view = view[n:]
    return data


def send_frame(sock, rgb, depth, front, exposure):
    """Preserve uncompressed color and optical-axis depth in the same exposure."""
    for image in (rgb, front):
        if image is not None and (image.shape != (*SHAPE, 3) or image.dtype != np.uint8):
            raise ValueError("Invalid RTX color image")
    if depth.shape != SHAPE:
        raise ValueError("Invalid RTX depth image")
    sock.sendall(
        HEADER.pack(exposure, time.time() - (time.monotonic() - exposure), front is not None)
    )
    sock.sendall(np.ascontiguousarray(rgb))
    sock.sendall(np.ascontiguousarray(depth, dtype="<f4"))
    if front is not None:
        sock.sendall(np.ascontiguousarray(front))


def read_frame(sock):
    exposure, stamp, extra = HEADER.unpack(_read(sock, HEADER.size))

    def color():
        return np.frombuffer(_read(sock, PIXELS * 3), np.uint8).reshape(*SHAPE, 3)

    rgb = color()
    z = np.frombuffer(_read(sock, PIXELS * 4), dtype="<f4").reshape(SHAPE)
    return exposure, stamp, rgb, z, color() if extra else None
