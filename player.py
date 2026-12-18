"""Play Prometheus recordings locally in a GLFW window."""

import argparse
import time
from contextlib import closing
from pathlib import Path

import glfw
from imageio_ffmpeg import read_frames

from video import FILENAMES, STAGES


def _reader(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing video at {path}")
    return read_frames(
        str(path.resolve()),
        input_params=["-protocol_whitelist", "file,pipe", "-threads", "2"],
    )


def verify(directory):
    """Decode all six videos without opening a window."""
    counts = []
    for name in FILENAMES:
        with closing(_reader(directory / name)) as frames:
            meta = next(frames)
            width, height = meta["size"]
            count = 0
            for rgb in frames:
                if len(rgb) != width * height * 3:
                    raise ValueError(f"Incomplete frame in {name}")
                count += 1
            if count == 0:
                raise ValueError(f"No frames in {name}")
            counts.append(count)
            print(f"{name}   {width}×{height}   {meta['fps']:g} fps   {count} frames")
    if counts[0] != sum(counts[1:]):
        raise ValueError("The sequence frame count differs from the sum of the clip frame counts.")


class Playback:
    """Stream one video at a time to keep memory usage low."""

    def __init__(self, directory, index=0):
        self.directory = directory
        self.frames = None
        self.select(index)

    def close(self):
        if self.frames is not None:
            self.frames.close()

    def select(self, index):
        stream = _reader(self.directory / FILENAMES[index])
        try:
            meta = next(stream)
            first = next(stream, None)
            if first is None or meta["fps"] <= 0:
                raise ValueError(f"Invalid video in {FILENAMES[index]}")
        except Exception:
            stream.close()
            raise
        self.close()
        self.index, self.frames = index, stream
        self.size = meta["size"]
        self.frame = first
        self.period = 1 / meta["fps"]
        self.paused = False
        self.deadline = time.monotonic() + self.period

    def key(self, key):
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
            self.deadline = time.monotonic() + self.period
        elif glfw.KEY_0 <= key <= glfw.KEY_5:
            self.select(key - glfw.KEY_0)
        elif glfw.KEY_KP_0 <= key <= glfw.KEY_KP_5:
            self.select(key - glfw.KEY_KP_0)

    def advance(self, now):
        if self.paused or now < self.deadline:
            return False
        rgb = next(self.frames, None)
        if rgb is None:
            self.select(self.index)
        else:
            self.frame = rgb
            # Preserve all frames after a long system pause.
            self.deadline = max(self.deadline + self.period, now)
        return True

    @property
    def title(self):
        name = STAGES[self.index - 1][1] if self.index else "Full sequence"
        verb = "Resume" if self.paused else "Pause"
        return f"Prometheus  |  {name}     •     Space  {verb}     0–5  Videos     Esc  Exit"


def viewport(frame, window):
    """Center the video while preserving its aspect ratio."""
    w, h = frame
    ww, wh = window
    scale = min(ww / w, wh / h)
    width, height = round(w * scale), round(h * scale)
    return (ww - width) // 2, (wh - height) // 2, width, height


def _show(player, window):
    from OpenGL import GL as gl

    glfw.make_context_current(window)
    glfw.swap_interval(1)
    gl.glClearColor(0.025, 0.04, 0.06, 1)
    gl.glEnable(gl.GL_TEXTURE_2D)
    gl.glBindTexture(gl.GL_TEXTURE_2D, gl.glGenTextures(1))
    gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)

    keys = []

    def on_key(_, key, scancode, action, mods):
        if action == glfw.PRESS:
            keys.append(key)

    glfw.set_key_callback(window, on_key)
    previous, dimensions = None, None
    while not glfw.window_should_close(window):
        for key in keys:
            if key == glfw.KEY_ESCAPE:
                return
            try:
                player.key(key)
            except FileNotFoundError as exc:
                print(exc)
            glfw.set_window_title(window, player.title)
        keys.clear()
        player.advance(time.monotonic())
        if player.size != dimensions:
            dimensions = player.size
            gl.glTexImage2D(
                gl.GL_TEXTURE_2D, 0, gl.GL_RGB, *dimensions, 0, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, None
            )
        if previous is not player.frame:
            previous = player.frame
            gl.glTexSubImage2D(
                gl.GL_TEXTURE_2D, 0, 0, 0, *dimensions, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, previous
            )
        gl.glViewport(*viewport(dimensions, glfw.get_framebuffer_size(window)))
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        gl.glBegin(gl.GL_QUADS)
        # FFmpeg supplies the top row of pixels first.
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            gl.glTexCoord2f((x + 1) / 2, (1 - y) / 2)
            gl.glVertex2f(x, y)
        gl.glEnd()
        glfw.swap_buffers(window)
        if player.paused:
            glfw.wait_events()
        else:
            glfw.wait_events_timeout(max(0.001, player.deadline - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the simulation MP4s")
    parser.add_argument(
        "--stage",
        type=int,
        choices=range(6),
        default=0,
        help="initial clip (0 for the entire sequence)",
    )
    parser.add_argument(
        "--verify", action="store_true", help="decode all six videos without opening a window"
    )
    args = parser.parse_args()
    if args.verify:
        verify(args.directory)
        return
    with closing(Playback(args.directory, args.stage)) as player:
        if not glfw.init():
            raise SystemExit("GLFW is unavailable. Start the player in a desktop session.")
        try:
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
            window = glfw.create_window(1280, 720, player.title, None, None)
            if not window:
                raise SystemExit("Could not open the OpenGL window.")
            _show(player, window)
        finally:
            glfw.terminate()


if __name__ == "__main__":
    main()
