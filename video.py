"""Record a Prometheus episode and its individual stages with two synchronized camera views."""

import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageFont

from stages import ALL_STAGES, STAGES

SIZE = (1600, 900)
FILENAMES = (
    "00-sequence.mp4",
    "01-mug.mp4",
    "02-dripper.mp4",
    "03-switch.mp4",
    "04-kettle.mp4",
    "05-pour.mp4",
)
BG, PANEL, RULE = "#0e161d", "#1b2832", "#384b59"
WHITE, GRAY, GOLD, GREEN = "#f5f7fa", "#b1c0cd", "#ffbc66", "#70e5bf"


@lru_cache(maxsize=64)
def _font(size, style="Bold"):
    try:
        return ImageFont.truetype(f"Lato-{style}.ttf", size)
    except OSError:
        suffix = "" if style == "Regular" else "-Bold"
        return ImageFont.truetype(f"DejaVuSans{suffix}.ttf", size)


def _label(draw, xy, value, size, color, style="Bold", width=None, anchor="lm"):
    font = _font(size, style)
    if width:
        while font.getlength(value) > width and size > 15:
            size -= 1
            font = _font(size, style)
        if font.getlength(value) > width:
            raise ValueError(f"Text exceeds the panel width ({value!r})")
    draw.text(xy, value, fill=color, font=font, anchor=anchor)


@lru_cache(maxsize=1)
def _cup():
    # Draw the icon at high resolution for smooth edges.
    icon = Image.new("RGB", (200, 200), BG)
    d = ImageDraw.Draw(icon)
    d.arc((108, 66, 191, 136), -90, 90, GOLD, 13)
    d.rounded_rectangle((13, 60, 153, 155), 43, GOLD)
    d.rectangle((13, 60, 153, 99), GOLD)
    d.rounded_rectangle((0, 168, 171, 179), 5, GOLD)
    for x in (50, 81, 112):
        d.rounded_rectangle((x - 6, 12, x + 5, 43), 5, GOLD)
    return icon.resize((50, 50), Image.Resampling.LANCZOS)


def _template(stage, passed, completed, policy, human_kettle=False):
    canvas = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(canvas)
    canvas.paste(_cup(), (32, 25))
    _label(draw, (97, 48), "Prometheus", 36, WHITE, "Heavy", width=201)
    draw.line((318, 34, 318, 66), RULE, 2)
    _label(draw, (342, 49), "Pour-over coffee", 27, GRAY, "Regular")

    for i, (name, _) in enumerate(STAGES, 1):
        if human_kettle and i == 3:
            name = "Human"
        x, y = 640 + 197 * (i - 1), 50
        color = GREEN if i in completed else GOLD if i == stage else GRAY
        box = x - 18, y - 18, x + 18, y + 18
        if i in completed:
            draw.ellipse(box, GREEN)
            draw.line((x - 8, y, x - 2, y + 6, x + 9, y - 6), BG, 4)
        elif i == stage:
            draw.ellipse(box, GOLD)
            _label(draw, (x, y - 1), str(i), 21, BG, "Heavy", anchor="mm")
        else:
            draw.ellipse(box, outline=RULE, width=2)
            _label(draw, (x, y - 1), str(i), 21, GRAY, anchor="mm")
        _label(draw, (x + 30, y - 1), name, 23, color, width=117)
        if i < len(STAGES):
            draw.line((x + 131, y, x + 157, y), RULE, 2)

    accent = GREEN if passed else GOLD
    draw.rounded_rectangle((1016, 534, 1567, 819), 16, PANEL)
    _label(draw, (1044, 572), f"STAGE  {stage:02d} / {len(STAGES):02d}", 18, accent, "Heavy")
    state = "Complete" if passed else "In progress"
    _label(draw, (1540, 572), state, 20, accent, anchor="rm")
    title = STAGES[stage - 1][1]
    if human_kettle and stage == 3:
        title = "Human turns on the kettle"
        policy = "Simulated human assistance"
    _label(draw, (1044, 621), title, 38, WHITE, "Heavy", width=496)
    draw.line((1044, 729, 1540, 729), RULE, 2)
    # Scale marks beside the current measurement.
    for i in range(5):
        x = 1045 + i * 7
        draw.line((x, 784, x, 764 if i % 2 == 0 else 773), accent, 3)

    _label(draw, (32, 858), "G1 + Dex3", 22, WHITE, width=109)
    draw.line((159, 850, 159, 871), RULE, 2)
    _label(draw, (182, 858), "MuJoCo simulation", 22, GRAY, "Regular")
    _label(draw, (625, 858), "Control", 21, GRAY, "Regular", width=82)
    _label(draw, (720, 858), policy, 22, WHITE, width=430)
    _label(draw, (1412, 858), "Simulation time", 21, GRAY, "Regular", anchor="rm")
    return canvas


def _frame(template, main, detail, info):
    """Preserve the field of view of both 4:3 RGB frames."""
    canvas = template.copy()
    for array, size, pos in ((main, (960, 720), (32, 100)), (detail, (552, 414), (1016, 100))):
        if array.dtype.name != "uint8" or array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("The camera must supply a uint8 RGB frame.")
        camera = Image.fromarray(array)
        if camera.width * 3 != camera.height * 4:
            raise ValueError("The panel requires cameras with a 4:3 aspect ratio.")
        if camera.size != size:
            camera = camera.resize(size, Image.Resampling.BILINEAR)
        canvas.paste(camera, pos)

    draw = ImageDraw.Draw(canvas)
    action = info["action"]
    # Wrap long actions onto two lines before reducing the font size.
    if _font(25, "Regular").getlength(action) > 496 and " " in action:
        split = min(
            (i for i, c in enumerate(action) if c == " "), key=lambda i: abs(i - len(action) / 2)
        )
        _label(draw, (1044, 668), action[:split], 25, GRAY, "Regular", width=496)
        _label(draw, (1044, 699), action[split + 1 :], 25, GRAY, "Regular", width=496)
    else:
        _label(draw, (1044, 676), action, 25, GRAY, "Regular", width=496)
    _label(draw, (1092, 773), info["metric"], 30, WHITE, width=448)
    mins, rest = divmod(round(info["time"] * 100), 6000)
    secs, hundredths = divmod(rest, 100)
    clock = f"{mins:02d}:{secs:02d}.{hundredths:02d}"
    _label(draw, (1568, 858), clock, 26, WHITE, "Heavy", width=143, anchor="rm")
    return canvas


class Video:
    """Encode each frame once and concatenate the clips without re-encoding.

    Each call to add supplies one frame. The simulator signals when a stage
    passes. The output includes an MP4 for each recorded stage and another
    for the entire continuous episode.
    """

    def __init__(self, out_dir, fps=25):
        self.out = Path(out_dir)
        self.fps = fps
        self.ffmpeg = get_ffmpeg_exe()
        self._writer = None
        self._clips = []
        self._completed = set()
        self._key = None

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(prefix=".recording-", dir=self.out)
        self._work = Path(self._tmp.name)
        return self

    def _finish_clip(self):
        if self._writer is not None:
            writer, self._writer = self._writer, None
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("FFmpeg failed to encode the simulation recording.")

    def _start_clip(self, stage):
        self._finish_clip()
        path = self._work / f"clip-{len(self._clips):04d}.mp4"
        self._clips.append((stage, path))
        self._writer = subprocess.Popen(
            [
                self.ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{SIZE[0]}x{SIZE[1]}",
                "-r",
                str(self.fps),
                "-i",
                "pipe:0",
                "-an",
                "-filter_threads",
                "1",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def add(self, main, detail, info):
        stage = info["stage"]
        if stage not in ALL_STAGES:
            raise ValueError(f"Invalid stage {stage}")
        if info["passed"]:
            self._completed.add(stage)
        else:
            self._completed.discard(stage)
        key = (
            stage,
            info["passed"],
            frozenset(self._completed),
            info["policy"],
            info.get("human_kettle", False),
        )
        if self._key != key:
            self._base = _template(*key)
            self._key = key
        frame = _frame(self._base, main, detail, info)
        if not self._clips or stage != self._clips[-1][0]:
            self._start_clip(stage)
        self._writer.stdin.write(frame.tobytes())

    def _publish(self):
        listing = self._work / "clips.txt"
        for index, filename in enumerate(FILENAMES):
            clips = [path for stage, path in self._clips if index in (0, stage)]
            if not clips:
                continue
            dest = self._work / filename
            if index and len(clips) == 1:
                clips[0].rename(dest)
            else:
                listing.write_text("".join(f"file '{clip.name}'\n" for clip in clips))
                subprocess.run(
                    [
                        self.ffmpeg,
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "concat",
                        "-i",
                        str(listing),
                        "-c",
                        "copy",
                        "-movflags",
                        "+faststart",
                        str(dest),
                    ],
                    check=True,
                )
        for filename in FILENAMES:
            path = self._work / filename
            if path.is_file():
                path.replace(self.out / filename)

    def __exit__(self, kind, error, tb):
        try:
            self._finish_clip()
            if kind is None:
                self._publish()
        finally:
            self._tmp.cleanup()
