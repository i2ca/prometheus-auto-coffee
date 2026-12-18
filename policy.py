"""A visual policy can only select bounded simulator primitives, never shell commands."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from camera import detail, snap, view
from vision import coordinates, locate

MODEL = "gpt-6.3-astra"
# Action, stage, RGB feature to refine from the model's selected target.
ACTIONS = {
    "reach_mug": (1, "mug"),
    "lift_mug": (1, None),
    "place_and_release": (2, "grounds"),
    "press_switch": (3, "switch"),
    "reach_handle": (4, "lid"),
    "lift_kettle": (4, None),
    "tilt_and_pour": (5, "grounds"),
    "return_upright": (5, None),
}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action": {"type": "string", "enum": [*ACTIONS, "stop"]},
        "target": {"type": "string", "enum": ["A", "B", "C", "D", "hand"]},
        "evidence": {"type": "string"},
    },
    "required": ["action", "target", "evidence"],
}
TASK = """You control the simulated Prometheus humanoid. Use only the attached image and the
history of this episode. Do not use tools, read files or write code. Select the next command.
Pick up the white mug with the right hand, set it under the dripper with coffee grounds,
switch on the kettle and wait for it to heat, lift it with the left hand, pour into the
dripper and return the kettle upright to stop the flow. Follow this order. Do not repeat
a command that has already succeeded.

The upper left panel shows the overhead camera. The robot's left is on the left of the image.
Letters A, B, C and D mark visual targets. The upper right panel shows the head camera.
The lower panels show an external view and a close-up.

Choose one action and its target.
- reach_mug moves the open fingers around the mug. Select the mug's letter.
- lift_mug closes the positioned fingers and lifts the mug. Select hand.
- place_and_release carries the raised mug to the stand, sets it down, opens the fingers
  and withdraws the hand. Select the dripper's letter.
- press_switch presses the red button and waits until the light turns green. Select the
  button's letter.
- reach_handle positions the fingers around the kettle handle. Select the letter pointing
  to the black kettle lid.
- lift_kettle closes the positioned fingers and raises the kettle. Select hand.
- tilt_and_pour moves the spout over the dripper and tilts the kettle. Select the dripper's letter.
- return_upright straightens the kettle after pouring. Select hand.
- If you see a failure or a collision hazard, choose stop and select hand.

In the evidence field, describe a concrete visual observation in one short English sentence.
"""


def panel(renderer, d, stage, flow, points):
    top = snap(renderer, d, "mapa")
    board = Image.new("RGB", (1920, 1440))
    for i, img in enumerate(
        (
            top,
            snap(renderer, d, "head_camera", flow),
            snap(renderer, d, view(stage), flow),
            snap(renderer, d, detail(stage), flow),
        )
    ):
        board.paste(Image.fromarray(img), ((i % 2) * 960, (i // 2) * 720))
    dr = ImageDraw.Draw(board)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    for name, (u, v) in points.items():
        x, y = u, v - 112 if v < 470 else v + 80
        dr.line([x, y, u, v], fill="#f7bb47", width=4)
        dr.ellipse((u - 6, v - 6, u + 6, v + 6), fill="#ffbf3f", outline="#081323", width=2)
        dr.ellipse((x - 24, y - 24, x + 24, y + 24), fill="#081323", outline="#ffbf3f", width=3)
        dr.text((x, y), name, font=font, anchor="mm", fill="white")
    return board


def resolve_codex() -> str:
    """Prefer the standalone CLI, then check VS Code's bundled Linux x64 CLI."""
    cli = shutil.which("codex")
    if cli:
        return os.path.abspath(cli)

    # A normal terminal does not inherit VS Code's extension-specific PATH.
    extensions = Path.home() / ".vscode" / "extensions"
    installed = {}
    for folder in extensions.glob("openai.chatgpt-*-linux-x64"):
        match = re.fullmatch(r"openai\.chatgpt-(\d+(?:\.\d+)*)-linux-x64", folder.name)
        binary = folder / "bin" / "linux-x86_64" / "codex"
        if match and binary.is_file() and os.access(binary, os.X_OK):
            installed[tuple(map(int, match[1].split(".")))] = binary
    if installed:
        return str(installed[max(installed)])
    raise FileNotFoundError(
        "Codex CLI was not found on PATH or in the OpenAI VS Code extension. "
        "Install Codex CLI and run 'codex login', or use './prometheus local' offline."
    )


def codex(cli, image, prompt, schema):
    result = subprocess.run(
        [
            cli,
            "exec",
            "--no-subagents",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "-m",
            MODEL,
            "-c",
            'model_reasoning_effort="medium"',
            "--output-schema",
            str(schema.resolve()),
            "--image",
            str(image.resolve()),
            "--",
            prompt,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=150,
    )
    if result.returncode:
        raise RuntimeError(f"Codex failed ({result.returncode})\n{result.stderr[-700:]}")
    model = re.search(r"^model: (\S+)", result.stderr, re.MULTILINE)
    if not model or model.group(1) != MODEL:
        raise RuntimeError("Codex did not confirm the requested model for this run.")
    return json.loads(result.stdout)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


class Policy:
    def __init__(self, out, mode):
        self.out, self.mode = Path(out), mode
        self.cli = resolve_codex() if mode == "gpt" else None
        if self.cli:
            print(f"Using Codex CLI at {self.cli}", flush=True)
        self.out.mkdir()
        self.history = []
        self.labels = {}
        self.schema = self.out / "schema.json"
        dump(self.schema, SCHEMA)

    def command(self, renderer, d, stage, flow):
        step = len(self.history) + 1
        stem = self.out / f"{step:02}"
        rgb = snap(renderer, d, "mapa")
        # Assign letters to the first set of visible features from left to right.
        # Keep the same letters as the robot moves the objects.
        if not self.labels:
            pairs = [(locate(rgb, k)[0], k) for k in ("mug", "grounds", "switch", "lid")]
            self.labels = {
                chr(65 + i): k for i, (_, k) in enumerate(sorted(pairs, key=lambda p: p[0][0]))
            }
        points = {}
        for name, kind in self.labels.items():
            if stage == 5 and flow.get("discharged_ml", 0) > 0:
                continue
            if (kind == "mug" and stage > 2) or (kind == "switch" and stage > 3):
                continue
            try:
                uv, _ = locate(rgb, kind)
                points[name] = uv.tolist()
            except ValueError:
                continue
        board = panel(renderer, d, stage, flow, points)
        image = stem.with_suffix(".png")
        board.save(image)
        prompt = (
            TASK + "\nCompleted commands in this episode — " + (", ".join(self.history) or "none.")
        )
        stem.with_suffix(".txt").write_text(prompt)
        expected = list(ACTIONS)[step - 1]
        if self.mode == "gpt":
            decision = codex(self.cli, image, prompt, self.schema)
        else:
            expected_kind = ACTIONS[expected][1]
            label = next((key for key, k in self.labels.items() if k == expected_kind), "hand")
            decision = dict(
                action=expected, target=label, evidence="Local test with a fixed command order."
            )
        action, label = decision["action"], decision["target"]
        log = dict(
            time_s=round(d.time, 3),
            model=MODEL if self.mode == "gpt" else None,
            sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
            decision=decision,
            targets=points,
        )
        dump(stem.with_suffix(".json"), log)
        print(step, decision, flush=True)
        # Independent interlocks. Never substitute a different command on error.
        if action != expected:
            raise RuntimeError(f"Stopped after {self.history}. Unexpected command {action!r}.")
        target = None
        kind = ACTIONS[action][1]
        if kind is not None:
            if label not in points or self.labels[label] != kind:
                raise RuntimeError(f"Target {label!r} is incompatible with {action!r}.")
            target = coordinates(points[label])
        elif label != "hand":
            raise RuntimeError("A hand-relative command requires the target hand.")
        self.history.append(action)
        return action, target, rgb
