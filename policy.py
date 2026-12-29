"""A visual policy can only select bounded simulator primitives, never shell commands."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camera import detail, snap, view
from engine import TABLE
from gpt_cli import MODEL, codex, dump, resolve_codex
from head_vision import Camera, measure, request
from stages import ACTIONS, ALL_STAGES, commands_for
from vision import coordinates, detect, locate

FULL_GOAL = """Pick up the white mug with the right hand, set it under the dripper with coffee grounds,
switch on the kettle and wait for it to heat, lift it with the left hand, pour into the
dripper and return the kettle upright to stop the flow. Follow this order. Do not repeat
a command that has already succeeded."""
INSTRUCTIONS = {
    "reach_mug": "moves the open fingers around the mug. Select the mug's letter.",
    "lift_mug": "closes the positioned fingers and lifts the mug. Select hand.",
    "place_and_release": """carries the raised mug to the stand, sets it down, opens the fingers
  and withdraws the hand. Select the dripper's letter.""",
    "press_switch": """presses the red button and waits until the light turns green. Select the
  button's letter.""",
    "reach_handle": """positions the fingers around the kettle handle. Select the letter pointing
  to the black kettle lid.""",
    "lift_kettle": "closes the positioned fingers and raises the kettle. Select hand.",
    "tilt_and_pour": "moves the spout over the dripper and tilts the kettle. Select the dripper's letter.",
    "return_upright": "straightens the kettle after pouring. Select hand.",
}


def command_schema(commands, letters):
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": [*commands, "stop"]},
            "target": {"type": "string", "enum": [*letters, "hand"]},
            "evidence": {"type": "string"},
        },
        "required": ["action", "target", "evidence"],
    }


def task_prompt(commands, letters, stage, history):
    goal = FULL_GOAL
    if commands != tuple(ACTIONS):
        goal = "Perform only the robot commands listed below, in order. Never repeat a command."
        if "reach_handle" in commands and "press_switch" not in commands:
            goal += (
                "\nA human will turn on the kettle after mug placement."
                if stage < 4
                else "\nA human has turned on the kettle and heating is complete."
            )
    targets = (
        "Letters " + ", ".join(letters[:-1]) + " and " + letters[-1] + " mark visual targets."
        if len(letters) > 1
        else "Letter A marks the visual target."
    )
    actions = "\n".join(f"- {cmd} {INSTRUCTIONS[cmd]}" for cmd in commands)
    return f"""You control the simulated Prometheus humanoid. Use only the attached image and the
history of this episode. Do not use tools, read files or write code. Select the next command.
{goal}

The upper left panel shows the overhead camera. The robot's left is on the left of the image.
{targets} The upper right panel shows the head camera.
The lower panels show an external view and a close-up.

Choose one action and its target.
{actions}
- If you see a failure or a collision hazard, choose stop and select hand.

In the evidence field, describe a concrete visual observation in one short English sentence.

Completed commands in this episode — {", ".join(history) or "none."}"""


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


class Policy:
    def __init__(self, out, mode, stages=ALL_STAGES):
        self.out, self.mode = Path(out), mode
        self.cancelled = None
        self.cli = resolve_codex() if mode in ("gpt", "head") else None
        if self.cli:
            print(f"Using Codex CLI at {self.cli}", flush=True)
        self.out.mkdir()
        self.commands = commands_for(stages)
        # Only query features required by the selected robot commands.
        self.features = tuple(dict.fromkeys(ACTIONS[c][1] for c in self.commands if ACTIONS[c][1]))
        self.letters = "ABCD"[: len(self.features)]
        self.history = []
        self.labels = {}
        self.schema = self.out / "schema.json"
        if mode != "head":
            dump(self.schema, command_schema(self.commands, self.letters))

    def command(self, renderer, d, stage, flow):
        step = len(self.history) + 1
        if step > len(self.commands) or ACTIONS[self.commands[step - 1]][0] != stage:
            raise RuntimeError(f"Stage {stage} does not match the selected command sequence.")
        expected = self.commands[step - 1]
        stem = self.out / f"{step:02}"
        if self.mode == "head":
            return self.head_command(renderer, d, stem, flow, expected)
        rgb = snap(renderer, d, "mapa")
        # Assign letters to the first set of visible features from left to right.
        # Keep the same letters as the robot moves the objects.
        if not self.labels:
            pairs = [(locate(rgb, k)[0], k) for k in self.features]
            self.labels = {
                self.letters[i]: k for i, (_, k) in enumerate(sorted(pairs, key=lambda p: p[0][0]))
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
        prompt = task_prompt(self.commands, self.letters, stage, self.history)
        stem.with_suffix(".txt").write_text(prompt)
        if self.mode == "gpt":
            options = {"cancelled": self.cancelled} if self.cancelled is not None else {}
            decision = codex(self.cli, image, prompt, self.schema, **options)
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
        cup_xy = detect(rgb, "mug") if action == "place_and_release" else None
        self.history.append(action)
        return action, target, cup_xy

    def head_command(self, renderer, d, stem, flow, action):
        """Fixed skill sequence with GPT localization from one unmarked head image."""
        kind = ACTIONS[action][1]
        frame = snap(renderer, d, "head_camera", flow)
        image = stem.with_suffix(".png")
        Image.fromarray(frame).save(image)
        targets = {}
        xy = cup_xy = None
        if kind:
            kinds = [kind, "mug"] if action == "place_and_release" else [kind]
            print(f"Locating {', '.join(kinds)} in the head camera...", flush=True)
            reply = request(frame, kinds, stem, cli=self.cli)
            camera = Camera.from_mujoco(d.model, d, frame.shape)
            for name in kinds:
                # The carried rim is above the bench. Use the commanded lift, never object state.
                lift = 0.082 if name == "mug" and action == "place_and_release" else 0.0
                targets[name] = measure(frame, name, reply, camera, TABLE, lift)
            xy = np.asarray(targets[kind]["xy_m"])
            if action == "place_and_release":
                cup_xy = np.asarray(targets["mug"]["xy_m"])
        decision = dict(action=action, target=kind or "hand")
        log = dict(
            time_s=round(d.time, 3),
            model=MODEL if kind else None,
            camera="head_camera",
            command_source="fixed",
            decision=decision,
            targets=targets,
            sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
        )
        dump(stem.with_suffix(".json"), log)
        print(len(self.history) + 1, decision, "XY (m)", xy, flush=True)
        self.history.append(action)
        return action, xy, cup_xy
