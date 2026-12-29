"""A visual policy can only select bounded simulator primitives, never shell commands."""

import hashlib
from pathlib import Path
from string import Template

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camera import detail, snap, view
from engine import TABLE
from gpt_cli import MODEL, codex, dump, resolve_codex
from head_vision import Camera, measure, request
from prompt_loader import load_phrases, render_prompt
from stages import ACTIONS, ALL_STAGES, commands_for
from vision import coordinates, detect, locate

PHRASES = load_phrases("legacy_coffee_phrases")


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
    goal = PHRASES["full_goal"]
    if commands != tuple(ACTIONS):
        goal = PHRASES["partial_goal"]
        if "reach_handle" in commands and "press_switch" not in commands:
            goal += "\n" + PHRASES["human_will_heat" if stage < 4 else "human_has_heated"]
    targets = PHRASES["single_target"]
    if len(letters) > 1:
        targets = Template(PHRASES["multiple_targets"]).substitute(
            first=", ".join(letters[:-1]), last=letters[-1]
        )
    return render_prompt(
        "select_legacy_coffee_action",
        goal=goal,
        targets=targets,
        actions="\n".join(f"- {cmd} {PHRASES[cmd]}" for cmd in commands),
        history=", ".join(history) or PHRASES["empty_history"],
    )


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
