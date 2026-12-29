"""Optional, one-shot visual decision while the hand is still open.

The worker has no body, camera or station reference. Only the servo owner can
submit an observation. A delayed result cannot resume motion after an abort.
"""

import json
import threading
from time import monotonic

from PIL import Image

import gpt_cli
from prompt_loader import render_prompt
from real_policy import _observation
from robot_limits import limits as cfg

_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"decision": {"type": "string", "enum": ["continue", "stop"]}},
    "required": ["decision"],
}


class ApproachCheck:
    """Ask Astra once. Neither the servo nor a stop request waits for the model."""

    def __init__(self, folder, target):
        self.folder, self.target = folder, target
        self.cancelled = threading.Event()
        self.submitted = threading.Event()
        self.done = threading.Event()
        self.result = None
        self.observation = None
        self.status = "Waiting for the open-hand approach"
        self.worker = threading.Thread(target=self._decide, name="astra-approach", daemon=True)

    def start(self):
        self.worker.start()

    def cancel(self):
        self.cancelled.set()
        self.submitted.set()

    def submit(self, frame, state):
        if self.submitted.is_set() or self.cancelled.is_set():
            raise RuntimeError("Approach decision already requested or cancelled")
        self.observation = frame, state
        self.status = "Astra is checking the approach"
        self.submitted.set()

    def check(self, *, closing):
        if self.cancelled.is_set():
            raise RuntimeError("Approach decision cancelled")
        if (
            self.observation
            and monotonic() - self.observation[0].received > cfg.vision.approach_max_age_s
        ):
            raise RuntimeError("Approach observation expired. No closure.")
        if not self.done.is_set():
            if closing:
                raise RuntimeError("Astra did not answer before finger closure. Pickup stopped.")
            return
        if self.result != {"decision": "continue"}:
            if self.result == {"decision": "stop"}:
                raise RuntimeError("Astra stopped the approach. No closure.")
            raise RuntimeError("No valid Astra approach decision. No closure.")
        self.status = "Astra accepted the approach"

    def _decide(self):
        self.submitted.wait()
        if self.cancelled.is_set():
            return
        try:
            frame, state = self.observation
            image = self.folder / "approach.png"
            Image.fromarray(frame.rgb).save(image)
            data = _observation(state, self.target)
            prompt = render_prompt(
                "check_grasp_approach", observation_json=json.dumps(data, allow_nan=False)
            )
            schema = self.folder / "approach-schema.json"
            gpt_cli.dump(schema, _SCHEMA)
            (self.folder / "approach-prompt.txt").write_text(prompt)
            reply = gpt_cli.codex(
                gpt_cli.resolve_codex(), image, prompt, schema, cancelled=self.cancelled
            )
            gpt_cli.dump(self.folder / "approach-reply.json", reply)
            self.result = reply
        except Exception as exc:
            print(f"Astra approach check unavailable: {exc}", flush=True)
        finally:
            self.done.set()
