"""Optional Astra assessment of the supervised lift during the active hold."""

import json
import time

import numpy as np
from PIL import Image, ImageDraw

import gpt_cli
from prompt_loader import render_prompt

OUTCOMES = ("lift_observed", "no_lift", "uncertain")
_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "outcome": {"type": "string", "enum": list(OUTCOMES)},
        "reason": {"type": "string"},
    },
    "required": ["outcome", "reason"],
}


class PickupReview:
    """Assess snapshots off the servo thread without authority to change targets."""

    def __init__(self, folder, initial_frame, initial_state):
        self.folder = folder
        self.samples = {"before": (initial_frame, initial_state, None)}

    def sample(self, phase, frame, state, pads):
        self.samples[phase] = (frame, state, pads)

    def final_frame(self, camera, cancelled):
        """Wait off the servo thread for another image during the continued hold."""
        started = time.monotonic()
        after = max(time.time(), self.samples["hold"][0].timestamp)
        while time.monotonic() - started < 0.5:
            if cancelled.is_set():
                raise RuntimeError("Review cancelled")
            frame = camera.latest()
            if frame.timestamp > after and frame.received >= started:
                return frame
            cancelled.wait(0.01)
        raise ValueError("No new head image during the active hold")

    def assess(self, cancelled):
        if cancelled.is_set():
            raise RuntimeError("Review cancelled")
        montage = Image.new("RGB", (1280, 960))
        data = {}
        previous = -float("inf")
        for index, phase in enumerate(("before", "close", "hold", "final")):
            frame, state, pads = self.samples[phase]
            if frame.rgb.shape != (480, 640, 3) or not previous < frame.timestamp:
                raise ValueError("Missing fresh evidence for the pickup review")
            previous = frame.timestamp
            xy = (index % 2 * 640, index // 2 * 480)
            montage.paste(Image.fromarray(frame.rgb), xy)
            ImageDraw.Draw(montage).text(
                (xy[0] + 14, xy[1] + 12), phase, fill="white", font_size=24
            )
            data[phase] = {
                "right_arm_rad": np.round(state.q[29:36], 5).tolist(),
                "right_dex3_rad": np.round(state.q[36:43], 5).tolist(),
                "thumb_opposing_delta_kpa": pads,
            }
        image = self.folder / "review.png"
        montage.save(image)
        schema = self.folder / "review-schema.json"
        gpt_cli.dump(schema, _SCHEMA)
        gpt_cli.dump(self.folder / "review-observations.json", data)
        prompt = render_prompt(
            "review_mug_pickup", observation_json=json.dumps(data, allow_nan=False)
        )
        (self.folder / "review-prompt.txt").write_text(prompt)
        result = gpt_cli.codex(gpt_cli.resolve_codex(), image, prompt, schema, cancelled=cancelled)
        gpt_cli.dump(self.folder / "review-reply.json", result)
        if (
            not isinstance(result, dict)
            or set(result) != {"outcome", "reason"}
            or result["outcome"] not in OUTCOMES
            or not isinstance(result["reason"], str)
            or not 0 < len(result["reason"].strip()) <= 500
        ):
            raise ValueError("Invalid Astra assessment")
        return result
