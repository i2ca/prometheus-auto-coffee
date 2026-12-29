"""Astra policy for both adapters. No motor, network transport or simulator access."""

import json
from pathlib import Path

import numpy as np

import gpt_cli
from pickup_primitives import PICKUP_CAPABILITIES, limits, parse_pickup
from primitives import Command, batch_schema, describe
from prompt_loader import render_prompt
from robot_limits import limits as cfg


class Reobserve(Exception):
    """Request a fresh observation before arming. Never retry a movement."""


_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["plan", "observe_again", "stop"],
        },
        "commands": batch_schema(PICKUP_CAPABILITIES),
    },
    "required": ["decision", "commands"],
}


def _vector(values, size):
    # Check each original element before any numeric coercion of strings or booleans.
    v = np.asarray(values, dtype=object)
    if v.shape != (size,) or any(
        isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) for x in v
    ):
        raise ValueError("Invalid policy observation")
    v = v.astype(float)
    if not np.isfinite(v).all():
        raise ValueError("Non-finite policy observation")
    return v.tolist()


def _observation(state, target):
    if not isinstance(target, dict):
        raise ValueError("Missing mug observation")
    q, dq = _vector(state.q, 43), _vector(state.dq, 43)
    xyz = _vector(target.get("xyz_m"), 3)
    uv = _vector(target.get("uv"), 2)
    support, confidence = _vector([target.get("support"), target.get("confidence")], 2)
    if not (
        0 <= uv[0] < 640
        and 0 <= uv[1] < 480
        and 0 < support <= 1
        and cfg.vision.min_confidence / 100 <= confidence <= 1
    ):
        raise ValueError("Invalid mug observation")
    data = {
        "imu_rpy_rad": _vector(state.rpy, 3),
        "mug_rim": dict(xyz_m=xyz, uv=uv, support=support, confidence=confidence),
    }
    for name, joints in (
        ("waist", slice(12, 15)),
        ("right_arm", slice(29, 36)),
        ("right_dex3", slice(36, 43)),
    ):
        data[name] = {"q_rad": q[joints], "dq_rad_s": dq[joints]}
    if getattr(state, "pressure", None) is not None:
        # Absolute raw readings are not contact deltas. No unloaded reference
        # has been collected yet. Summarize populated channels only.
        pressure = np.asarray(state.pressure)
        if pressure.shape != (9, 12) or not np.isfinite(pressure).all():
            raise ValueError("Invalid pressure observation")
        populated = (pad[pad > cfg.contact.channel_min_pa] for pad in pressure)
        data["right_dex3"]["pad_mean_absolute_kpa"] = [
            round(float(channels.mean() / 1000), 3) if channels.size else None
            for channels in populated
        ]
    if "depth_xy_m" in target:
        data["depth_wall_xy_m"] = _vector(target["depth_xy_m"], 2)
    return data


def request_pickup(
    folder, state, target, *, diameter_m, cancelled=None, observation=1
) -> tuple[Command, ...]:
    """Propose one bounded batch before arming. All interlocks remain local."""
    folder = Path(folder)
    image = folder / "head.png"
    if not image.is_file():
        raise ValueError("Missing pickup image")
    if cancelled is not None and cancelled.is_set():
        raise ValueError("Pickup proposal cancelled")
    data = _observation(state, target)
    data["observation"] = observation
    data["observations_remaining"] = cfg.vision.max_observations - observation
    data["primitives"] = describe(PICKUP_CAPABILITIES)
    data["pickup_limits"] = limits(diameter_m)
    prompt = render_prompt("plan_mug_pickup", observation_json=json.dumps(data, allow_nan=False))
    schema = folder / "policy-schema.json"
    gpt_cli.dump(schema, _SCHEMA)
    gpt_cli.dump(folder / "policy-request.json", data)
    (folder / "policy-prompt.txt").write_text(prompt)
    reply = gpt_cli.codex(gpt_cli.resolve_codex(), image, prompt, schema, cancelled=cancelled)
    gpt_cli.dump(folder / "policy-reply.json", reply)
    if cancelled is not None and cancelled.is_set():
        raise ValueError("Pickup proposal cancelled")
    if reply == {"decision": "stop", "commands": []}:
        raise ValueError("GPT requested a stop. Review the mug and workspace.")
    if reply == {"decision": "observe_again", "commands": []}:
        if observation >= cfg.vision.max_observations:
            raise ValueError("Astra requested another image after the observation limit. No plan.")
        raise Reobserve()
    if (
        not isinstance(reply, dict)
        or reply.keys() != {"decision", "commands"}
        or reply["decision"] != "plan"
    ):
        raise ValueError("Unexpected pickup decision or fields")
    return parse_pickup(reply["commands"], diameter_m)
