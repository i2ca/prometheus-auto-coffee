"""Versioned Cartesian and hand command vocabulary. No robot or model dependencies."""

import math
from dataclasses import dataclass

VERSION = "prometheus-primitives/1"


@dataclass(frozen=True)
class Spec:
    sizes: tuple[int, ...]
    frame: str
    meaning: str


# The validator, capability listing and model's action space use this one registry.
REGISTRY = {
    "pose": Spec(
        (6, 13),
        "anchor",
        "Absolute wrist [x,y,z mm, extrinsic roll,pitch,yaw deg] relative to a named origin in table axes. Optional synchronized 7 hand angles in radians.",
    ),
    "shift": Spec(
        (3,),
        "table",
        "Translate the last wrist target by [dx,dy,dz] mm along table axes. Keep orientation and fingers.",
    ),
    "hand": Spec(
        (7,),
        "wrist",
        "Set seven Dex3 angles in radians [thumb 0,1,2, middle 0,1, index 0,1]. Keep the wrist target.",
    ),
    "pivot": Spec(
        (18,),
        "anchor",
        "Rotate around a moving tool point. Three xyz points in mm (quadratic Bezier start, control, end), wrist-to-point vector at zero angle in table axes (mm), zero-angle wrist roll,pitch,yaw deg, axis index (0=X,1=Y,2=Z), start and end angles deg.",
    ),
    "hold": Spec((0,), "table", "Maintain both current targets for a bounded time. Empty args."),
    "wait_until": Spec(
        (0,),
        "signal",
        "Maintain targets until the named sensor condition or fail at the timeout. Empty args.",
    ),
}


@dataclass(frozen=True)
class Command:
    op: str
    side: str
    frame: str
    args: tuple[float, ...]
    seconds: float

    def as_dict(self):
        return dict(
            op=self.op, side=self.side, frame=self.frame, args=list(self.args), seconds=self.seconds
        )


@dataclass(frozen=True)
class Capabilities:
    ops: tuple[str, ...]
    sides: tuple[str, ...]
    frames: tuple[str, ...]
    signals: tuple[str, ...] = ()
    max_batch: int = 10
    wait_seconds: float = 10.0

    def __post_init__(self):
        if (
            not set(self.ops) <= REGISTRY.keys()
            or not set(self.sides) <= {"left", "right"}
            or type(self.max_batch) is not int
            or not 1 <= self.max_batch <= 10
            or not math.isfinite(self.wait_seconds) or self.wait_seconds < 0.1
        ):
            raise ValueError("Invalid primitive capability profile")
        for group in (self.ops, self.sides, self.frames, self.signals):
            if not all(isinstance(v, str) and v for v in group) or len(set(group)) != len(group):
                raise ValueError("Invalid or duplicate capability")

    def restrict(self, allowed):
        if not isinstance(allowed, (list, tuple)) or any(op not in REGISTRY for op in allowed):
            raise ValueError("Unknown primitive in allowlist")
        return Capabilities(
            tuple(op for op in self.ops if op in allowed),
            self.sides,
            self.frames,
            self.signals,
            self.max_batch,
            self.wait_seconds,
        )


def _domain(op, caps):
    frame = REGISTRY[op].frame
    frames = caps.frames if frame == "anchor" else caps.signals if frame == "signal" else (frame,)
    sides = ("both",) if op in ("hold", "wait_until") else caps.sides
    return sides, frames


def _sizes(op, caps):
    # Disabling the hand must also disable synchronized finger commands.
    if op == "pose" and "hand" not in caps.ops:
        return (6,)
    return REGISTRY[op].sizes


def describe(caps):
    ops = {}
    for op in caps.ops:
        sides, frames = _domain(op, caps)
        ops[op] = dict(
            meaning=REGISTRY[op].meaning.split(" Optional")[0]
            if op == "pose" and "hand" not in caps.ops
            else REGISTRY[op].meaning,
            sides=list(sides),
            frames=list(frames),
            argument_counts=list(_sizes(op, caps)),
        )
    if "wait_until" in ops:
        ops["wait_until"]["timeout_range_s"] = [0.1, caps.wait_seconds]
    return dict(
        protocol=VERSION,
        max_batch=caps.max_batch,
        seconds_range=[0.1, 10.0],
        axes="X forward, Y left, Z up. Right-handed. Positive angles by the right-hand rule.",
        operations=ops,
    )


def batch_schema(caps):
    def enum(values):
        return {"type": "string", "enum": list(dict.fromkeys(values))}

    props = dict(
        op=enum(caps.ops),
        side=enum(s for op in caps.ops for s in _domain(op, caps)[0]),
        frame=enum(f for op in caps.ops for f in _domain(op, caps)[1]),
        args={"type": "array", "items": {"type": "number"}},
        seconds={"type": "number"},
    )
    return {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": props,
            "required": list(props),
        },
        "maxItems": caps.max_batch,
    }


def _number(n, limit):
    return type(n) in (int, float) and -limit <= n <= limit and math.isfinite(n)


def parse_batch(raw, caps):
    """Validate the entire untrusted wire batch before any target is dispatched."""
    if not isinstance(raw, list) or not 1 <= len(raw) <= caps.max_batch:
        raise ValueError(f"Expected 1 to {caps.max_batch} primitives")
    commands = []
    for item in raw:
        if not isinstance(item, dict) or item.keys() != {"op", "side", "frame", "args", "seconds"}:
            raise ValueError("Unexpected command fields")
        op, side, frame = item["op"], item["side"], item["frame"]
        if op not in caps.ops:
            raise ValueError(f"Unsupported primitive {op!r}")
        sides, frames = _domain(op, caps)
        if side not in sides or frame not in frames:
            raise ValueError(f"Unsupported side or frame for {op}")
        args, t = item["args"], item["seconds"]
        max_time = caps.wait_seconds if op == "wait_until" else 10.0
        if not _number(t, max_time) or t < 0.1:
            raise ValueError(f"Duration must be 0.1 to {max_time:g} seconds")
        if (
            not isinstance(args, list)
            or len(args) not in _sizes(op, caps)
            or not all(_number(x, 1000) for x in args)
        ):
            raise ValueError(f"Invalid numeric arguments for {op}")
        if op in ("hand", "pose") and any(
            abs(v) > math.pi for v in args[0 if op == "hand" else 6 :]
        ):
            raise ValueError("Invalid finger angle")
        if op == "shift" and math.dist(args, (0, 0, 0)) > 300:
            raise ValueError("Relative shift exceeds 300 mm")
        if op == "pose" and any(abs(v) > 180 for v in args[3:6]):
            raise ValueError("Invalid orientation")
        if op == "pivot" and (args[15] not in (0, 1, 2) or any(abs(v) > 180 for v in args[12:])):
            raise ValueError("Invalid pivot axis or angle")
        commands.append(Command(op, side, frame, tuple(args), t))
    return tuple(commands)
