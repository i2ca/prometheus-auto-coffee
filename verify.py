"""Verify the recorded observations, physical state log and six decoded MP4s."""

import hashlib
import itertools
import json
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path

import numpy as np
from imageio_ffmpeg import read_frames
from PIL import Image

from engine import build, mj
from handle import HandleSensor
from stages import ACTIONS, ALL_STAGES, commands_for, needs_human
from stages import validate as validate_stages
from video import FILENAMES, SIZE


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_wrap(m, rows, fps):
    """Rebuild the grip from sampled poses, independently of the report flags."""
    d = mj.MjData(m)
    sensor = HandleSensor(m, d)
    held = pouring = 0
    for row in rows:
        info = row["info"]
        lifted = info["stage"] == 4 and info["passed"]
        flowing = info["stage"] == 5 and row["flow"].get("flow_ml_s", 0) > 0
        if not (lifted or flowing):
            continue
        d.qpos[:] = row["qpos"]
        mj.mj_fwdPosition(m, d)
        grip = sensor.read()
        check(grip.through, f"Fingers outside the handle at {info['time']} s")
        if lifted:
            check(grip.wrapped, f"Incomplete handle contact at {info['time']} s")
        if flowing:
            pouring += 1
            held += int(grip.wrapped)
    # Round down to whole samples at the video rate. The bench evaluates
    # the same minimum duration at the higher physics rate.
    check(held >= int(1.5 * fps), "Insufficient recorded flow with the handle wrapped")
    print(
        f"Palm and finger contact with both fingers through the handle in {held}/{pouring} pouring frames."
    )


def validate(path):
    report = json.loads((path / "report.json").read_text())
    stages = validate_stages(report.get("robot_stages", ALL_STAGES))
    assisted = needs_human(stages)
    check(
        report["complete"] and stages[-1] == 5 and report["commands"] == list(commands_for(stages)),
        "Incomplete episode",
    )
    check(report.get("human_kettle", False) == assisted, "Inconsistent assistance flag")
    check(
        [r["stage"] for r in report["stages"]] == list(ALL_STAGES)
        and all(r["passed"] for r in report["stages"]),
        "Missing or failed stage",
    )
    heating = report["stages"][2]
    check(heating["activated"] and heating["boiled"], "Heating did not finish")
    if assisted:
        check(
            heating.get("actor") == "human"
            and heating.get("assistance") in ("confirmed", "simulated")
            and heating["force_N"] == 0
            and heating["stroke_mm"] < 2.8,
            "Inconsistent human assistance record",
        )
    else:
        check(heating.get("actor", "robot") == "robot", "Unexpected human assistance")
    for n, command in enumerate(report["commands"], 1):
        stem = path / "decisions" / f"{n:02}"
        decision = json.loads(stem.with_suffix(".json").read_text())
        expected_model = report["model"]
        if report["mode"] == "head":
            kind = ACTIONS[command][1]
            if kind is None:
                expected_model = None
            else:
                check(kind in decision["targets"], "Missing head measurement")
            check(decision["camera"] == "head_camera", "Incorrect camera")
        check(
            decision["decision"]["action"] == command and expected_model == decision["model"],
            "The decision does not match the episode report.",
        )
        digest = hashlib.sha256(stem.with_suffix(".png").read_bytes()).hexdigest()
        check(digest == decision["sha256"], "Observation panel checksum mismatch")
    with (path / "frames.jsonl").open() as file:
        rows = [json.loads(line) for line in file]
    m = build(**report["config"])
    check(len(rows) == report["frames"], "Incomplete motion log")
    check(
        all(row["info"].get("human_kettle", False) == assisted for row in rows),
        "Recording and plan disagree on human assistance",
    )
    check(
        np.allclose([r["info"]["time"] for r in rows], np.arange(1, len(rows) + 1) / report["fps"]),
        "Discontinuous timestamps",
    )
    torque = np.array([r["tau"] for r in rows])
    check(
        np.isfinite(torque).all() and np.all(np.abs(torque) <= m.actuator_ctrlrange[:, 1] + 1e-6),
        "Invalid torque",
    )
    check(np.isfinite([r["qpos"] for r in rows]).all(), "Invalid state")
    check(
        all(r["info"]["stage"] <= s["info"]["stage"] for r, s in itertools.pairwise(rows)),
        "Stages are out of order.",
    )
    counts = [len(rows)]
    for i in range(1, 6):
        selection = [r for r in rows if r["info"]["stage"] == i]
        check(selection and selection[-1]["info"]["passed"], f"Stage {i} did not pass.")
        counts.append(len(selection))
    check(
        all(abs(r["flow"].get("mass_balance_error_ml", 0.0)) < 1e-6 for r in rows),
        "Water balance error",
    )
    # Earlier episodes used a fingertip pinch and have no wrap measurements.
    if "fingers_through_handle" in report["stages"][3]:
        verify_wrap(m, rows, report["fps"])
    concatenated = []
    next_frame = max(
        range(len(rows)),
        key=lambda k: (
            rows[k]["flow"].get("flow_ml_s", 0.0) * (1 + rows[k]["flow"].get("receiver_ml", 0.0))
        ),
    )
    for i, name in enumerate(FILENAMES):
        hashes = []
        with closing(
            read_frames(str(path / "videos" / name), input_params=["-threads", "2"])
        ) as stream:
            meta = next(stream)
            check(
                meta["size"] == SIZE and meta["codec"] == "h264" and meta["fps"] == report["fps"],
                name,
            )
            for idx, frame in enumerate(stream):
                hashes.append(hashlib.sha256(frame).digest())
                if i == 0 and idx == next_frame and not (path / "cover.png").exists():
                    Image.frombytes("RGB", SIZE, frame).save(path / "cover.png")
        check(len(hashes) == counts[i], f"Unexpected frame count in {name}")
        print(f"{name}    {len(hashes)} frames")
        if i == 0:
            complete = hashes
        else:
            concatenated.extend(hashes)
    check(concatenated == complete, "The decoded sequence differs from the concatenated clips.")
    print(
        "Verified the clips, commands, observation checksums, timestamps, sampled torques and water balance."
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    validate(args.path)
