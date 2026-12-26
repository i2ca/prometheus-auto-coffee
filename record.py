"""Capture MuJoCo framebuffers from a time-stamped, continuous physics log."""

import argparse
import json
from pathlib import Path

from camera import detail, mj, snap, view
from engine import build
from video import Video


def rows(folder):
    with (folder / "frames.jsonl").open() as f:
        for row in f:
            yield json.loads(row)


def restore(m, d, row):
    d.qpos[:] = row["qpos"]
    d.qvel[:] = row["qvel"]
    d.time = row["info"]["time"]
    m.geom("botao").rgba[:] = row["led"]
    mj.mj_forward(m, d)


def record(directory, preview=False):
    folder = Path(directory)
    report = json.loads((folder / "report.json").read_text())
    if not report["stages"] or not all(s["passed"] for s in report["stages"]):
        raise ValueError("The episode failed validation.")
    m = build(**report["config"])
    d = mj.MjData(m)
    target = folder / ("preview" if preview else "videos")
    target.mkdir(exist_ok=True)
    frames = 0
    completed = set()
    with mj.Renderer(m, 720, 960) as renderer, Video(target, report["fps"]) as vid:
        for idx, row in enumerate(rows(folder)):
            info = row["info"]
            stage = info["stage"]
            if preview:
                if info["passed"]:
                    completed.add(stage)
                if idx not in {105, 145, 243, 329, 405, 591, 678, 830, 975}:
                    continue
            restore(m, d, row)
            main = snap(renderer, d, view(stage), row["flow"])
            small = snap(renderer, d, detail(stage), row["flow"])
            if preview:
                from video import _frame, _template

                base = _template(
                    stage,
                    info["passed"],
                    completed,
                    info["policy"],
                    info.get("human_kettle", False),
                )
                _frame(base, main, small, info).resize((960, 540)).save(target / f"{idx}.png")
            else:
                vid.add(main, small, info)
                frames += 1
                if idx % 100 == 0:
                    print(f"Frame {idx}/{report['frames']}", flush=True)
        if not preview and frames != report["frames"]:
            raise ValueError("Incomplete frame log")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episode", type=Path)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    record(args.episode, args.preview)
