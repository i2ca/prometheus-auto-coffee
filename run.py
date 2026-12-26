"""Execute one isolated simulation episode, recording decisions and physical states."""

import argparse
import json
from pathlib import Path

import numpy as np

import skills
from engine import TABLE, Sim, build, mj
from monitor import Bench, tilt
from policy import ACTIONS, MODEL, Policy, dump


def reading(stage, b):
    if stage == 1:
        return f"Lift   {max(0, 1000 * (b.cup.xpos[2] - TABLE)):.0f} mm"
    if stage == 2:
        return f"Center offset   {1000 * b.cup_error():.1f} mm"
    if stage == 3:
        if not b.activated:
            return f"Button travel   {1000 * b.peak_stroke:.1f} mm"
        return f"Water   {b.heat.temperature_C:.1f} °C   ·   100× heat rate"
    if stage == 4:
        return f"Lift   {max(0, 1000 * (b.jar.xpos[2] - TABLE - 0.015)):.0f} mm"
    return f"{tilt(b.jar):.0f}°   ·   {b.water.receiver_ml:.1f} mL in mug"


class Episode:
    def __init__(self, out, mode, config=None):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.mode = mode
        self.config = config or {}
        self.policy = Policy(self.out / "decisions", mode)
        self.sim = s = Sim(build(**self.config))
        self.bench = Bench(s)
        self.stage = 1
        self.frame_count = 0
        self.reports = []
        self.log = (self.out / "frames.jsonl").open("w")
        self.done = False
        self.arc = None
        self.window = None
        s.hook = self.advance

    def advance(self, s):
        b = self.bench
        b.update(s)
        if s.steps % 20 == 0:
            # Save every displayed frame, including the full hand and object states.
            info = dict(
                time=round(s.d.time, 3),
                action=s.action,
                stage=self.stage,
                passed=self.done and b.passed(self.stage),
                metric=reading(self.stage, b),
                policy={
                    "gpt": "GPT-6.3 Astra + IK/PD",
                    "head": "GPT-6.3 head vision + IK/PD",
                    "local": "Local + IK/PD",
                }[self.mode],
            )
            row = dict(
                info=info,
                qpos=s.d.qpos.tolist(),
                qvel=s.d.qvel.tolist(),
                target=s.q.tolist(),
                tau=s.d.actuator_force.tolist(),
                led=s.m.geom_rgba[b.button].tolist(),
                flow=b.flow,
            )
            self.log.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.frame_count += 1
            if self.window:
                self.window.update(s, info, b.flow)

    def execute(self, cmd, xy, cup_xy):
        s = self.sim
        if cmd == "reach_mug":
            skills.reach_cup(s, xy)
        elif cmd == "lift_mug":
            skills.lift_cup(s)
        elif cmd == "place_and_release":
            skills.place_cup(s, xy, cup_xy)
        elif cmd == "press_switch":
            skills.press_switch(s, xy)
            s.wait(1.35, "Heat until automatic shutoff")
        elif cmd == "reach_handle":
            skills.reach_handle(s, xy)
        elif cmd == "lift_kettle":
            skills.lift_kettle(s)
        elif cmd == "tilt_and_pour":
            self.arc = skills.pour(s, xy, return_upright=False)
        elif cmd == "return_upright":
            skills.straighten(s, self.arc)
        else:
            raise ValueError(cmd)
        self.log.flush()
        if self.bench.prohibited or not np.isfinite(s.d.qpos).all():
            raise RuntimeError(f"Stopped during {cmd}. {self.bench.report()}")

    def run(self, through=5, window=False):
        s = self.sim
        try:
            if window:
                from window import Window

                self.window = Window(s)
            with mj.Renderer(s.m, 720, 960) as renderer:
                s.wait(0.50, "Inspect the work surface")
                for stage in range(1, through + 1):
                    self.stage = stage
                    self.done = False
                    for _ in range(sum(v[0] == stage for v in ACTIONS.values())):
                        cmd, xy, cup_xy = self.policy.command(renderer, s.d, stage, self.bench.flow)
                        self.execute(cmd, xy, cup_xy)
                    self.done = self.bench.passed(stage)
                    if self.done:
                        s.wait(0.56)
                    passed = self.done and self.bench.passed(stage)
                    info = dict(stage=stage, passed=passed, **self.bench.report())
                    self.reports.append(info)
                    print(json.dumps(info, ensure_ascii=False), flush=True)
                    if not passed:
                        raise RuntimeError(f"Stage {stage} failed. See the report.")
                dump(self.out / "water.json", self.bench.flow)
        finally:
            if self.window:
                self.window.close()
            self.log.close()
            dump(
                self.out / "report.json",
                dict(
                    mode=self.mode,
                    model=MODEL if self.mode in ("gpt", "head") else None,
                    config=self.config,
                    frames=self.frame_count,
                    fps=25,
                    commands=self.policy.history,
                    stages=self.reports,
                    complete=len(self.reports) == 5 and all(d["passed"] for d in self.reports),
                ),
            )
        return self.reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", choices=["local", "gpt", "head"], default="local")
    ap.add_argument("--through", choices=range(1, 6), type=int, default=5)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--window", action="store_true")
    ap.add_argument("--cup", nargs=2, type=float)
    ap.add_argument("--filter-xy", nargs=2, type=float)
    ap.add_argument("--kettle", nargs=2, type=float)
    args = ap.parse_args()
    config = {k: v for k, v in vars(args).items() if k in ("cup", "kettle", "filter_xy") and v}
    try:
        episode = Episode(args.out, args.mode, config)
    except FileNotFoundError as exc:
        ap.error(str(exc))
    episode.run(args.through, args.window)
    if args.video:
        from record import record

        record(args.out)


if __name__ == "__main__":
    main()
