"""Execute one isolated simulation episode, recording decisions and physical states."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

import skills
from engine import TABLE, Sim, build, mj
from monitor import Bench, tilt
from policy import MODEL, Policy, dump
from stages import ACTIONS, ALL_STAGES, add_options, needs_human, selected, show, validate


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
        lift = max(0, 1000 * (b.jar.xpos[2] - TABLE - 0.015))
        return f"Lift   {lift:.0f} mm" + ("   ·   Handle wrapped" if b.grip.wrapped else "")
    return f"{tilt(b.jar):.0f}°   ·   {b.water.receiver_ml:.1f} mL in mug"


class Episode:
    def __init__(self, out, mode, config=None):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.mode = mode
        self.config = config or {}
        self.human_kettle = False
        self.sim = s = Sim(build(**self.config))
        self.bench = Bench(s)
        self.stage = 1
        self.frame_count = 0
        self.reports = []
        self.done = False
        self.arc = None
        self.window = None
        self.observer = None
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
                human_kettle=self.human_kettle,
                passed=self.done and b.passed(self.stage),
                metric=(
                    "Mug in position"
                    if self.stage == 3 and self.human_kettle and not b.activated
                    else reading(self.stage, b)
                ),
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
            if self.observer:
                self.observer.frame(s, info, b.flow)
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

    def assist_kettle(self, wait):
        s, b = self.sim, self.bench
        if wait:
            s.wait(0.4, "Human assistance - press Enter in the terminal")
            self.log.flush()
            try:
                input(
                    "Stage 3: press Enter to simulate a human switching on the kettle (Ctrl+C cancels). "
                )
            except (EOFError, KeyboardInterrupt):
                raise SystemExit("Stopped before human assistance.") from None
        print("Stage 3: simulated human switches on the kettle.", flush=True)
        b.human_start()
        # Keep the arm at rest and run the same thermal model until automatic cutoff.
        for _ in range(125):
            s.wait(0.04, "Human assistance - heating water")
            if b.boiled:
                s.action = "Automatic shutoff - ready to lift"
                return
            if not b.heat.on:
                break
        raise RuntimeError("The kettle did not reach automatic shutoff.")

    def run(self, through=None, window=False, *, stages=None, wait_for_human=False, renderer=None):
        if through is not None and (through not in ALL_STAGES or stages is not None):
            raise ValueError("Choose either through (1 to 5) or stages.")
        stages = validate(ALL_STAGES[:through] if stages is None else stages)
        self.human_kettle = needs_human(stages)
        if wait_for_human and not self.human_kettle:
            raise ValueError("Choose a plan with human assistance to pause.")
        timeline = tuple(i for i in ALL_STAGES if i in stages or (i == 3 and self.human_kettle))
        self.stage = timeline[0]
        self.policy = Policy(self.out / "decisions", self.mode, stages)
        if self.observer:
            self.policy.cancelled = self.observer.cancelled
        self.log = (self.out / "frames.jsonl").open("w")
        s = self.sim
        try:
            if window:
                from window import Window

                self.window = Window(s)
            # A dashboard owns its renderer through the final camera capture.
            context = nullcontext(renderer) if renderer is not None else mj.Renderer(s.m, 720, 960)
            with context as renderer:
                s.wait(0.50, "Inspect the work surface")
                for stage in timeline:
                    self.stage = stage
                    self.done = False
                    if stage not in stages:
                        self.assist_kettle(wait_for_human)
                    else:
                        for _ in range(sum(v[0] == stage for v in ACTIONS.values())):
                            if self.observer:
                                self.observer.deciding(self)
                            cmd, xy, cup_xy = self.policy.command(
                                renderer, s.d, stage, self.bench.flow
                            )
                            if self.observer:
                                self.observer.selected(self, cmd)
                            self.execute(cmd, xy, cup_xy)
                    self.done = self.bench.passed(stage)
                    if self.done:
                        s.wait(0.56)
                    passed = self.done and self.bench.passed(stage)
                    info = dict(stage=stage, passed=passed, **self.bench.report())
                    if stage not in stages:
                        info["actor"] = "human"
                        info["assistance"] = "confirmed" if wait_for_human else "simulated"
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
                    robot_stages=list(stages),
                    human_kettle=self.human_kettle,
                    stages=self.reports,
                    complete=len(self.reports) == 5 and all(d["passed"] for d in self.reports),
                ),
            )
        return self.reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--mode", choices=["local", "gpt", "head"], default="local")
    add_options(ap)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--window", action="store_true")
    ap.add_argument("--cup", nargs=2, type=float)
    ap.add_argument("--filter-xy", nargs=2, type=float)
    ap.add_argument("--kettle", nargs=2, type=float)
    args = ap.parse_args()
    stages = selected(ap, args)
    show(stages, args.wait_for_human)
    if args.list_stages:
        return
    if args.out is None:
        ap.error("Provide an output directory.")
    print(f"Saving the episode to {args.out}", flush=True)
    config = {k: v for k, v in vars(args).items() if k in ("cup", "kettle", "filter_xy") and v}
    try:
        episode = Episode(args.out, args.mode, config)
        episode.run(window=args.window, stages=stages, wait_for_human=args.wait_for_human)
    except FileNotFoundError as exc:
        ap.error(str(exc))
    if args.video:
        from record import record

        record(args.out)


if __name__ == "__main__":
    main()
