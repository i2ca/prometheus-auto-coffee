"""Historical full-scene benchmark for reproducing recorded results in offline tests."""

from pathlib import Path
from time import monotonic

import numpy as np

from camera import snap
from coffee_examples import examples
from coffee_motion import CoffeeMotion
from engine import TABLE, Sim, build, mj
from monitor import Bench, tilt
from task_checkpoint import restore_checkpoint, save_checkpoint
from task_machine import KEYS, Blocked
from task_policy import run_goal
from vision import detect


class SimTasks:
    def __init__(self, options, folder, cancelled, publish, notify=lambda event: None):
        self.notify = notify
        self.options = options = {"human-kettle": False, "serve-xy": None, "policy": "astra"} | options
        self.folder = Path(folder)
        self.cancelled = cancelled
        self.publish = publish
        self.scene = {k.replace("-", "_"): v for k, v in options["scene"].items() if v is not None}
        self.sim = Sim(build(**self.scene))
        self.initial = self.sim.q.copy()
        self.bench = Bench(self.sim)
        self.after, self.landmarks = None, {}
        self.assistance = []
        self.goal = options["serve-xy"] or (0.315, -0.335)
        if options["resume"]:
            self.after, self.landmarks = restore_checkpoint(
                options["resume"], self.sim, self.bench, self.scene
            )
            if self.after not in KEYS:
                raise ValueError("Unknown checkpoint task")
        self.renderer = None
        self.sim.hook = self._step
        self._deadline = 0.0

    def __enter__(self):
        self.renderer = mj.Renderer(self.sim.m, 720, 960)
        try:
            if self.after is None:
                self.sim.wait(0.50, "Inspect the work surface")
            self.publish(self.sim.action, self.metrics(), self.frame())
            return self
        except BaseException:
            self.renderer.close()
            raise

    def __exit__(self, *args):
        self.renderer.close()

    def frame(self):
        return snap(self.renderer, self.sim.d, "head_camera", self.bench.flow)

    def measurements(self):
        report = self.bench.report()
        report["serving_error_mm"] = round(
            1000 * float(np.linalg.norm(self.bench.cup.xpos[:2] - self.goal)), 2
        )
        return report

    def metrics(self):
        b = self.bench
        return {
            "Time (s)": round(self.sim.d.time, 2),
            "Mug height (mm)": round(1000 * (b.cup.xpos[2] - TABLE), 1),
            "Coffee (mL)": round(b.water.receiver_ml, 1),
            "Heater (°C)": round(b.heat.temperature_C, 1),
            "Kettle tilt (°)": round(tilt(b.jar), 1),
            "Spill (mL)": round(b.water.spilled_ml, 2),
        }

    def _step(self, sim):
        if self.cancelled.is_set():
            raise InterruptedError("Simulation stopped.")
        self.bench.update(sim)
        if self.bench.prohibited or not np.isfinite(sim.d.qpos).all():
            raise RuntimeError(f"Invalid motion during {sim.action}: {self.bench.prohibited}")
        # Pace the live simulation in 20 ms increments. Drop any time debt after
        # a model request or a slow frame so the next movement never races ahead.
        if self.options["open-browser"] and sim.steps % 10 == 0:
            now = monotonic()
            self._deadline = max(now, self._deadline + 10 * sim.m.opt.timestep)
            if self.cancelled.wait(self._deadline - now):
                raise InterruptedError("Simulation stopped.")
        if sim.steps % 50 == 0 and (self.options["video"] or self.options["open-browser"]):
            self.publish(sim.action, self.metrics(), self.frame())

    def _localize(self, task, directory):
        name, label = {
            "pick_up_mug": ("mug", "mug rim"),
            "place_mug_under_filter": ("grounds", "filter opening"),
            "turn_on_kettle": ("switch", "kettle switch"),
            "pick_up_kettle": ("lid", "kettle lid"),
            "pour_water": ("grounds", "filter opening"),
        }.get(task.id, (None, None))
        if name is None:
            return
        if self.options["policy"] == "local":
            xy = detect(snap(self.renderer, self.sim.d, "mapa"), name)
            self.landmarks[name] = xy.tolist()
            return
        # The full Astra loop uses only the head RGB and calibration, never the map camera.
        from gpt_cli import dump
        from head_vision import Camera, measure, request

        frame = self.frame()
        folder = directory / "localization"
        print(f"Locate {name} in the head image", flush=True)
        self.notify(
            dict(
                task=task.id,
                round=None,
                action="thinking",
                commands=[],
                evidence=f"Locating the {label} in the head image…",
            )
        )
        response = request(frame, [name], folder, cancelled=self.cancelled)
        camera = Camera.from_mujoco(self.sim.m, self.sim.d, frame.shape)
        target = measure(frame, name, response, camera, TABLE)
        dump(folder / "estimate.json", target)
        self.landmarks[name] = target["xy_m"]

    def verified(self, task):
        return self._valid(task.id)

    def _withdrawn(self, side, object_name, clearance):
        """Opening a Dex3 can end all contacts while the object is still between its fingers."""
        for pair in self.bench.contacts:
            if object_name in pair and any(name.startswith(("right_", "left_")) for name in pair):
                return False
        wrist, _ = self.sim.pose(side, measured=True)
        return np.linalg.norm(wrist - self.sim.d.body(object_name).xpos) > clearance

    def _valid(self, state):
        b = self.bench
        if b.prohibited or not np.isfinite(self.sim.d.qpos).all():
            return False
        hot = b.boiled and not b.heat.on and b.heat.temperature_C > 90
        on_base = b.has("chaleira", "base_eletrica") and tilt(b.jar) < 5
        mug_up = b.passed(1) and not b.has("copo", "mesa") and not b.has("copo", "coador")
        filled = b.water.receiver_ml > 10 and b.water.spilled_ml < 0.1
        if state == "initial":
            return (
                self.after is None
                and np.max(abs(self.sim.d.qpos[:43] - self.initial)) < 0.06
                and b.has("copo", "mesa")
                and tilt(b.cup) < 4
            )
        if state == "pick_up_mug":
            return mug_up and not filled
        if state == "place_mug_under_filter":
            # The released wrist is about 130 mm from the mug, over 190 mm after retreat.
            return b.passed(2) and not filled and self._withdrawn("right", "copo", 0.16)
        if state == "turn_on_kettle":
            started = b.human_started or (b.peak_stroke > 0.0028 and b.peak_force > 0.5)
            released = b.stroke[0] < 0.001 and not any("chave" in pair for pair in b.contacts)
            return b.passed(2) and on_base and started and released and (b.heat.on or hot)
        if state == "wait_for_boil":
            return b.passed(2) and on_base and hot
        if state == "pick_up_kettle":
            return b.passed(4) and hot and b.grip.wrapped and not filled
        if state == "pour_water":
            return b.passed(5) and filled and b.flow["flow_ml_s"] < 0.01
        if state == "return_kettle":
            return (
                filled
                and on_base
                and b.passed(2)
                and b.water.filter_ml < 0.05
                and np.linalg.norm(b.jar.xpos[:2] - b.base.xpos[:2]) < 0.015
                and not b.grip.through
                # The wrist clears the handle as it retreats from 253 to 308 mm.
                and self._withdrawn("left", "chaleira", 0.27)
            )
        if state == "pick_up_coffee":
            return filled and mug_up and on_base and b.cup_error() > 0.09
        if state == "serve_coffee":
            return (
                filled
                and on_base
                and b.has("copo", "mesa")
                and self._withdrawn("right", "copo", 0.16)
                and tilt(b.cup) < 5
                and np.linalg.norm(b.cup.xpos[:2] - self.goal) < 0.015
            )
        return False

    def check(self, task, *, before):
        if before and task.id == "wait_for_boil" and self.options["human-kettle"]:
            if not self.bench.activated and self._valid("place_mug_under_filter"):
                self.bench.human_start()
                self.assistance.append("Simulated operator turned on the kettle")
        key = task.predecessor if before else task.id
        if not self._valid(key):
            if before:
                raise Blocked(
                    f"Cannot start {task.id}. Required: {task.requirement} "
                    f"Check the scene or resume after {key}."
                )
            raise RuntimeError(f"Unverified result for {task.id}: {task.result}")

    def perform(self, task):
        folder = self.folder / "decisions" / f"{task.number:02d}-{task.id}"
        self._localize(task, folder)
        local = self.options["policy"] == "local"
        run_goal(
            task,
            CoffeeMotion(self, task),
            folder,
            self.cancelled,
            policy=self.options["policy"],
            demonstrations=examples(task.id) if local or self.options.get("examples", True) else (),
            max_decisions=self.options.get("max-decisions", 8),
            notify=self.notify,
        )

    def commit(self, task):
        if self.cancelled.is_set():
            raise InterruptedError("Stopped before checkpoint.")
        path = self.folder / "checkpoints" / f"{task.number:02d}-{task.id}.json"
        save_checkpoint(path, self.sim, self.bench, task.id, self.scene, self.landmarks)
        self.publish(self.sim.action, self.metrics(), self.frame())
        print(f"Passed {task.number}/9 {task.id} · {path}", flush=True)
