"""Send the MuJoCo head view and measured rim pose to the simulator dashboard."""

import time

import cv2
import numpy as np

from camera import camera, snap, view
from engine import ARM, CLOSE, HAND, Sim, min_jerk, mj
from head_vision import Camera, RIMS
from stages import STAGES


def rim_target(sim, shape):
    cup = sim.d.body("copo")
    pelvis = sim.d.body("pelvis")
    rim = cup.xpos + cup.xmat.reshape(3, 3)[:, 2] * RIMS["mug"][0]
    xyz = pelvis.xmat.reshape(3, 3).T @ (rim - pelvis.xpos)
    camera = Camera.from_mujoco(sim.m, sim.d, shape)
    uv = camera.project(rim[:2], rim[2])
    return dict(uv=uv.tolist(), xyz_m=xyz.tolist(), simulated=True)


class SimulationView:
    """Observe the physics engine only. The policy receives simulator images separately."""

    def __init__(self, station, renderer):
        self.station = station
        self.renderer = renderer
        self.cancelled = station.sim_cancel
        self.deadline = None
        self.sim_time = 0.0

    def draw(self, sim, flow):
        if self.cancelled.is_set():
            raise RuntimeError("Simulation cancelled")
        source = snap(self.renderer, sim.d, "head_camera", flow)
        # Give the dashboard its own 640 × 480 frame, valid after the GL context closes.
        rgb = cv2.resize(source, (640, 480), interpolation=cv2.INTER_AREA)
        target = rim_target(sim, rgb.shape)
        self.station.camera.image = rgb
        self.station.update(target=target, sim_time_s=float(sim.d.time))

    def frame(self, sim, info, flow):
        # Follow MuJoCo time at 1x. A late render never creates a backlog
        # of frames to play at accelerated speed.
        now = time.monotonic()
        dt = sim.d.time - self.sim_time
        self.sim_time = sim.d.time
        self.deadline = now if self.deadline is None else max(now, self.deadline + dt)
        if self.cancelled.wait(self.deadline - now):
            raise RuntimeError("Simulation cancelled")
        self.draw(sim, flow)
        self.station.update(step=info["action"])

    def deciding(self, episode):
        self.draw(episode.sim, episode.bench.flow)
        index = len(episode.policy.history)
        count = len(episode.policy.commands)
        self.decision_start = time.monotonic()
        self.station.event("deciding", f"Motion paused while GPT-6.3 chooses action {index + 1} of {count}.",
                           step=STAGES[episode.stage - 1][1], progress=index / count,
                           current_stage=episode.stage)

    def selected(self, episode, cmd):
        if self.cancelled.is_set():
            raise RuntimeError("Simulation cancelled")
        elapsed = time.monotonic() - self.decision_start
        self.station.event("simulating", f"GPT-6.3 selected {cmd.replace('_', ' ')} in {elapsed:.1f} s.")
        # The simulation clock did not advance while the policy was deciding.
        self.sim_time = episode.sim.d.time
        self.deadline = time.monotonic()


def run_gpt(station, episode, stage):
    # Use one EGL context for the policy and the dashboard. Closing a second
    # renderer while the head camera is current can invalidate its framebuffer.
    with mj.Renderer(episode.sim.m, 720, 960) as renderer:
        observer = SimulationView(station, renderer)
        episode.observer = observer
        report = episode.run(through=stage, renderer=renderer)[-1]
        observer.draw(episode.sim, episode.bench.flow)
        return report


class CoffeeView:
    """Local simulation only. Never write to the operator's head camera buffer."""

    def __init__(self, renderer, cancelled, publish):
        self.renderer = renderer
        self.cancelled = cancelled
        self.publish = publish
        self.deadline = time.monotonic()
        self.pose_camera = camera([0.12, -0.10, 0.91], 1.48, 147, -12)

    def check(self):
        if self.cancelled.is_set():
            raise InterruptedError("Simulation stopped")

    def deciding(self, episode):
        self.check()

    def selected(self, episode, cmd):
        self.check()

    def frame(self, sim, info, flow):
        self.check()
        stage = info.get("stage")
        cam = view(stage) if stage else self.pose_camera
        image = snap(self.renderer, sim.d, cam, flow)
        self.cancelled.wait(max(0.0, self.deadline - time.monotonic()))
        self.check()
        self.deadline = time.monotonic() + 0.04
        label = f"{stage}/5 · " if stage else "Right arm · "
        self.publish(cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA),
                     label + info["action"])


def run_coffee(action, folder, cancelled, publish):
    """Run one isolated right-arm pose transition or a local coffee sequence."""
    if action in ("initial", "rest"):
        from real_motion import INITIAL_RIGHT, REST_RIGHT

        # Right side of the team's right_inicial and right_descanso presets.
        initial = INITIAL_RIGHT
        arm, hand = ARM["right"], HAND["right"]
        sim = Sim()
        folded = 0.80 * CLOSE
        clear = REST_RIGHT.copy()
        clear[:2] -= 0.20
        waypoints = [(REST_RIGHT, folded), (clear, folded), (initial, folded), (initial, np.zeros(7))]
        if action == "rest":
            waypoints.reverse()
        sim.q[arm], sim.q[hand] = waypoints[0]
        sim.d.qpos[:43] = sim.q
        mj.mj_forward(sim.m, sim.d)
        with mj.Renderer(sim.m, 480, 640) as renderer:
            observer = CoffeeView(renderer, cancelled, publish)
            def draw(s):
                if s.steps % 20 == 0:
                    observer.frame(s, {"action": f"Moving to {action} pose"}, None)
            sim.hook = draw
            for goal, fingers in waypoints[1:]:
                start, grip = sim.q[arm].copy(), sim.q[hand].copy()
                steps = 1200 if np.max(np.abs(goal - start)) > 0.4 else 500
                for i in range(steps):
                    t = min_jerk((i + 1) / steps)
                    sim.q[arm] = start + (goal - start) * t
                    sim.q[hand] = grip + (fingers - grip) * t
                    sim.step()
            sim.wait(0.4)
            error = np.max(np.abs(sim.d.qpos[29:43] - sim.q[29:43]))
            if not np.isfinite(error) or error > 0.14:
                raise RuntimeError(f"Simulated pose missed its target by {error:.3f} rad")
        return f"Simulated {action} pose reached."

    from run import Episode

    episode = Episode(folder / f"simulation-{time.time_ns()}", "local")
    with mj.Renderer(episode.sim.m, 720, 960) as renderer:
        episode.observer = CoffeeView(renderer, cancelled, publish)
        episode.run(through=action, renderer=renderer)
    return f"Simulation complete · {STAGES[action - 1][1]}"
