"""Live 3D display isolated from the physics state used for control."""

from time import monotonic, sleep
from unicodedata import normalize

from camera import liquid, view
from engine import mj


class Window:
    def __init__(self, sim):
        from mujoco import viewer

        self.shadow = mj.MjData(sim.m)
        self.handle = viewer.launch_passive(
            sim.m, self.shadow, show_left_ui=False, show_right_ui=False
        )
        self.deadline = monotonic()
        with self.handle.lock():
            cam = view(1)
            for attr in ("lookat", "distance", "azimuth", "elevation"):
                setattr(self.handle.cam, attr, getattr(cam, attr))

    def update(self, sim, info, flow):
        if not self.handle.is_running():
            raise InterruptedError("The simulation window was closed.")
        with self.handle.lock():
            self.shadow.qpos[:] = sim.d.qpos
            self.shadow.qvel[:] = sim.d.qvel
            self.shadow.time = sim.d.time
            mj.mj_forward(sim.m, self.shadow)
            scn = self.handle.user_scn
            scn.ngeom = 0
            liquid(scn, self.shadow, flow)
        label = f"Prometheus   |   {info['stage']}/5   |   {info['action']}\n{info['metric']}"
        self.handle.set_texts(
            (None, None, normalize("NFKD", label).encode("ascii", "ignore").decode(), None)
        )
        self.handle.sync()
        sleep(max(0.0, self.deadline - monotonic()))
        self.deadline = max(monotonic(), self.deadline) + 0.04

    def close(self):
        self.handle.close()
