"""Private Isaac Sim 5.0 plant. Run only via the adapter's inherited socket pair.

The only inputs after constructing the scene are bounded joint targets,
arm feedforward torques, stop and shutdown. No task names or policy code.
"""

import select
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import isaac_transport as wire


def _pinhole(stage, path, xyz, rotation, focal_px):
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation

    lens = UsdGeom.Camera.Define(stage, path)
    lens.CreateHorizontalApertureAttr().Set(20.0)
    lens.CreateVerticalApertureAttr().Set(11.25)
    lens.CreateFocalLengthAttr().Set(focal_px * 20.0 / 640)
    lens.CreateClippingRangeAttr().Set(Gf.Vec2f(0.025, 10))
    lens.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    lens.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(w), float(x), float(y), float(z))
    )
    return path


def camera_paths(stage, torso, mount, front):
    """ROS optical axes to USD camera axes. The second camera never enters policy."""
    rot = np.array(mount["R_camera_tronco"]).T
    position = -rot @ np.array(mount["t_camera_tronco"])
    head = _pinhole(
        stage,
        torso + "/CoffeeHead",
        position,
        rot @ np.diag([1, -1, -1]),
        mount["intrinsics"]["fx"],
    )
    if not front:
        return [head]
    eye = np.array([1.42, 0.0, 0.81])
    axis = eye - np.array([0.19, 0, 0.185])
    axis /= np.linalg.norm(axis)
    right = np.array([0.0, 1.0, 0.0])
    orient = np.column_stack([right, np.cross(axis, right), axis])
    return [head, _pinhole(stage, "/World/CoffeeFront", eye, orient, 410.0)]


class Cameras:
    def __init__(self, stage, torso, cfg):
        import omni.replicator.core as rep
        from pxr import UsdLux

        dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
        dome.CreateIntensityAttr().Set(900.0)
        light = UsdLux.DistantLight.Define(stage, "/World/Key")
        light.CreateIntensityAttr().Set(1700.0)
        light.AddRotateXYZOp().Set((15.0, -32.0, 10.0))
        self.products = []
        self.colors = []
        for path in camera_paths(stage, torso, cfg["mount"], cfg["front"]):
            product = rep.create.render_product(path, (640, 360))
            self.products.append(product)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            rgb.attach([product.path])
            self.colors.append(rgb)
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cpu")
        self.depth.attach([self.products[0].path])

    def capture(self):
        colors = [np.asarray(a.get_data()) for a in self.colors]
        depth = np.asarray(self.depth.get_data()).squeeze()
        if depth.shape != wire.SHAPE or any(c.shape[:2] != wire.SHAPE for c in colors):
            return None
        if not np.any(np.isfinite(depth) & (depth > 0)) or any(
            not c[:, :, :3].any() for c in colors
        ):
            return None
        return colors[0][:, :, :3], depth, colors[1][:, :, :3] if len(colors) > 1 else None


class Commands:
    """The plant holds only while commands are fresh. A stop survives all later packets."""

    def __init__(self, cfg):
        self.watchdog = cfg["watchdog"]
        self.writable = cfg["writable"]
        self.target = np.array(cfg["rest"], float)
        self.gravity = self.stamp = None
        self.hands = 0
        self.bench_requested = False
        self.reason = ""

    def latch(self, q, reason):
        if not self.reason:
            self.reason = reason or "Stopped"
            # No actuator stream to replace during observation. Keep the
            # rest regulator and all uncommanded joints as they were.
            if self.stamp is None:
                return
            self.target[12] = q[12]
            self.target[15:22] = q[15:22]
            self.target[29:36] = q[29:36]
            if self.hands:
                self.target[36:] = q[36:]
            if self.hands == 2:
                self.target[22:29] = q[22:29]
            self.gravity = np.zeros(14)

    def accept(self, msg, now, measured):
        if "stop" in msg:
            self.latch(measured, msg["stop"])
        if self.reason:
            return
        if msg == {"connect_bench": True} and self.writable:
            # A bench connection is not a servo command or a lease renewal.
            self.bench_requested = True
            return
        stamp = msg["stamp"]
        if (
            not self.writable
            or not 0 <= now - stamp < self.watchdog
            or (self.stamp is not None and not 0 < stamp - self.stamp < self.watchdog)
        ):
            self.latch(measured, "Missing or stale Isaac Sim command")
            return
        q = np.array(msg["q"], float)
        tau = np.array(msg["gravity"], float)
        hands = msg.get("hands", 0)
        if (
            q.shape != (43,)
            or tau.shape != (14,)
            or not np.isfinite(np.r_[q, tau]).all()
            or tau[5] != 0
            or hands not in (0, 1, 2)
        ):
            self.latch(measured, "Invalid Isaac Sim command")
            return
        self.target, self.gravity, self.stamp = q, tau, stamp
        self.hands = max(self.hands, hands)

    def poll(self, channel, measured):
        while select.select([channel], [], [], 0)[0]:
            msg = wire.receive(channel)
            if msg.get("close"):
                return False
            self.accept(msg, time.monotonic(), measured)
        if self.stamp is not None and time.monotonic() - self.stamp >= self.watchdog:
            self.latch(measured, "Isaac Sim command watchdog expired")
        return True


def run_plant(cfg, channel, images, app):
    from isaacsim.core.api import World
    from omni.physx import get_physx_interface

    from isaac_arm import Arm
    from isaac_scene import build_props
    from isaac_sensors import Sensors

    dt = 1 / cfg["physics_hz"]
    world = World(
        stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=0.02, backend="numpy", device="cpu"
    )
    # Keep the PhysX transforms in Fabric for RTX. Serializing the entire
    # articulation into USD at every substep can starve the 50 Hz servo.
    world.get_physics_context().enable_fabric(True)
    stage = world.stage
    paths = build_props(
        stage, Path(cfg["objects"]), cfg["cup"], cfg["filter_xy"], cfg["kettle"], cfg["table_z"]
    )
    commands = Commands(cfg)
    arm = Arm(stage, Path(cfg["robot"]), commands.target)
    paths["robot"] = arm.path
    cameras = Cameras(stage, arm.torso_path, cfg)
    sensors = Sensors(stage, paths, dt)
    physx = get_physx_interface()
    world.reset()
    arm.initialize()
    tick = 0

    def advance():
        nonlocal tick
        for _ in range(cfg["physics_hz"] // 50):
            arm.apply(commands.target, commands.gravity)
            world.step(render=False)
            sensors.tick()
        tick += 1
        return arm.state()

    try:
        # Warm shader caches and require valid camera exposures before exposing
        # the station. No controller is attached during this settle interval.
        valid = 0
        while app.is_running() and (valid < 5 or tick < 25):
            q, dq, tau = advance()
            world.render()
            valid = valid + 1 if cameras.capture() is not None else 0
            if not commands.poll(channel, q):
                return
        started = next_step = next_image = time.monotonic()
        start_tick = tick
        bench_connected = False
        print("Isaac Sim coffee station ready", flush=True)
        while app.is_running() and commands.poll(channel, q):
            if commands.bench_requested and not bench_connected and not commands.reason:
                bench_connected = True
                if cfg["preboiled"]:
                    try:
                        sensors.prepare_kettle()
                    except ValueError as exc:
                        # Preserve the hold and report the actual cold reading.
                        print(f"Kettle preparation unavailable: {exc}")
            q, dq, tau = advance()
            pose = physx.get_rigidbody_transformation(arm.path + "/pelvis")
            if not pose.get("ret_val"):
                raise RuntimeError("No measured pelvis IMU")
            imu = np.roll(pose["rotation"], 1)
            wire.send(
                channel,
                dict(
                    stamp=time.monotonic(),
                    time=tick / 50,
                    q=q.tolist(),
                    dq=dq.tolist(),
                    tau=tau.tolist(),
                    imu=imu.tolist(),
                    pressure=sensors.pressure().tolist(),
                    bench=sensors.read(),
                    bench_connected=bench_connected,
                    stopped=bool(commands.reason),
                    reason=commands.reason,
                ),
            )
            now = time.monotonic()
            if now >= next_image:
                world.render()
                frame = cameras.capture()
                if frame is not None:
                    wire.send_frame(images, *frame, exposure=now)
                next_image = max(next_image + 1 / cfg["camera_fps"], now)
            if (tick - start_tick) % 1500 == 0:
                elapsed = time.monotonic() - started
                print(f"PhysX {(tick - start_tick) / 50:.0f} s in {elapsed:.1f} s wall time")
            next_step = max(next_step + 0.02, time.monotonic() - 0.02)
            time.sleep(max(0, next_step - time.monotonic()))
    finally:
        sensors.close()
        world.stop()


def main():
    channel, images = [socket.socket(fileno=int(fd)) for fd in sys.argv[1:]]
    sys.argv = sys.argv[:1]
    app = None
    try:
        cfg = wire.receive(channel)
        from isaacsim import SimulationApp

        from robot_limits import session_limits

        app = SimulationApp(
            dict(
                headless=True,
                renderer="RayTracedLighting",
                multi_gpu=False,
                width=640,
                height=360,
                anti_aliasing=0,
                disable_viewport_updates=True,
            )
        )
        images.settimeout(cfg["watchdog"])
        # The controller caps every torque command. The worker also supplies
        # resting gravity support before the controller sends its first packet.
        with session_limits({"motor": {"gravity_nm": cfg["gravity_nm"]}}):
            run_plant(cfg, channel, images, app)
    except BaseException as exc:
        traceback.print_exc()
        try:
            wire.send(channel, {"error": f"{type(exc).__name__}: {exc}"})
        except OSError:
            pass
        raise
    finally:
        channel.close()
        images.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
