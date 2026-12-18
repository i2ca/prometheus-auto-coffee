"""MuJoCo framebuffers for policy inputs and recording the simulation."""

import numpy as np

from engine import mj


def camera(look, dist, az, el):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = look
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    return cam


def view(stage):
    return camera([0.21, 0.0, 0.966], 1.21, 166 if stage < 3 else -164, -18)


def detail(stage):
    return {
        1: camera([0.318, -0.18, 0.892], 0.50, 133, -29),
        2: camera([0.312, -0.066, 0.86], 0.49, 144, -9),
        3: camera([0.251, 0.226, 0.84], 0.38, -72, -25),
        4: camera([0.330, 0.209, 0.98], 0.69, -129, -22),
        5: camera([0.347, 0.016, 0.968], 0.48, 178, -12),
    }[stage]


def plot(scene, shape, size, pos, color, rotation=None, endpoint=None):
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mat = (rotation if rotation is not None else np.eye(3)).ravel()
    mj.mjv_initGeom(
        g, shape, np.array(size, dtype=float), np.array(pos), mat, np.array(color, dtype="f")
    )
    if endpoint is not None:
        mj.mjv_connector(g, shape, size[0], np.array(pos), np.array(endpoint))


def liquid(scene, d, flow):
    if not flow:
        return
    cup = d.body("copo")
    filt = d.body("coador")
    if flow["flow_ml_s"] > 0.01:
        start = np.array(flow["spout_m"])
        vel = np.array(flow["jet_velocity_m_s"])
        height = start[2] - filt.xpos[2] - 0.185
        if height > 0:
            t = (vel[2] + np.sqrt(vel[2] ** 2 + 19.62 * height)) / 9.81
            last = start
            for u in np.linspace(t / 12, t, 12):
                pt = start + u * vel - [0, 0, 4.905 * u * u]
                size = 0.0028 * (min(flow["flow_ml_s"] / 24.0, 1.0)) ** 0.35
                plot(
                    scene,
                    mj.mjtGeom.mjGEOM_CAPSULE,
                    [size] * 3,
                    last,
                    [0.15, 0.72, 1.0, 0.95],
                    endpoint=pt,
                )
                last = pt
    if flow["filter_ml"] > 0.1:
        plot(
            scene,
            mj.mjtGeom.mjGEOM_CYLINDER,
            [0.032, 0.002, 0],
            filt.xpos + [0, 0, 0.182 + 0.018 * (flow["filter_ml"] / 85)],
            [0.135, 0.046, 0.016, 1.0],
        )
        start = filt.xpos + [0, 0, 0.135]
        end = start.copy()
        end[2] = cup.xpos[2] + 0.076
        if flow["receiver_ml"] > 0:
            plot(
                scene,
                mj.mjtGeom.mjGEOM_CAPSULE,
                [0.0017, 0, 0],
                start,
                [0.32, 0.105, 0.023, 1.0],
                endpoint=end,
            )
    if flow["receiver_ml"] > 0:
        h = flow["receiver_ml"] * 1e-6 / (np.pi * 0.036**2)
        R = cup.xmat.reshape(3, 3)
        plot(
            scene,
            mj.mjtGeom.mjGEOM_CYLINDER,
            [0.036, h / 2, 0],
            cup.xpos + R @ [0, 0, 0.006 + h / 2],
            [0.21, 0.061, 0.014, 1.0],
            R,
        )


def snap(renderer, d, cam, flow=None):
    renderer.update_scene(d, camera=cam)
    if flow:
        liquid(renderer.scene, d, flow)
    return renderer.render()
