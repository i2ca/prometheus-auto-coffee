"""Compute and check a left-hand Dex3 opposed tripod grasp in an offline copy.

Run from the repository root with .venv/bin/python fit_grasp.py.
The copy is used only to measure signed distances and contact Jacobians.
No live object state is modified by this script.
"""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from engine import HAND, build, rot


def fit(
    m,
    palm="left_wrist_yaw_link",
    kettle="chaleira",
    handle="chaleira_alca_v",
    preload=19.0,
    kp=12.0,
):
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    wrist = d.body(palm)
    origin = wrist.xpos.copy()
    rot_w = wrist.xmat.reshape(3, 3).copy()
    obj_quat = np.roll(Rotation.from_matrix(rot_w @ rot("z", 90)).as_quat(), 1)
    handle_id = m.geom(handle).id
    handle_x = m.geom_pos[handle_id, 0]
    pot = d.joint(kettle + "_livre").qpos
    pot[3:] = obj_quat
    coll = [
        i
        for i, b in enumerate(m.geom_bodyid)
        if m.body(b).name.startswith("left_") and m.geom_contype[i]
    ]
    tips = [
        next(i for i in coll if m.body(m.geom_bodyid[i]).name == "left_hand_" + n + "_link")
        for n in ("thumb_2", "index_1", "middle_1")
    ]
    obstacles = [
        i
        for i, b in enumerate(m.geom_bodyid)
        if b == m.body(kettle).id and m.geom_contype[i] and i != handle_id
    ]
    finger = HAND["left"]
    body_id = m.body(palm).id
    proximal = [i for i in coll if m.geom_bodyid[i] >= body_id and i not in tips]

    def set_pose(v):
        d.qpos[finger] = v[3:]
        offset = np.array([-v[0], handle_x - v[1], v[2]])
        pot[:3] = origin - rot_w @ offset
        mj.mj_fwdPosition(m, d)
        return offset

    def gap(i, j, u=None):
        return mj.mj_geomDistance(m, d, i, j, 0.1, u)

    seed = np.array([0.116, -0.068, 0.14, 0, 0.1, 0.86, -0.8, -1.23, -0.8, -1.23])
    lo = [0.087, -0.11, 0.124, -0.3, -0.67, 0.1, -1.55, -1.70, -1.55, -1.70]
    hi = [0.142, -0.04, 0.153, 0.3, 0.98, 1.70, -0.1, -0.1, -0.1, -0.1]
    # Face the thumb against the other two fingertips.
    t = rot_w @ np.array([np.cos(0.5), np.sin(0.5), 0])
    wanted = np.array([t, -t, -t])

    def residual(v):
        set_pose(v)
        u = np.zeros(6)
        r = []
        for k, i in enumerate(tips):
            distance = gap(i, handle_id, u)
            r.append(1000 * (distance - 0.0002))
            r.extend(3 * ((u[3:] - u[:3]) / (distance + 1.0e-15) - wanted[k]))
        r.extend(200 * min(gap(i, j) - 0.005, 0.0) for i in tips for j in obstacles)
        r.extend(400 * min(gap(i, handle_id) - 0.002, 0.0) for i in proximal)
        r.extend((v - seed) * [20, 20, 50, 0.5, 0.25, 0.22, 0.5, 0.25, 0.5, 0.25])
        return r

    result = least_squares(residual, seed, bounds=(lo, hi), max_nfev=75, ftol=1e-6, diff_step=2e-5)
    offset = set_pose(result.x)
    tau = np.zeros(m.nv)
    u = np.zeros(6)
    for g, f in zip(tips, [preload, -0.5 * preload, -0.5 * preload]):
        gap(g, handle_id, u)
        force = rot_w @ np.array([f * np.cos(0.24), f * np.sin(0.24), 0])
        mj.mj_applyFT(m, d, force, np.zeros(3), u[:3], int(m.geom_bodyid[g]), tau)
    print("offset", offset)
    print("finger shape", result.x[3:])
    print("pinch target", result.x[3:] + tau[finger] / kp)
    print(
        "clearance from body and handle crosspieces",
        min(gap(i, j) for i in coll for j in obstacles),
    )
    print("gaps", [gap(i, handle_id) for i in tips])


if __name__ == "__main__":
    fit(build())
