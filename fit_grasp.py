"""Fit the left Dex3 around the vertical kettle handle in an offline MuJoCo copy.

Run .venv/bin/python fit_grasp.py from the repository root. This checks the
unloaded wrap geometry. Verify the approach and the loaded grasp in simulation.
"""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from engine import HAND, build, rot
from skills import PRELOAD


def fit(m, palm="left_wrist_yaw_link", kettle="chaleira", handle="chaleira_alca_v"):
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    wrist = d.body(palm)
    origin = wrist.xpos.copy()
    rot_w = wrist.xmat.reshape(3, 3).copy()
    pot = d.joint(kettle + "_livre").qpos
    handle_id = m.geom(handle).id
    handle_y = 1000 * m.geom_pos[handle_id, 0]  # Kettle faces +Y in the scene.
    finger = HAND["left"]
    hand = [
        i
        for i, b in enumerate(m.geom_bodyid)
        if m.geom_contype[i] and (b == wrist.id or m.body(b).name.startswith("left_hand_"))
    ]
    # The wrist and palm share a body. Only the palm mesh should touch the handle.
    palm_mesh = m.mesh("left_hand_palm_link").id
    contacts = {"palm": next(i for i in hand if m.geom_dataid[i] == palm_mesh)}
    for link in ("thumb_2", "middle_0", "middle_1", "index_0", "index_1"):
        body = m.body(f"left_hand_{link}_link").id
        contacts[link] = next(i for i in hand if m.geom_bodyid[i] == body)
    obstacles = [
        i
        for i, b in enumerate(m.geom_bodyid)
        if b == m.body(kettle).id and m.geom_contype[i] and i != handle_id
    ]

    def set_pose(v):
        # Keep the wrist fixed in the offline model and express the kettle in
        # that frame. Return the wrist offset from the kettle in scene axes.
        x, y, z, yaw = v[:4]
        d.qpos[finger] = v[4:]
        r = rot("z", yaw)
        offset = (np.array([0, handle_y, z]) - r @ [x, y, 0]) * 0.001
        pot[:3] = origin - rot_w @ r.T @ offset
        pot[3:] = np.roll(Rotation.from_matrix(rot_w @ r.T @ rot("z", 90)).as_quat(), 1)
        mj.mj_fwdPosition(m, d)
        return offset

    def gap(i, j):
        return 1000 * mj.mj_geomDistance(m, d, i, j, 0.08, None)

    # Handle XY in the wrist frame and wrist height above the kettle base (mm),
    # wrist yaw (degrees), then thumb, middle and index joint angles (radians).
    seed = np.array([100, -25, 144, -18, 0, 0.45, 1.72, -1.45, -1.57, -1.45, -1.65])
    lower, upper = m.jnt_range[finger].T
    bounds = (np.r_[80, -110, 136, -55, lower], np.r_[150, -21, 149, 45, upper])
    weights = np.array([0.035, 0.04, 0.025, 0.008, 0.7, 0.4, 0.5, 0.4, 0.4, 0.4, 0.4])

    def residual(v):
        set_pose(v)
        # Bring all six surfaces close before preload, keeping the fingers
        # clear of the body, lid and both horizontal parts of the handle.
        errors = [gap(i, handle_id) - 0.15 for i in contacts.values()]
        for i in hand:
            errors.append(1.5 * min(gap(i, handle_id), 0))
            errors.extend(1.5 * min(gap(i, j) - 1.7, 0) for j in obstacles)
        return np.r_[errors, (v - seed) * weights]

    result = least_squares(residual, seed, bounds=bounds, max_nfev=100, diff_step=1e-5)
    if not result.success:
        raise RuntimeError(result.message)
    offset = set_pose(result.x)
    shape = result.x[4:]
    target = shape + PRELOAD
    gaps = {name: gap(i, handle_id) for name, i in contacts.items()}
    clearance = {m.geom(j).name: min(gap(i, j) for i in hand) for j in obstacles}
    print("Wrist offset (m)", offset)
    print("Wrist yaw (deg)", result.x[3])
    print("Unloaded hand (rad)", shape)
    print("Loaded PD target (rad)", target)
    print("Handle gaps (mm)", {k: round(v, 4) for k, v in gaps.items()})
    print("Minimum clearances (mm)", {k: round(v, 4) for k, v in clearance.items()})
    if np.any((target < lower) | (target > upper)):
        raise ValueError("Loaded hand target exceeds a joint limit.")
    if (
        min(gap(i, handle_id) for i in hand) < 0
        or max(gaps.values()) > 0.3
        or min(clearance.values()) < 1.7
    ):
        raise ValueError("The fit does not seat all six surfaces with sufficient clearance.")
    return offset, result.x[3], shape, target


if __name__ == "__main__":
    fit(build())
