"""Locate starting landmarks and measure mug placement in the head image."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import head_vision
from gpt_cli import dump
from kettle_switch import BUTTON_OFFSET_M
from mug_depth import estimate_support_plane
from real_motion import check_pose, unchanged
from real_projection import D435iCamera
from rim_fit import refine
from robot_signals import Frame, State

# Dimensions of the support below the calibrated filter rim. Both circles
# share an axis. Only the camera supplies the location of that axis.
STAND_HEIGHT_M = 0.005
STAND_RADIUS_M = 0.040
# At setup the kettle is seated with the handle at its calibrated heading.
# The button follows the handle during pouring. Only the initial observation
# establishes the original base location for the return motion.
SWITCH_TO_BASE_M = -np.array([*BUTTON_OFFSET_M, 0.0])

# Increase shadow contrast for the edge fit on the dark kettle lid. Apply the
# same monotonic transform to every RGB channel without changing any pixels'
# coordinates. Astra still sees the original, unmodified exposure.
_EDGE_LUT = np.rint(255 * np.sqrt(np.arange(256) / 255)).astype(np.uint8)


@dataclass(frozen=True)
class TableObservation:
    """One initial exposure and its gravity-aligned table coordinates."""

    frame: Frame
    state: State
    offset_m: float
    basis: np.ndarray
    correction: np.ndarray

    def aligned(self, camera: D435iCamera):
        # Correct camera rays about the optical center before changing axes.
        return replace(
            camera,
            position=self.basis.T @ camera.position,
            rotation=self.basis.T @ self.correction @ camera.rotation,
        )


def observe_table(robot):
    observation = robot.observe()
    frame, state = observation.frame, observation.state
    issues = robot.planning_issues(frame, state is not None)
    if issues:
        raise RuntimeError(". ".join(issues))
    if state is None or not state.ready:
        raise RuntimeError("Bench localization requires live, ready robot telemetry")
    check_pose(state, initial_pose=True, check_support=True)
    surface = estimate_support_plane(frame, robot.projector(state.q, frame), state.rpy)
    basis = Rotation.align_vectors([surface["up"]], [[0., 0., 1.]])[0].as_matrix()
    return TableObservation(frame, state, surface["offset_m"], basis, np.asarray(surface["correction"]))


def locate(robot, table, kinds, directory, cancelled, *, report=None) -> dict[str, np.ndarray]:
    """Return requested landmark origins in table axes, in meters, with Z = 0.

    Use the measured table height and calibrated feature dimensions in
    head_vision for projection. No estimates survive an unsuccessful fit.
    """
    kinds = tuple(kinds)
    if not kinds:
        return {}
    if not set(kinds) <= {"grounds", "lid", "switch"} or len(set(kinds)) != len(kinds):
        raise ValueError("Expected distinct bench landmarks")
    if cancelled.is_set():
        raise InterruptedError("Bench localization cancelled")
    frame, state = table.frame, table.state
    camera = table.aligned(robot.projector(state.q, frame))
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    dump(
        folder / "observation.json",
        dict(
            timestamp=frame.timestamp,
            sensor=frame.sensor,
            waist_rad=state.q[12:15].tolist(),
            table_z_m=table.offset_m,
            table_normal=table.basis[:, 2].tolist(),
        ),
    )
    reply = head_vision.request(frame.rgb, kinds, folder, cancelled=cancelled)
    edges = _EDGE_LUT[frame.rgb]
    estimates = {}
    for kind in kinds:
        if cancelled.is_set():
            raise InterruptedError("Bench localization cancelled")
        estimates[kind] = head_vision.measure(
            edges, kind, reply, camera, table.offset_m, switch_mount="handle_top"
        )
    current = robot.body.read()
    if cancelled.is_set() or not current.ready:
        raise InterruptedError("Bench localization interrupted")
    unchanged(state, current)
    dump(folder / "estimate.json", estimates)
    if report is not None:
        report(estimates)
    return {kind: np.array([*value["xy_m"], 0.0]) for kind, value in estimates.items()}


def placement(camera, rgb, bench, grounds, seed, *, supported):
    """Compare the visible mug rim to the filter axis at the seated rim height.

    The original Astra seed and the edge-aligned axis are distinct. Project
    them with the current camera pose. A missing fit is never zero error.
    """
    xy = np.asarray(grounds[:2])
    base_z = bench.table_z_m + STAND_HEIGHT_M
    rim_z = base_z + bench.mug_height_m
    radius = bench.mug_diameter_m / 2
    margin = STAND_RADIUS_M - radius

    def project(points):
        return camera.project(points, rim_z)

    result = dict(
        astra_uv=camera.project(seed["raw_xy_m"], seed["plane_z_m"]).tolist(),
        filter_uv=camera.project(xy, seed["plane_z_m"]).tolist(),
        base_uv=camera.project(xy, base_z).tolist(),
        target_uv=project(xy).tolist(),
        target_xy_mm=(1000 * xy).round(2).tolist(),
        margin_mm=round(1000 * margin, 2),
        mug_uv=None,
        error_xy_mm=None,
        error_mm=None,
        centered=False,
    )
    if not supported:
        result["reason"] = "Waiting for an upright mug on the filter stand."
        return result
    try:
        center, support = refine(rgb, xy, radius, project)
    except ValueError as exc:
        result["reason"] = str(exc)
        return result
    delta = center - xy
    distance = float(np.linalg.norm(delta))
    result.update(
        mug_uv=project(center).tolist(),
        rim_support=round(support, 3),
        error_xy_mm=(1000 * delta).round(2).tolist(),
        error_mm=round(1000 * distance, 2),
        # Include a center exactly on the margin despite meter conversion.
        centered=bool(distance <= margin or np.isclose(distance, margin, rtol=0, atol=1e-12)),
    )
    return result
