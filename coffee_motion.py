"""MuJoCo motion port for the full coffee scene. No model calls in the servo."""

from copy import copy
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from coffee_capabilities import COFFEE
from engine import CLOSE, HAND, OPEN, TABLE, mj
from motion_control import Replan, resolve_target
from task_machine import Blocked


class CoffeeMotion:
    def __init__(self, session, task):
        self.session, self.task = session, task
        self.sim, self.bench = session.sim, session.bench
        self.origins = {
            "table": np.array([0.0, 0.0, TABLE]),
            "serve": np.array([*session.goal, TABLE]),
        }
        self.origins.update(
            {
                k: np.array([*v, TABLE])
                for k, v in session.landmarks.items()
                if k in ("mug", "grounds", "lid", "switch")
            }
        )
        self.capabilities = replace(COFFEE, frames=tuple(self.origins))
        allowed = session.options.get("primitives")
        if allowed is not None:
            self.capabilities = self.capabilities.restrict(allowed)
        self.settled = False

    def origin(self, frame):
        return self.origins[frame]

    def wrist(self, side):
        return self.sim.pose(side)

    def verified(self):
        return self.session.verified(self.task)

    def _feedback(self):
        b = self.bench
        return dict(
            right_fingers_on_mug=int(b.fingers("right", "copo")),
            left_fingers_on_handle=int(b.grip.fingers),
            left_wrap=bool(b.grip.wrapped),
            mug_supported=bool(b.has("copo", "mesa") or b.has("copo", "coador")),
            kettle_supported=bool(b.has("chaleira", "base_eletrica")),
            heater_on=bool(b.heat.on),
            boiled=bool(b.boiled),
            drained=bool(b.water.filter_ml < 0.05),
            liquid_received_ml=round(b.water.receiver_ml, 2),
            flow_ml_s=round(b.flow.get("flow_ml_s", 0), 2),
        )

    def observe(self):
        def wrist_reading(side, measured):
            p, r = self.sim.pose(side, measured=measured)
            return dict(
                xyz_mm=np.round((p - self.origin("table")) * 1000, 3).tolist(),
                rpy_deg=np.round(Rotation.from_matrix(r).as_euler("xyz", degrees=True), 3).tolist(),
            )

        data = dict(
            wrist={
                s: dict(
                    measured=wrist_reading(s, True),
                    target=wrist_reading(s, False),
                    hand_target_rad=self.sim.q[HAND[s]].tolist(),
                    hand_limits_rad=self.sim.m.jnt_range[HAND[s]].tolist(),
                )
                for s in HAND
            },
            order="waist, left arm, left Dex3, right arm, right Dex3",
            q_rad=np.round(self.sim.d.qpos[12:43], 5).tolist(),
            dq_rad_s=np.round(self.sim.d.qvel[12:43], 5).tolist(),
            sensors=self._feedback(),
            frame_convention="Stored detections projected to table Z=0, not object tracking. lid is original kettle base XY. serve is the requested pickup point.",
            origins_mm={
                k: np.round((v - self.origin("table")) * 1000, 3).tolist()
                for k, v in self.origins.items()
            },
        )
        if self.task.id == "pick_up_mug":
            # An affordance calibration, independent of the trajectory, timing and number
            # of actions. It is not possible to infer this wrist offset from RGB alone.
            data["calibration"] = dict(
                object="Upright cylinder, diameter 80 mm, rim height 89 mm.",
                right_tool="At RPY [0,0,0] the center of the opposing fingertips is "
                "110 mm forward and 58 mm left of the wrist, at wrist height. "
                "The open hand admits the cylinder from +Y relative to the wrist. "
                "Allow clearance above the rim before descending beside the cylinder. At low wrist Z the lateral reach is limited. Keep Y above -290 mm in table coordinates near the work surface.",
                right_open_rad=OPEN.tolist(),
                right_full_flexion_rad=CLOSE.tolist(),
                usable_flexion="The 80 mm test cylinder fits at about 76–78 percent of full flexion, "
                "measured from zero radians. All joints use the same scale.",
                checks="Grasp around mid-height, wrist clearance above table at least 46 mm. "
                "Check current hand image before closure. Verify opposing contacts before "
                "lifting. Lift >50 mm and remain stable >0.4 s. Keep fingers closed.",
            )
        return self.session.frame(), data

    def _grasp(self):
        b = self.bench
        if not (
            any(b.has(f"right_hand_thumb_{i}_link", "copo") for i in range(3))
            and b.fingers("right", "copo") >= 2
        ):
            raise Blocked("Opposing grasp contact required on the mug")

    def _bounds(self, cmd, target):
        current, orientation = self.wrist(cmd.side)
        if target.rotation is not None:
            angle = Rotation.from_matrix(target.rotation @ orientation.T).magnitude()
        elif target.trajectory:
            angle = np.deg2rad(abs(cmd.args[17] - cmd.args[16]))
        else:
            angle = 0.0
        if angle > 1.5 * cmd.seconds:
            raise Blocked("Excessive wrist rotation for duration")
        if target.hand is not None:
            if np.max(abs(self.sim.q[HAND[cmd.side]] - target.hand)) > 2.5 * cmd.seconds:
                raise Blocked("Excessive finger displacement for duration")
            lo, hi = self.sim.m.jnt_range[HAND[cmd.side]].T
            if not np.all((lo <= target.hand) & (target.hand <= hi)):
                raise Blocked("Hand command outside joint range")
        if target.position is not None or target.trajectory:
            points = (
                [target.trajectory(t)[0] for t in np.linspace(0, 1, 21)]
                if target.trajectory
                else [target.position]
            )
            previous = current
            for p in points:
                if not (
                    np.isfinite(p).all()
                    and 0.03 <= p[0] <= 0.65
                    and abs(p[1]) <= 0.55
                    and 0.015 <= p[2] - TABLE <= 0.55
                ):
                    raise Blocked("Wrist target outside the simulation workspace")
                if np.linalg.norm(p - previous) > 0.45 * cmd.seconds / len(points):
                    raise Blocked("Excessive wrist displacement for duration")
                previous = p

    def preflight(self, commands, cancelled):
        # Probe the exact IK samples on detached target buffers. The shared model
        # is read-only here. No integration, hook, actuator send or contact change.
        probe = copy(self)
        probe.sim = copy(self.sim)
        probe.sim.ik = mj.MjData(self.sim.m)
        probe.sim.q = self.sim.q.copy()
        probe.sim.jp = self.sim.jp.copy()
        probe.sim.jr = self.sim.jr.copy()
        for i, cmd in enumerate(commands, 1):
            if cancelled.is_set():
                raise InterruptedError("Preflight cancelled")
            if cmd.op in ("hold", "wait_until"):
                continue
            try:
                target = resolve_target(probe, cmd)
                probe._bounds(cmd, target)
                probe.sim.move(
                    cmd.side,
                    target.position,
                    target.rotation,
                    target.hand,
                    sec=cmd.seconds,
                    action=cmd.op,
                    trajectory=target.trajectory,
                    ik_only=True,
                )
            except (ValueError, RuntimeError) as exc:
                raise Replan(f"Command {i} rejected in preflight. {exc}") from exc

    def _guard(self, cmd, target):
        self._bounds(cmd, target)
        b = self.bench
        current, _ = self.wrist(cmd.side)
        if target.hand is not None:
            changes = np.max(abs(self.sim.q[HAND[cmd.side]] - target.hand)) > 1e-6
            if changes and cmd.side == "right":
                if target.position is not None and b.fingers("right", "copo") >= 2:
                    raise Blocked("Set the mug down before changing its grip")
                if not (b.has("copo", "mesa") or b.has("copo", "coador")):
                    # Bounded compliance correction before release. Never open in free space.
                    if self.task.id == "serve_coffee" and not self.settled:
                        self._grasp()
                        self.settled = True
                        self.sim.move(
                            "right", current - [0, 0, 0.001], sec=0.3, action="Settle by 1 mm"
                        )
                    if not (b.has("copo", "mesa") or b.has("copo", "coador")):
                        raise Blocked("Mug unsupported. Release denied.")
            if changes and cmd.side == "left" and not b.has("chaleira", "base_eletrica"):
                raise Blocked("Kettle unsupported. Release denied.")
        if target.position is not None or target.trajectory:
            points = (
                [target.trajectory(t)[0] for t in np.linspace(0, 1, 21)]
                if target.trajectory
                else [target.position]
            )
            if cmd.side == "right":
                if not (b.has("copo", "mesa") or b.has("copo", "coador")) or (
                    self.task.id in ("pick_up_mug", "pick_up_coffee")
                    and max(p[2] for p in points) > current[2] + 0.006
                    and current[2] - TABLE < 0.08
                ):
                    self._grasp()
            elif not b.has("chaleira", "base_eletrica") or (
                self.task.id == "pick_up_kettle"
                and max(p[2] for p in points) > current[2] + 0.02
                and current[2] - TABLE < 0.18
            ):
                if not b.grip.wrapped or b.grip.fingers != 3:
                    raise Blocked("Palm and three-finger wrap required for kettle travel")

    def move(self, command, target):
        self._guard(command, target)
        self.sim.move(
            command.side,
            target.position,
            target.rotation,
            target.hand,
            sec=command.seconds,
            action=f"{command.op} · {command.side} · {command.frame}",
            trajectory=target.trajectory,
        )

    def maintain(self, command):
        if command.op == "hold":
            self.sim.wait(command.seconds, "Maintain posture")
            return
        signal = command.frame
        delay = 0.04 if signal == "boiled" else 0.1
        remaining = round(command.seconds * 100)
        while not self._feedback()[signal]:
            if remaining <= 0 or (signal == "boiled" and not self.bench.heat.on):
                raise Blocked(f"Condition {signal} did not occur")
            ticks = min(remaining, round(delay * 100))
            self.sim.wait(ticks / 100, f"Wait for {signal}")
            remaining -= ticks
