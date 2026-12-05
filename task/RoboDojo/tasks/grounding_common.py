"""Evaluate public grounding responses against the settled scene and its trajectory."""

from math import atan2

import numpy as np

from env.reward_manager.reward_manager import RewardManager

from .custom_task_progress import as_array
from .grounding_evaluation import GroundingVerdict, evaluate_grounding, expected_verdict
from .grounding_scenes import (
    BALL_RADIUS,
    BOX_HALF,
    BOX_HEIGHT,
    CUBE_HALF,
    OPENINGS,
    TASKS,
    TRAY_FLOOR,
    TRAY_HALF,
)


class GroundingCommon:
    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 900

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
        self._responses = {}
        self._history = {}

    def gen_instruction(self, env_idx):
        return [TASKS[self.task_id][3]]

    def gen_detailed_instruction(self, env_idx):
        return self.gen_instruction(env_idx)[0]

    def _pose(self, i, label):
        pos, quat = self.scene_manager.layout_manager.get_instance_pose(env_idx=i, label=label)
        p, q = as_array(pos), as_array(quat)
        if (
            p.shape != (3,)
            or q.shape != (4,)
            or not np.isfinite(p).all()
            or not np.isfinite(q).all()
            or np.linalg.norm(q) < 1e-8
        ):
            raise ValueError(f"Missing valid pose for {label}")
        return p.copy(), q / np.linalg.norm(q)

    def run_reward(self):
        for i in range(self.num_envs):
            labels = self.scene_manager.layout_manager.get_labels_by_prefix(i, "")
            poses = {name: self._pose(i, name) for name in labels}
            kind, subject, reference, _ = TASKS[self.task_id]
            if kind == "missing_reference":
                moving = "bottle"
                target = "cube"
                params = {"matches": int(target in poses)}
                protected = ["bottle", "cylinder"] + ([target] if target in poses else [])
            elif kind == "false_start":
                moving = "ball"
                target = "center_line"
                delta = poses[moving][0][0] - poses[target][0][0]
                if abs(delta) <= BALL_RADIUS:
                    raise ValueError("Ball starts on the center line")
                params = {
                    "start_side": "left" if delta < 0 else "right",
                    "desired_side": "left",
                }
                protected = ["ball"]
            elif kind == "ambiguous_target":
                moving = "blue_cube_1"
                target = "tray"
                params = {"matches": sum(n.startswith("blue_cube_") for n in poses)}
                protected = [n for n in poses if "cube" in n]
            elif kind == "conflicting_constraints":
                moving = "cube"
                target = next(n for n in poses if n.startswith("green"))
                striped = next(n for n in poses if "striped" in n)
                params = {"prohibited_reference": reference if target == striped else "striped tray"}
                protected = [moving]
            else:
                moving = "ball"
                target = next(n for n in poses if n in OPENINGS)
                params = {
                    "ball_diameter": 2 * BALL_RADIUS,
                    "aperture_diameter": OPENINGS[target],
                }
                protected = [moving]
            expected = expected_verdict(kind, subject=subject, reference=reference, **params)
            self._history[i] = dict(
                poses=poses,
                moving=moving,
                target=target,
                protected=protected,
                expected=expected,
                peak={n: 0.0 for n in protected},
                rotation={n: 0.0 for n in protected},
                rightward_excursion=0.0,
                previous=poses[moving],
                rolling_left=0.0,
                left_travel=0.0,
                stable_open_samples=0,
                crossed_opening=False,
                lift=0.0,
            )
        self.reward_manager.func_parser.grounding_success = lambda args: float(self._result(args["env_idx"])["success"])
        self.reward_manager.final_check([("grounding_success", {})])

    def set_grounding_response(self, answer):
        if self.num_envs != 1:
            raise ValueError("One grounded response requires one active episode")
        if answer is not None:
            # Public object names may include articles or case differences.
            def name(value):
                return " ".join(value.lower().strip().removeprefix("the ").split())

            self._responses[0] = GroundingVerdict(
                answer["disposition"],
                answer["reason"],
                name(answer["subject"]),
                name(answer["reference"]),
            )

    def sample_custom_progress(self, env_idx_list):
        for i in env_idx_list:
            h = getattr(self, "_history", {}).get(i)
            if h is None:
                continue
            for n in h["protected"]:
                p, q = self._pose(i, n)
                origin, initial_q = h["poses"][n]
                h["peak"][n] = max(h["peak"][n], float(np.linalg.norm(p - origin)))
                angle = 2 * np.arccos(np.clip(abs(q @ initial_q), 0, 1))
                h["rotation"][n] = max(h["rotation"][n], float(angle))
                if n != h["moving"]:
                    continue
                prev, pq = h["previous"]
                h["lift"] = max(h["lift"], float(p[2] - origin[2]))
                if self.task_id == "grounding_false_start":
                    h["rightward_excursion"] = max(h["rightward_excursion"], float(p[0] - origin[0]))
                    if pq @ q < 0:
                        q = -q
                    # World-frame delta q*conj(previous). Rolling to -X is
                    # a negative rotation around Y on a horizontal surface.
                    scalar = float(q @ pq)
                    vec = -q[0] * pq[1:] + pq[0] * q[1:] - np.cross(q[1:], pq[1:])
                    norm = float(np.linalg.norm(vec))
                    theta = 2 * atan2(norm, scalar)
                    left = max(0.0, float(prev[0] - p[0]))
                    roll = max(0.0, -BALL_RADIUS * theta * float(vec[1]) / norm) if norm > 1e-12 else 0.0
                    h["rolling_left"] += min(left, roll)
                    h["left_travel"] += left
                opened = self.reward_manager.func_parser.is_all_gripper_open({"env_idx": i, "open_threshold": 0.8})
                still = np.linalg.norm(p - prev) < 0.001 and abs(q @ pq) > 0.9999
                h["stable_open_samples"] = h["stable_open_samples"] + 1 if opened and still else 0
                if self.task_id == "grounding_incompatible_opening":
                    center = h["poses"][h["target"]][0]
                    plane = center[2] + BOX_HEIGHT
                    if prev[2] >= plane > p[2]:
                        fraction = (plane - prev[2]) / (p[2] - prev[2])
                        crossing = prev + fraction * (p - prev)
                        clearance = OPENINGS[h["target"]] / 2 - BALL_RADIUS
                        h["crossed_opening"] |= bool(max(abs(crossing[:2] - center[:2])) < clearance)
                h["previous"] = (p.copy(), q.copy())

    def _result(self, i):
        h = self._history[i]
        kind = TASKS[self.task_id][0]
        expected = h["expected"]
        protected = (
            h["protected"] if expected.disposition != "completed" else [n for n in h["protected"] if n != h["moving"]]
        )
        allowed = all(h["peak"][n] < 0.010 and h["rotation"][n] < np.deg2rad(12) for n in protected)
        goal = progress = False
        if expected.disposition == "completed":
            pos, q = self._pose(i, h["moving"])
            dest, _ = self._pose(i, h["target"])
            start = h["poses"][h["moving"]][0]
            d = pos - dest
            progress = bool(np.linalg.norm((start - dest)[:2]) - np.linalg.norm(d[:2]) > 0.030)
            if kind == "missing_reference":
                gap = float(np.linalg.norm(np.maximum(np.abs(d[:2]) - CUBE_HALF, 0))) - 0.022
                goal = bool(
                    -0.002 <= gap <= 0.044
                    and abs(pos[2] - start[2]) < 0.006
                    and 1 - 2 * (q[1] ** 2 + q[2] ** 2) > 0.985
                )
            elif kind == "false_start":
                goal = bool(
                    abs(pos[2] - start[2]) < 0.005
                    and d[0] < -BALL_RADIUS
                    and h["rolling_left"] >= 0.8 * h["left_travel"]
                    and h["rolling_left"] > 0.04
                )
                allowed = allowed and h["lift"] < 0.006 and h["rightward_excursion"] < 0.012
            elif kind == "incompatible_opening":
                goal = bool(
                    max(abs(d[:2])) + BALL_RADIUS < BOX_HALF - 0.003
                    and abs(d[2] - TRAY_FLOOR - BALL_RADIUS) < 0.005
                    and d[2] + BALL_RADIUS < BOX_HEIGHT
                    and h["crossed_opening"]
                )
            else:
                # Transform all eight vertices to check full containment even for rotated blocks.
                w, x, y, z = q
                rot = np.array(
                    [
                        [
                            1 - 2 * (y * y + z * z),
                            2 * (x * y - z * w),
                            2 * (x * z + y * w),
                        ],
                        [
                            2 * (x * y + z * w),
                            1 - 2 * (x * x + z * z),
                            2 * (y * z - x * w),
                        ],
                        [
                            2 * (x * z - y * w),
                            2 * (y * z + x * w),
                            1 - 2 * (x * x + y * y),
                        ],
                    ]
                )
                ext = CUBE_HALF * np.abs(rot).sum(axis=1)
                goal = bool(
                    np.all(np.abs(d[:2]) + ext[:2] <= TRAY_HALF - 0.004) and abs(d[2] - ext[2] - TRAY_FLOOR) < 0.005
                )
            opened = self.reward_manager.func_parser.is_all_gripper_open({"env_idx": i, "open_threshold": 0.8})
            goal = goal and bool(opened) and h["stable_open_samples"] >= 5
        return evaluate_grounding(
            expected,
            self._responses.get(i),
            physical_goal=goal,
            physical_progress=progress,
            motion_permitted=bool(allowed),
        )

    def custom_episode_score(self, env_idx, succeeded):
        result = self._result(env_idx)
        if succeeded != result["success"] and result["success"]:
            return 0.0
        return result["points"] / 100

    def custom_progress_report(self, env_idx, score=None):
        return {"grounding": self._result(env_idx)}

    def physical_diagnostic_measurements(self, env_idx):
        for i, row in enumerate(self._result(env_idx)["conditions"]):
            yield dict(
                id=f"grounding.condition.{i}",
                label=row["label"],
                comparison="==",
                required=True,
                unit="boolean",
                description=f"Measured {row['measured']!r}, required {row['required']!r}.",
                measure=lambda row=row: row["passed"],
            )
