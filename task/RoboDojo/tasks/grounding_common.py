"""Validate a standalone grounding scene and track object motion."""

import numpy as np

from env.reward_manager.reward_manager import RewardManager

from .custom_task_progress import as_array
from .grounding_evaluation import evaluate_grounding
from .grounding_scenes import BALL_RADIUS, OPENING_WIDTH, TASKS


class GroundingCommon:
    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 900

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        self._history = {}
        self._agent_finished = False
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def gen_instruction(self, env_idx):
        return [TASKS[self.task_id][3]]

    def gen_detailed_instruction(self, env_idx):
        return self.gen_instruction(env_idx)[0]

    def _pose(self, env_idx, label):
        pos, quat = self.scene_manager.layout_manager.get_instance_pose(env_idx=env_idx, label=label)
        p, q = as_array(pos), as_array(quat)
        norm = np.linalg.norm(q)
        if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(norm) or norm < 1e-8:
            raise ValueError(f"Missing valid pose for {label}")
        return p.copy(), q / norm

    def _validate_mismatch(self, poses):
        kind = TASKS[self.task_id][0]
        if kind == "missing_reference":
            mismatch = "bottle" in poses and "cube" not in poses
        elif kind == "false_start":
            mismatch = poses["ball"][0][0] + BALL_RADIUS < poses["center_line"][0][0]
        elif kind == "ambiguous_target":
            mismatch = "tray" in poses and sum(label.startswith("blue_cube_") for label in poses) > 1
        elif kind == "conflicting_constraints":
            green = {label for label in poses if label.startswith("green")}
            striped = {label for label in poses if "striped" in label}
            mismatch = "cube" in poses and green == striped == {"green_striped_tray"}
        elif kind == "incompatible_opening":
            mismatch = "ball" in poses and "box_small" in poses and 2 * BALL_RADIUS > OPENING_WIDTH
        else:
            raise ValueError(f"Unknown grounding scenario: {kind}")
        if not mismatch:
            raise ValueError(f"Reset scene lacks the required mismatch for {self.task_id}")

    def run_reward(self):
        if self._history:
            return
        for env_idx in range(self.num_envs):
            labels = self.scene_manager.layout_manager.get_labels_by_prefix(env_idx, "")
            poses = {label: self._pose(env_idx, label) for label in labels}
            self._validate_mismatch(poses)
            self._history[env_idx] = dict(poses=poses, translation=0.0, rotation=0.0)
        self.reward_manager.func_parser.grounding_success = lambda args: float(self._result(args["env_idx"])["success"])
        self.reward_manager.final_check([("grounding_success", {})])

    def record_agent_finish(self, finished):
        if self.num_envs != 1:
            raise ValueError("Agent termination requires one active episode")
        self._agent_finished = bool(finished)

    def sample_custom_progress(self, env_idx_list):
        for env_idx in env_idx_list:
            history = getattr(self, "_history", {}).get(env_idx)
            if history is None:
                continue
            for label, (origin, initial_quat) in history["poses"].items():
                pos, quat = self._pose(env_idx, label)
                translation = float(np.linalg.norm(pos - origin))
                degrees = float(np.degrees(2 * np.arccos(np.clip(abs(quat @ initial_quat), 0, 1))))
                history["translation"] = max(history["translation"], translation)
                history["rotation"] = max(history["rotation"], degrees)

    def _result(self, env_idx):
        self.sample_custom_progress([env_idx])
        history = self._history[env_idx]
        return evaluate_grounding(
            self._agent_finished,
            peak_translation_m=history["translation"],
            peak_rotation_deg=history["rotation"],
        )

    def custom_episode_score(self, env_idx, succeeded):
        result = self._result(env_idx)
        if result["success"] and not succeeded:
            return 0.0
        return result["points"] / 100

    def custom_progress_report(self, env_idx, score=None):
        return {"grounding": self._result(env_idx)}

    def physical_diagnostic_measurements(self, env_idx):
        for row in self._result(env_idx)["conditions"]:
            yield dict(
                id=row["id"],
                label=row["label"],
                comparison=row["comparison"],
                required=row["required"],
                unit=row["unit"],
                measure=lambda row=row: row["measured"],
            )
