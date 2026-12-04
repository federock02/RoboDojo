"""Match a block's visible top pattern to a physical reference card."""

from __future__ import annotations

import numpy as np
from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager

from .visual_match_and_place_geometry import (
    TRAY_CENTER_TOLERANCE_M,
    TRAY_VERTICAL_TOLERANCE_M,
    block_in_tray,
    tray_offsets,
)

CANDIDATE_LABELS = ("distractor0", "distractor1", "distractor2")
TARGET_LABEL = "target"
TRAY_LABEL = "target_tray"


class VisualMatchAndPlaceCommon:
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

    def _position(self, env_idx, label):
        position, _ = self.scene_manager.layout_manager.get_instance_pose(
            env_idx=env_idx, label=label
        )
        position = np.asarray(position, dtype=float).reshape(-1)
        if position.size != 3 or not np.isfinite(position).all():
            raise ValueError(
                f"Invalid scene position for {label} in environment {env_idx}"
            )
        return position

    def _target_in_tray(self, args):
        env_idx = args["env_idx"]
        return float(
            block_in_tray(
                self._position(env_idx, TARGET_LABEL),
                self._position(env_idx, TRAY_LABEL),
            )
        )

    def _distractors_clear(self, args):
        env_idx = args["env_idx"]
        tray = self._position(env_idx, TRAY_LABEL)
        return float(
            not any(
                block_in_tray(self._position(env_idx, label), tray)
                for label in CANDIDATE_LABELS
            )
        )

    def _checks(self):
        rm = self.reward_manager
        return [
            ("visual_match_target_in_tray", {}),
            ("visual_match_distractors_clear", {}),
            rm.is_all_gripper_open(open_threshold=0.8),
            rm.all_robot_back_to_origin(),
        ]

    def run_reward(self):
        parser = self.reward_manager.func_parser
        parser.visual_match_target_in_tray = self._target_in_tray
        parser.visual_match_distractors_clear = self._distractors_clear
        self.reward_manager.check(self._checks())

    def get_score(self):
        self.reward_manager.score([self._checks()], [100], score_mode="transition")

    def custom_episode_score(self, env_idx, succeeded):
        if succeeded:
            return 1.0
        try:
            if self._target_in_tray({"env_idx": env_idx}):
                return 0.65
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return 0.0
        return 0.0

    def custom_progress_report(self, env_idx, *, score=None):
        target = self._position(env_idx, TARGET_LABEL)
        tray = self._position(env_idx, TRAY_LABEL)
        dx, dy, dz = tray_offsets(target, tray)
        wrong_in_tray = sum(
            block_in_tray(self._position(env_idx, label), tray)
            for label in CANDIDATE_LABELS
        )
        result = {
            "matching_block_tray_x_offset_m": dx,
            "matching_block_tray_y_offset_m": dy,
            "matching_block_resting_height_error_m": dz,
            "nonmatching_blocks_in_tray": int(wrong_in_tray),
            "tray_center_tolerance_m": TRAY_CENTER_TOLERANCE_M,
            "tray_vertical_tolerance_m": TRAY_VERTICAL_TOLERANCE_M,
        }
        if score is not None:
            result["episode_score"] = float(score)
        return result

    def physical_diagnostic_measurements(self, env_idx):
        target = self._position(env_idx, TARGET_LABEL)
        tray = self._position(env_idx, TRAY_LABEL)
        dx, dy, dz = tray_offsets(target, tray)
        wrong_in_tray = sum(
            block_in_tray(self._position(env_idx, label), tray)
            for label in CANDIDATE_LABELS
        )
        yield {
            "id": "visual_match.target_x_offset",
            "label": "Matching block center X offset from tray center",
            "comparison": "<=",
            "required": TRAY_CENTER_TOLERANCE_M,
            "unit": "m",
            "measure": lambda value=dx: value,
        }
        yield {
            "id": "visual_match.target_y_offset",
            "label": "Matching block center Y offset from tray center",
            "comparison": "<=",
            "required": TRAY_CENTER_TOLERANCE_M,
            "unit": "m",
            "measure": lambda value=dy: value,
        }
        yield {
            "id": "visual_match.target_resting_height_error",
            "label": "Matching block resting-height error",
            "comparison": "<=",
            "required": TRAY_VERTICAL_TOLERANCE_M,
            "unit": "m",
            "measure": lambda value=dz: value,
        }
        yield {
            "id": "visual_match.nonmatching_blocks_in_tray",
            "label": "Nonmatching blocks inside the tray",
            "comparison": "==",
            "required": 0,
            "unit": "blocks",
            "measure": lambda value=wrong_in_tray: value,
        }

    def gen_instruction(self, env_idx):
        return [
            "Compare the reference card with the four patterned blocks. Put the block with the same colored-square arrangement into the green tray, leave the other blocks on the table, open the gripper, and return both arms home."
        ]

    def gen_detailed_instruction(self, env_idx):
        return (
            "## Description\n\n"
            "Compare the four colored squares on the reference card with the patterns on top of the four blocks. "
            "Place the block with the identical arrangement into the green tray. Leave the other blocks on the "
            "table. Then open both grippers and return both arms to their starting poses. The block may be rotated "
            "to reach or place it; compare the square arrangement rather than the block's position.\n\n"
            "## Scoring\n\n"
            "- 0: The matching block is not resting inside the tray.\n"
            "- 65: The matching block is resting inside the tray.\n"
            "- 100: The matching block is inside the tray, no distractor block is inside it, both grippers are "
            "open, and both arms have returned to their starting poses."
        )


class visual_match_and_place(VisualMatchAndPlaceCommon, TaskEnv):
    pass
