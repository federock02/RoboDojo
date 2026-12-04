"""Move a cube uphill on an inclined ramp into a marked goal zone.

The fixed ramp has low side rails and a full-width stop at its downhill end,
near the far table edge. The stop catches a cube that slips downhill so it
remains on the tabletop and can be picked up for another attempt.
"""

from __future__ import annotations

import logging

import numpy as np

from .custom_task_progress import CustomTaskProgress
from .incline_geometry import (
    NEAR_TARGET_M,
    SURFACE_GAP_TOLERANCE_M,
    SURFACE_TILT_TOLERANCE_DEG,
    TARGET_CENTER_TOLERANCE_M,
    as_array,
    measure_cube_on_incline,
)

try:
    from env.environment.task_env import TaskEnv
    from env.reward_manager.reward_manager import RewardManager
except ImportError:  # CPU-only imports for tests of the pure geometry module.
    TaskEnv = object
    RewardManager = None

logger = logging.getLogger(__name__)
_SIM_ERRORS = (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError)

RIG_LABEL = "incline_rig"
CUBE_LABEL = "incline_cube"


class incline_transport(CustomTaskProgress, TaskEnv):
    """Move the cube uphill onto the target; the bottom stop keeps retries possible."""

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 1200

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def _pose(self, env_idx: int, label: str) -> tuple[np.ndarray, np.ndarray]:
        position, quaternion = self.scene_manager.layout_manager.get_instance_pose(env_idx=env_idx, label=label)
        pos, quat = as_array(position), as_array(quaternion)
        if pos.size < 3 or quat.size != 4 or not np.isfinite(pos[:3]).all() or not np.isfinite(quat).all():
            raise ValueError(f"invalid scene pose: {label}")
        return pos[:3], quat

    def _measure(self, env_idx: int) -> dict[str, float]:
        cube_position, cube_quaternion = self._pose(env_idx, CUBE_LABEL)
        rig_position, rig_quaternion = self._pose(env_idx, RIG_LABEL)
        values = measure_cube_on_incline(
            cube_position,
            cube_quaternion,
            rig_position,
            rig_quaternion,
        )
        return values

    def _check_near_target(self, args) -> float:
        return float(self._measure(args["env_idx"])["target_distance_m"] <= NEAR_TARGET_M)

    def _check_target(self, args) -> float:
        return float(self._measure(args["env_idx"])["target_center_error_m"] <= TARGET_CENTER_TOLERANCE_M)

    def _check_supported(self, args) -> float:
        state = self._measure(args["env_idx"])
        return float(
            abs(state["surface_gap_m"]) <= SURFACE_GAP_TOLERANCE_M
            and state["surface_tilt_deg"] <= SURFACE_TILT_TOLERANCE_DEG
        )

    def _start_custom_progress(self):
        parser = self.reward_manager.func_parser
        parser.incline_near_target = self._check_near_target
        parser.incline_target = self._check_target
        parser.incline_supported = self._check_supported

    def run_reward(self):
        self._start_custom_progress()
        self.reward_manager.final_check(
            [
                ("incline_target", {}),
                ("incline_supported", {}),
                self._arms_home_check(),
            ]
        )

    def get_score(self):
        self._register_custom_score(
            [
                ("Bring the cube near the marked target", 25, [("incline_near_target", {})]),
                ("Place the cube inside the target zone", 70, [("incline_target", {})]),
                (
                    "Settle the cube on the ramp and return both arms home",
                    100,
                    [("incline_target", {}), ("incline_supported", {}), self._arms_home_check()],
                ),
            ]
        )

    def custom_episode_score(self, env_idx, succeeded):
        if succeeded:
            return 1.0
        try:
            state = self._measure(env_idx)
        except _SIM_ERRORS:
            return 0.0
        if state["target_center_error_m"] <= TARGET_CENTER_TOLERANCE_M:
            return 0.85 if self._is_supported(state) else 0.70
        if state["target_distance_m"] <= NEAR_TARGET_M:
            return 0.25
        return 0.0

    @staticmethod
    def _is_supported(state: dict[str, float]) -> bool:
        return (
            abs(state["surface_gap_m"]) <= SURFACE_GAP_TOLERANCE_M
            and state["surface_tilt_deg"] <= SURFACE_TILT_TOLERANCE_DEG
        )

    def custom_progress_report(self, env_idx, *, score=None):
        try:
            result = self._measure(env_idx)
        except _SIM_ERRORS as exc:
            logger.debug("Incline transport measurements unavailable for env %s: %s", env_idx, exc)
            return {"measurement_status": "unavailable", "error": str(exc)}
        result.update(
            target_center_tolerance_m=TARGET_CENTER_TOLERANCE_M,
            surface_gap_tolerance_m=SURFACE_GAP_TOLERANCE_M,
            surface_tilt_tolerance_deg=SURFACE_TILT_TOLERANCE_DEG,
        )
        return result

    def physical_diagnostic_measurements(self, env_idx):
        state = self._measure(env_idx)
        yield {
            "id": "incline.target_center_error",
            "label": "Cube center offset from target-zone center",
            "comparison": "<=",
            "required": TARGET_CENTER_TOLERANCE_M,
            "unit": "m",
            "measure": lambda value=state["target_center_error_m"]: value,
        }
        yield {
            "id": "incline.ramp_surface_gap",
            "label": "Cube clearance from ramp surface",
            "comparison": "<=",
            "required": SURFACE_GAP_TOLERANCE_M,
            "unit": "m",
            "measure": lambda value=abs(state["surface_gap_m"]): value,
        }
        yield {
            "id": "incline.cube_surface_tilt",
            "label": "Cube face tilt relative to ramp",
            "comparison": "<=",
            "required": SURFACE_TILT_TOLERANCE_DEG,
            "unit": "deg",
            "measure": lambda value=state["surface_tilt_deg"]: value,
        }

    def gen_instruction(self, env_idx):
        return ["Move the cube uphill along the ramp into the green target area, then return both arms home."]

    def gen_detailed_instruction(self, env_idx):
        return (
            "## Description\n\n"
            "A cube starts on the lower part of an inclined ramp. A green target is marked higher up. "
            "A stop at the far end of the table catches the cube if it slips downhill, so you can pick it up and retry.\n\n"
            "## Objective\n\n"
            "Move the cube uphill into the green target area, leave it resting on the ramp, and return both arms to their starting poses."
        )
