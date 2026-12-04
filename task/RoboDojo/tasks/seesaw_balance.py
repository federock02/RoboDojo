"""Balance a spring-centered seesaw using three of four equal cubes.

The articulated beam has a visible fixed counterweight and three marked slots
on its opposite side. Three cubes at those slots counter the fixed moment; two
or four produce a measurable residual tilt. The independent evaluator records
beam angle and occupied balance slots, not a task-specific agent instruction.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from .custom_task_progress import CustomTaskProgress

try:
    from env.environment.task_env import TaskEnv
    from env.reward_manager.reward_manager import RewardManager
except ImportError:  # CPU-only imports for deterministic geometry tests.
    TaskEnv = object
    RewardManager = None

logger = logging.getLogger(__name__)
_SIM_ERRORS = (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError)

SEESAW_LABEL = "seesaw"
JOINT_NAME = "seesaw_joint"
CUBE_LABELS = ("balance_cube_1", "balance_cube_2", "balance_cube_3", "balance_cube_4")
SLOT_X_M = (-0.055, 0.0, 0.055)
SLOT_Y_M = -0.17
BEAM_PIVOT_HEIGHT_M = 0.10
BEAM_HALF_THICKNESS_M = 0.0125
CUBE_SIDE_M = 0.05
SLOT_CENTER_Z_M = BEAM_PIVOT_HEIGHT_M + BEAM_HALF_THICKNESS_M + CUBE_SIDE_M / 2
SLOT_POSITION_TOLERANCE_M = 0.024
BALANCE_TOLERANCE_DEG = 1.5


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float).reshape(-1)


def quaternion_matrix(quaternion: Any) -> np.ndarray:
    """Convert RoboDojo [w, x, y, z] quaternion to a rotation matrix."""
    q = _array(quaternion)
    if q.size != 4 or not np.isfinite(q).all():
        raise ValueError("invalid quaternion")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("zero quaternion")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def beam_rotation_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def count_occupied_balance_slots(
    cube_positions: dict[str, Any],
    seesaw_position: Any,
    seesaw_quaternion: Any,
    angle_rad: float,
    *,
    tolerance_m: float = SLOT_POSITION_TOLERANCE_M,
) -> int:
    """Count distinct marked slots occupied by cube centers near the deck."""
    origin = _array(seesaw_position)[:3]
    root_rotation = quaternion_matrix(seesaw_quaternion)
    beam_rotation = beam_rotation_x(float(angle_rad))
    slot_points = np.array([[x, SLOT_Y_M, SLOT_CENTER_Z_M] for x in SLOT_X_M], dtype=float)
    world_slots = origin + (root_rotation @ beam_rotation @ slot_points.T).T
    distances: list[tuple[float, int, str]] = []
    for label, position in cube_positions.items():
        point = _array(position)[:3]
        if point.size == 3 and np.isfinite(point).all():
            distances.extend(
                (float(np.linalg.norm(point - slot)), slot_idx, label) for slot_idx, slot in enumerate(world_slots)
            )
    used_slots: set[int] = set()
    used_cubes: set[str] = set()
    for distance, slot_idx, label in sorted(distances):
        if distance > tolerance_m:
            break
        if slot_idx not in used_slots and label not in used_cubes:
            used_slots.add(slot_idx)
            used_cubes.add(label)
    return len(used_slots)


class seesaw_balance(CustomTaskProgress, TaskEnv):
    """Balance the beam, place three cubes in its marked slots, return arms home."""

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

    def _object(self, env_idx: int, label: str):
        layout = self.scene_manager.layout_manager
        instance = layout.get_instance_name(env_idx=env_idx, label=label)
        if instance is None:
            raise ValueError(f"missing seesaw scene object: {label}")
        obj = layout.get_scene_object(env_idx=env_idx, inst_name=instance)
        if obj is None:
            raise ValueError(f"missing scene wrapper: {label}")
        return obj

    def _pose(self, env_idx: int, label: str) -> tuple[np.ndarray, np.ndarray]:
        position, quaternion = self.scene_manager.layout_manager.get_instance_pose(env_idx=env_idx, label=label)
        pos, quat = _array(position), _array(quaternion)
        if pos.size < 3 or quat.size != 4 or not np.isfinite(pos[:3]).all():
            raise ValueError(f"invalid scene pose: {label}")
        return pos[:3], quat

    def _measure(self, env_idx: int) -> dict[str, Any]:
        joint = self._object(env_idx, SEESAW_LABEL).get_joint_info(JOINT_NAME)
        angle_rad = float(joint["position"])
        origin, quaternion = self._pose(env_idx, SEESAW_LABEL)
        cube_positions = {label: self._pose(env_idx, label)[0] for label in CUBE_LABELS}
        slots = count_occupied_balance_slots(cube_positions, origin, quaternion, angle_rad)
        return {
            "beam_angle_deg": math.degrees(angle_rad),
            "occupied_balance_slots": slots,
        }

    def _check_level(self, args) -> float:
        return float(abs(self._measure(args["env_idx"])["beam_angle_deg"]) <= BALANCE_TOLERANCE_DEG)

    def _check_slots(self, args) -> float:
        return float(self._measure(args["env_idx"])["occupied_balance_slots"] == 3)

    def _check_any_slot(self, args) -> float:
        return float(self._measure(args["env_idx"])["occupied_balance_slots"] >= 1)

    def _start_custom_progress(self):
        parser = self.reward_manager.func_parser
        parser.seesaw_level = self._check_level
        parser.seesaw_slots_filled = self._check_slots
        parser.seesaw_any_slot = self._check_any_slot

    def run_reward(self):
        self._start_custom_progress()
        self.reward_manager.final_check(
            [
                ("seesaw_slots_filled", {}),
                ("seesaw_level", {}),
                self._arms_home_check(),
            ]
        )

    def get_score(self):
        self._register_custom_score(
            [
                ("Place a cube on a marked balance position", 25, [("seesaw_any_slot", {})]),
                ("Fill all three marked balance positions", 70, [("seesaw_slots_filled", {})]),
                (
                    "Balance the seesaw and return both arms home",
                    100,
                    [("seesaw_slots_filled", {}), ("seesaw_level", {}), self._arms_home_check()],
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
        score = 0.0
        if state["occupied_balance_slots"] >= 1:
            score = 0.25
        if state["occupied_balance_slots"] == 3:
            score = 0.70
            if abs(state["beam_angle_deg"]) <= BALANCE_TOLERANCE_DEG:
                score = 0.85
        return score

    def custom_progress_report(self, env_idx, *, score=None):
        try:
            result = self._measure(env_idx)
        except _SIM_ERRORS as exc:
            logger.debug("Seesaw measurements unavailable for env %s: %s", env_idx, exc)
            return {"measurement_status": "unavailable", "error": str(exc)}
        result["angle_tolerance_deg"] = BALANCE_TOLERANCE_DEG
        return result

    def physical_diagnostic_measurements(self, env_idx):
        state = self._measure(env_idx)
        yield {
            "id": "seesaw.absolute_beam_angle",
            "label": "Seesaw angle from level",
            "comparison": "<=",
            "required": BALANCE_TOLERANCE_DEG,
            "unit": "deg",
            "measure": lambda value=abs(state["beam_angle_deg"]): value,
        }
        yield {
            "id": "seesaw.occupied_balance_slots",
            "label": "Occupied marked balance positions",
            "comparison": "==",
            "required": 3,
            "unit": "slots",
            "measure": lambda value=state["occupied_balance_slots"]: value,
        }

    def gen_instruction(self, env_idx):
        return ["Balance the seesaw using the cubes on the table."]

    def gen_detailed_instruction(self, env_idx):
        return (
            "## Description\n\n"
            "Balance the seesaw using the cubes on the table. The beam should finish "
            "level, and both arms should return to their starting poses.\n\n"
            "## Objective\n\n"
            "Finish with the beam level and both arms returned to their starting poses."
        )
