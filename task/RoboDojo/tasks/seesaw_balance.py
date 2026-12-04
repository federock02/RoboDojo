"""Balance a spring-centered seesaw using cubes and its fixed counterweight.

The evaluator measures cubes actually resting on the beam and its final angle;
there are no visible placement markers.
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
_SIM_ERRORS = (
    AttributeError,
    IndexError,
    KeyError,
    RuntimeError,
    TypeError,
    ValueError,
)

SEESAW_LABEL = "seesaw"
JOINT_NAME = "seesaw_joint"
CUBE_LABELS = ("balance_cube_1", "balance_cube_2", "balance_cube_3", "balance_cube_4")
BEAM_PIVOT_HEIGHT_M = 0.10
BEAM_HALF_WIDTH_M = 0.11
BEAM_HALF_LENGTH_M = 0.30
BEAM_HALF_THICKNESS_M = 0.0125
CUBE_SIDE_M = 0.05
CUBE_CENTER_HEIGHT_M = BEAM_HALF_THICKNESS_M + CUBE_SIDE_M / 2
DECK_EDGE_CLEARANCE_M = CUBE_SIDE_M / 2
DECK_HEIGHT_TOLERANCE_M = 0.020
REQUIRED_CUBE_COUNT = 3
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


def count_cubes_on_deck(
    cube_positions: dict[str, Any],
    seesaw_position: Any,
    seesaw_quaternion: Any,
    angle_rad: float,
    *,
    edge_clearance_m: float = DECK_EDGE_CLEARANCE_M,
    height_tolerance_m: float = DECK_HEIGHT_TOLERANCE_M,
) -> int:
    """Count cube centers supported by the actual rotating beam deck."""
    origin = _array(seesaw_position)[:3]
    root_rotation = quaternion_matrix(seesaw_quaternion)
    beam_rotation = beam_rotation_x(float(angle_rad))
    pivot = origin + root_rotation @ np.array([0.0, 0.0, BEAM_PIVOT_HEIGHT_M])
    count = 0
    for position in cube_positions.values():
        point = _array(position)[:3]
        if point.size != 3 or not np.isfinite(point).all():
            continue
        local = beam_rotation.T @ root_rotation.T @ (point - pivot)
        count += int(
            abs(local[0]) <= BEAM_HALF_WIDTH_M - edge_clearance_m
            and abs(local[1]) <= BEAM_HALF_LENGTH_M - edge_clearance_m
            and abs(local[2] - CUBE_CENTER_HEIGHT_M) <= height_tolerance_m
        )
    return count


class seesaw_balance(CustomTaskProgress, TaskEnv):
    """Balance the beam with the available cubes and return arms home."""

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
        position, quaternion = self.scene_manager.layout_manager.get_instance_pose(
            env_idx=env_idx, label=label
        )
        pos, quat = _array(position), _array(quaternion)
        if pos.size < 3 or quat.size != 4 or not np.isfinite(pos[:3]).all():
            raise ValueError(f"invalid scene pose: {label}")
        return pos[:3], quat

    def _measure(self, env_idx: int) -> dict[str, Any]:
        joint = self._object(env_idx, SEESAW_LABEL).get_joint_info(JOINT_NAME)
        angle_rad = float(joint["position"])
        origin, quaternion = self._pose(env_idx, SEESAW_LABEL)
        cube_positions = {label: self._pose(env_idx, label)[0] for label in CUBE_LABELS}
        cubes_on_deck = count_cubes_on_deck(
            cube_positions, origin, quaternion, angle_rad
        )
        return {
            "beam_angle_deg": math.degrees(angle_rad),
            "cubes_on_deck": cubes_on_deck,
        }

    def _check_level(self, args) -> float:
        return float(
            abs(self._measure(args["env_idx"])["beam_angle_deg"])
            <= BALANCE_TOLERANCE_DEG
        )

    def _check_slots(self, args) -> float:
        return float(
            self._measure(args["env_idx"])["cubes_on_deck"] == REQUIRED_CUBE_COUNT
        )

    def _check_any_slot(self, args) -> float:
        return float(self._measure(args["env_idx"])["cubes_on_deck"] >= 1)

    def _start_custom_progress(self):
        parser = self.reward_manager.func_parser
        parser.seesaw_level = self._check_level
        parser.seesaw_cubes_on_deck = self._check_slots
        parser.seesaw_any_cube_on_deck = self._check_any_slot

    def run_reward(self):
        self._start_custom_progress()
        self.reward_manager.final_check(
            [
                ("seesaw_cubes_on_deck", {}),
                ("seesaw_level", {}),
                self._arms_home_check(),
            ]
        )

    def get_score(self):
        self._register_custom_score(
            [
                ("Place a cube on the seesaw", 25, [("seesaw_any_cube_on_deck", {})]),
                (
                    "Place enough cubes to balance the seesaw",
                    70,
                    [("seesaw_cubes_on_deck", {})],
                ),
                (
                    "Balance the seesaw and return both arms home",
                    100,
                    [
                        ("seesaw_cubes_on_deck", {}),
                        ("seesaw_level", {}),
                        self._arms_home_check(),
                    ],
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
        if state["cubes_on_deck"] >= 1:
            score = 0.25
        if state["cubes_on_deck"] == 3:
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
        absolute_angle = abs(state["beam_angle_deg"])
        yield {
            "id": "seesaw.absolute_beam_angle",
            "label": "Seesaw angle from level",
            "comparison": "<=",
            "required": BALANCE_TOLERANCE_DEG,
            "unit": "deg",
            "measure": lambda value=absolute_angle: value,
        }
        yield {
            "id": "seesaw.cubes_on_deck",
            "label": "Cubes resting on the seesaw deck",
            "comparison": "==",
            "required": 3,
            "unit": "cubes",
            "measure": lambda value=state["cubes_on_deck"]: value,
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
