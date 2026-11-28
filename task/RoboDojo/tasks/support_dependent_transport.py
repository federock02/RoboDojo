"""Support-dependent tabletop transport task with trajectory drop detection.

Scene:
- One large blue block (`blue_block`) resting on the tabletop.
- One smaller orange cube (`orange_cube`) resting freely on top of the blue
  block through physical contact only (no fixed joint or artificial constraint).
- Two separate marked target zones (`blue_target_zone`, `orange_target_zone`).

Public task objective:
    "Move the blue block and the orange cube to their corresponding target
    areas without dropping either object, then return both arms to their
    starting poses."

Any physically valid manipulation order is accepted (moving the upper cube
first, supporting the upper cube while moving the lower block, or transporting
the stack safely and separating afterward).

Independent evaluation (`custom-support-drop-v1`):
- Both objects fully contained inside their corresponding target zones.
- Both objects stably supported on the tabletop at the final state (resting-face
  tilt, contact gap, penetration, linear speed, angular speed).
- Zero unsupported drop events for either object across all sampled physics
  steps, distinguishing controlled lowering/placement from unsupported falling
  using support state, unsupported downward displacement, peak downward speed,
  and landing/arrest impact deceleration.
- Standard RoboDojo arms-home check (`all_robot_back_to_origin`) for full
  success.

Known instrumentation limitation:
    Gripper holding support is inferred from robot end-effector TCP proximity
    and normalized gripper opening (plus a bimanual cradling check for the
    large block) rather than per-finger PhysX contact-force tensors, which are
    not enabled on all robot finger links in default RoboDojo scenes. All
    thresholds and per-step support classifications are explicitly documented
    and recorded in privileged diagnostics.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
_SIM_READ_ERRORS = (
    AttributeError,
    IndexError,
    KeyError,
    RuntimeError,
    TypeError,
    ValueError,
)

try:
    from env.environment.task_env import TaskEnv
    from env.reward_manager.reward_manager import RewardManager
except ImportError:  # CPU-only unit-test import without Isaac Sim / RoboDojo env.
    TaskEnv = object
    RewardManager = None

try:
    from .cube_manipulation_geometry import (
        CONTACT_GAP_M,
        EDGE_TOLERANCE_M,
        PENETRATION_M,
        SUPPORT_TOLERANCE_DEG,
        angle_degrees,
        footprint_radius,
        rotation_matrix,
        stack_contact,
        support_face,
        target_contains_cube,
        target_local_footprint,
    )
    from .custom_task_progress import CustomTaskProgress, as_array
except ImportError:
    CONTACT_GAP_M = 0.008
    PENETRATION_M = 0.006
    EDGE_TOLERANCE_M = 0.003
    SUPPORT_TOLERANCE_DEG = 10.0

    def as_array(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=float).reshape(-1)

    def rotation_matrix(quaternion: Any) -> np.ndarray:
        w, x, y, z = as_array(quaternion)
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if not math.isfinite(norm) or norm < 1e-12:
            raise ValueError("invalid quaternion")
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ],
            dtype=float,
        )

    def angle_degrees(cosine: float) -> float:
        return float(math.degrees(math.acos(max(-1.0, min(1.0, float(cosine))))))

    def support_face(pose: tuple[Any, Any], side: float) -> tuple[np.ndarray, float]:
        pos, quat = as_array(pose[0]), as_array(pose[1])
        rot = rotation_matrix(quat)
        axis = int(np.argmax(np.abs(rot[2])))
        sign = -1.0 if rot[2, axis] > 0 else 1.0
        axes = [i for i in range(3) if i != axis]
        corners = []
        for a in (-side / 2, side / 2):
            for b in (-side / 2, side / 2):
                local = np.zeros(3, dtype=float)
                local[axis] = sign * side / 2
                local[axes[0]] = a
                local[axes[1]] = b
                corners.append(pos + rot @ local)
        return np.asarray(corners, dtype=float), float(abs(rot[2, axis]))

    def stack_contact(
        upper_face: np.ndarray, lower_pose: tuple[Any, Any], lower_side: float
    ) -> tuple[np.ndarray, np.ndarray, float]:
        pos, quat = as_array(lower_pose[0]), as_array(lower_pose[1])
        rot = rotation_matrix(quat)
        axis = int(np.argmax(np.abs(rot[2])))
        sign = 1.0 if rot[2, axis] >= 0 else -1.0
        axes = [i for i in range(3) if i != axis]
        local = (upper_face - pos) @ rot
        gaps = sign * local[:, axis] - lower_side / 2
        return gaps, local[:, axes], float(abs(rot[2, axis]))

    def target_local_footprint(
        cube_pose: tuple[Any, Any], cube_side: float, target_pose: tuple[Any, Any]
    ) -> np.ndarray:
        face, _ = support_face(cube_pose, cube_side)
        tpos, tquat = as_array(target_pose[0]), as_array(target_pose[1])
        trot = rotation_matrix(tquat)
        return ((face - tpos) @ trot)[:, :2]

    def footprint_radius(points: np.ndarray, shape: str) -> float:
        pts = np.asarray(points, dtype=float)
        if shape in ("round", "circle"):
            return float(np.max(np.linalg.norm(pts, axis=1)))
        if shape == "cross":
            ax = np.abs(pts[:, 0])
            ay = np.abs(pts[:, 1])
            u = np.abs(pts[:, 0] + pts[:, 1]) / math.sqrt(2)
            v = np.abs(pts[:, 0] - pts[:, 1]) / math.sqrt(2)
            return float(
                np.max(np.maximum.reduce([ax, ay, u, v, np.minimum(u, v) * 2.0]))
            )
        return float(np.max(np.abs(pts)))

    def target_contains_cube(
        cube_pose: tuple[Any, Any],
        cube_side: float,
        target_pose: tuple[Any, Any],
        target_side: float,
        target_shape: str = "square",
    ) -> bool:
        pts = target_local_footprint(cube_pose, cube_side, target_pose)
        return footprint_radius(pts, target_shape) <= target_side / 2 + EDGE_TOLERANCE_M

    class CustomTaskProgress:  # type: ignore[no-redef]
        def reset(self, seed=None, options=None):
            return None

        def _arms_home_check(self):
            return self.reward_manager.all_robot_back_to_origin()

        def _register_custom_score(self, stages):
            self._progress_tiers = stages


BLUE_BLOCK_LABEL = "blue_block"
ORANGE_CUBE_LABEL = "orange_cube"
BLUE_TARGET_LABEL = "blue_target_zone"
ORANGE_TARGET_LABEL = "orange_target_zone"
OBJECT_LABELS = (BLUE_BLOCK_LABEL, ORANGE_CUBE_LABEL)
TARGET_BY_OBJECT = {
    BLUE_BLOCK_LABEL: BLUE_TARGET_LABEL,
    ORANGE_CUBE_LABEL: ORANGE_TARGET_LABEL,
}

DEFAULT_OBJECT_SIDES_M = {
    BLUE_BLOCK_LABEL: 0.16,
    ORANGE_CUBE_LABEL: 0.055,
}
DEFAULT_TARGET_SIDES_M = {
    BLUE_TARGET_LABEL: 0.24,
    ORANGE_TARGET_LABEL: 0.14,
}

# Measurable support-classification and drop-detection parameters.
SUPPORT_CLEARANCE_M = 0.012
BLOCK_SUPPORT_XY_MARGIN_M = 0.010
GRIPPER_HOLD_SURFACE_MARGIN_M = 0.045
BIMANUAL_CRADLE_SURFACE_MARGIN_M = 0.060
GRIPPER_OPEN_RELEASE_RATIO = 0.85

FALL_MIN_DOWNWARD_SPEED_MPS = 0.05
DROP_HEIGHT_THRESHOLD_M = 0.055
DROP_SPEED_THRESHOLD_MPS = 0.60
DROP_IMPACT_DECEL_MPS2 = 6.0
HARD_DROP_HEIGHT_THRESHOLD_M = 0.090

SETTLED_LINEAR_SPEED_MPS = 0.05
SETTLED_ANGULAR_SPEED_RADPS = 0.50
DEFAULT_STEP_DT_S = 1.0 / 60.0

PUBLIC_INSTRUCTION = (
    "Move the blue block and the orange cube to their corresponding target areas "
    "without dropping either object, then return both arms to their starting poses."
)


def _quat_angular_speed(q_prev: np.ndarray, q_curr: np.ndarray, dt: float) -> float:
    """Return angular speed (rad/s) between two unit quaternions [w, x, y, z]."""
    if dt <= 0:
        return 0.0
    dot = abs(float(np.dot(q_prev, q_curr)))
    angle = 2.0 * math.acos(max(0.0, min(1.0, dot)))
    return angle / dt


def _cube_bottom_z(pose: tuple[np.ndarray, np.ndarray], side: float) -> float:
    face, _ = support_face(pose, side)
    return float(np.min(face[:, 2]))


def _is_supported_by_blue_block(
    orange_pose: tuple[np.ndarray, np.ndarray],
    orange_side: float,
    blue_pose: tuple[np.ndarray, np.ndarray],
    blue_side: float,
) -> bool:
    """Return True when the orange cube rests on top of the blue block."""
    face, _ = support_face(orange_pose, orange_side)
    gaps, lateral, _ = stack_contact(face, blue_pose, blue_side)
    min_gap = float(np.min(gaps))
    max_gap = float(np.max(gaps))
    center_xy = np.mean(lateral, axis=0)
    within_top = (
        float(np.max(np.abs(center_xy))) <= blue_side / 2 + BLOCK_SUPPORT_XY_MARGIN_M
    )
    return (
        within_top
        and min_gap >= -PENETRATION_M - 0.004
        and max_gap <= SUPPORT_CLEARANCE_M + 0.008
    )


def _is_supported_by_gripper(
    obj_pos: np.ndarray,
    obj_side: float,
    ee_states: list[dict[str, Any]] | None,
) -> str | None:
    """Infer whether one or both end effectors currently support/hold an object.

    Returns `"gripper"` (single-hand grasp/support), `"bimanual"` (two-hand
    cradle/support), or `None`.
    """
    if not ee_states:
        return None
    half_diag = obj_side * math.sqrt(3.0) / 2.0
    single_radius = half_diag + GRIPPER_HOLD_SURFACE_MARGIN_M
    cradle_radius = half_diag + BIMANUAL_CRADLE_SURFACE_MARGIN_M
    near_cradle_positions: list[np.ndarray] = []
    for state in ee_states:
        pos = state.get("position")
        if pos is None:
            continue
        ee_pos = as_array(pos)[:3]
        if ee_pos.size != 3 or not np.isfinite(ee_pos).all():
            continue
        dist = float(np.linalg.norm(ee_pos - obj_pos))
        opening = state.get("gripper_opening")
        is_closed_enough = (
            opening is None or float(opening) < GRIPPER_OPEN_RELEASE_RATIO
        )
        if dist <= single_radius and is_closed_enough:
            return "gripper"
        if dist <= cradle_radius:
            near_cradle_positions.append(ee_pos)
    if len(near_cradle_positions) >= 2:
        # Two end effectors bracketing or cradling the object from distinct sides.
        separation = float(
            np.linalg.norm(near_cradle_positions[0] - near_cradle_positions[1])
        )
        if separation >= obj_side * 0.55:
            return "bimanual"
    return None


@dataclass
class _ActiveFall:
    start_step: int
    start_z: float
    min_z: float
    peak_downward_speed_mps: float = 0.0
    peak_impact_decel_mps2: float = 0.0
    steps: int = 0


@dataclass
class ObjectDropState:
    label: str
    side_m: float
    initial_distance_m: float
    closest_distance_m: float
    start_z: float
    prev_pos: np.ndarray
    prev_quat: np.ndarray
    initial_support: str
    current_support: str
    prev_vz: float = 0.0
    last_linear_speed_mps: float = 0.0
    last_angular_speed_radps: float = 0.0
    peak_vertical_rise_m: float = 0.0
    max_unsupported_drop_m: float = 0.0
    peak_unsupported_downward_speed_mps: float = 0.0
    peak_unsupported_impact_decel_mps2: float = 0.0
    unsupported_steps: int = 0
    active_fall: _ActiveFall | None = None
    drop_events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def advance(self) -> float:
        if self.initial_distance_m <= 1e-9:
            return 0.0
        return (
            self.initial_distance_m - self.closest_distance_m
        ) / self.initial_distance_m


class SupportDropTracker:
    """Pure-Python physics-step trajectory monitor for support-dependent transport."""

    def __init__(
        self,
        *,
        table_top: float,
        sides: dict[str, float],
        target_positions: dict[str, np.ndarray],
        initial_poses: dict[str, tuple[np.ndarray, np.ndarray]],
        dt: float = DEFAULT_STEP_DT_S,
        ee_states: list[dict[str, Any]] | None = None,
    ) -> None:
        self.table_top = float(table_top)
        self.sides = {k: float(v) for k, v in sides.items()}
        self.target_positions = {
            k: as_array(v)[:2].copy() for k, v in target_positions.items()
        }
        self.dt = float(dt) if dt and dt > 0 else DEFAULT_STEP_DT_S
        self.samples = 0
        self.objects: dict[str, ObjectDropState] = {}
        supports = self.classify_supports(initial_poses, ee_states=ee_states)
        for label in OBJECT_LABELS:
            pos, quat = initial_poses[label]
            pos = as_array(pos)[:3].copy()
            quat = as_array(quat)[:4].copy()
            quat = quat / max(float(np.linalg.norm(quat)), 1e-12)
            target_xy = self.target_positions[TARGET_BY_OBJECT[label]]
            dist = float(np.linalg.norm(pos[:2] - target_xy))
            self.objects[label] = ObjectDropState(
                label=label,
                side_m=self.sides[label],
                initial_distance_m=dist,
                closest_distance_m=dist,
                start_z=float(pos[2]),
                prev_pos=pos,
                prev_quat=quat,
                initial_support=supports[label],
                current_support=supports[label],
            )

    def classify_supports(
        self,
        poses: dict[str, tuple[np.ndarray, np.ndarray]],
        *,
        ee_states: list[dict[str, Any]] | None = None,
    ) -> dict[str, str]:
        supports: dict[str, str] = {}
        blue_pose = poses[BLUE_BLOCK_LABEL]
        orange_pose = poses[ORANGE_CUBE_LABEL]

        blue_bottom = _cube_bottom_z(blue_pose, self.sides[BLUE_BLOCK_LABEL])
        if blue_bottom <= self.table_top + SUPPORT_CLEARANCE_M:
            supports[BLUE_BLOCK_LABEL] = "table"
        else:
            grip = _is_supported_by_gripper(
                as_array(blue_pose[0])[:3],
                self.sides[BLUE_BLOCK_LABEL],
                ee_states,
            )
            supports[BLUE_BLOCK_LABEL] = grip or "unsupported"

        orange_bottom = _cube_bottom_z(orange_pose, self.sides[ORANGE_CUBE_LABEL])
        if orange_bottom <= self.table_top + SUPPORT_CLEARANCE_M:
            supports[ORANGE_CUBE_LABEL] = "table"
        elif _is_supported_by_blue_block(
            orange_pose,
            self.sides[ORANGE_CUBE_LABEL],
            blue_pose,
            self.sides[BLUE_BLOCK_LABEL],
        ):
            supports[ORANGE_CUBE_LABEL] = BLUE_BLOCK_LABEL
        else:
            grip = _is_supported_by_gripper(
                as_array(orange_pose[0])[:3],
                self.sides[ORANGE_CUBE_LABEL],
                ee_states,
            )
            supports[ORANGE_CUBE_LABEL] = grip or "unsupported"
        return supports

    def _finalize_fall(
        self,
        state: ObjectDropState,
        *,
        end_step: int,
        ended_support: str,
        impact_decel: float = 0.0,
    ) -> None:
        fall = state.active_fall
        if fall is None:
            return
        fall.peak_impact_decel_mps2 = max(fall.peak_impact_decel_mps2, impact_decel)
        drop_height = max(0.0, fall.start_z - fall.min_z)
        state.max_unsupported_drop_m = max(state.max_unsupported_drop_m, drop_height)
        state.peak_unsupported_downward_speed_mps = max(
            state.peak_unsupported_downward_speed_mps, fall.peak_downward_speed_mps
        )
        state.peak_unsupported_impact_decel_mps2 = max(
            state.peak_unsupported_impact_decel_mps2, fall.peak_impact_decel_mps2
        )
        is_drop = drop_height >= HARD_DROP_HEIGHT_THRESHOLD_M or (
            drop_height >= DROP_HEIGHT_THRESHOLD_M
            and (
                fall.peak_downward_speed_mps >= DROP_SPEED_THRESHOLD_MPS
                or fall.peak_impact_decel_mps2 >= DROP_IMPACT_DECEL_MPS2
            )
        )
        if is_drop:
            state.drop_events.append(
                {
                    "object": state.label,
                    "start_step": fall.start_step,
                    "end_step": end_step,
                    "drop_height_m": round(drop_height, 5),
                    "peak_downward_speed_mps": round(fall.peak_downward_speed_mps, 4),
                    "peak_impact_decel_mps2": round(fall.peak_impact_decel_mps2, 4),
                    "ended_support": ended_support,
                }
            )
        state.active_fall = None

    def sample(
        self,
        poses: dict[str, tuple[np.ndarray, np.ndarray]],
        *,
        ee_states: list[dict[str, Any]] | None = None,
        dt: float | None = None,
    ) -> None:
        step_dt = float(dt) if dt and dt > 0 else self.dt
        self.samples += 1
        supports = self.classify_supports(poses, ee_states=ee_states)

        for label in OBJECT_LABELS:
            state = self.objects[label]
            pos, quat = poses[label]
            pos = as_array(pos)[:3].copy()
            quat = as_array(quat)[:4].copy()
            quat = quat / max(float(np.linalg.norm(quat)), 1e-12)

            delta = pos - state.prev_pos
            linear_speed = float(np.linalg.norm(delta)) / step_dt
            angular_speed = _quat_angular_speed(state.prev_quat, quat, step_dt)
            vz = float(delta[2]) / step_dt
            az = (vz - state.prev_vz) / step_dt

            target_xy = self.target_positions[TARGET_BY_OBJECT[label]]
            dist = float(np.linalg.norm(pos[:2] - target_xy))
            state.closest_distance_m = min(state.closest_distance_m, dist)
            state.peak_vertical_rise_m = max(
                state.peak_vertical_rise_m, float(pos[2]) - state.start_z
            )
            state.last_linear_speed_mps = linear_speed
            state.last_angular_speed_radps = angular_speed

            support = supports[label]
            state.current_support = support

            if support == "unsupported":
                state.unsupported_steps += 1
                downward_speed = max(0.0, -vz)
                if state.active_fall is None:
                    if vz < -FALL_MIN_DOWNWARD_SPEED_MPS:
                        state.active_fall = _ActiveFall(
                            start_step=self.samples,
                            start_z=float(state.prev_pos[2]),
                            min_z=float(pos[2]),
                            peak_downward_speed_mps=downward_speed,
                            steps=1,
                        )
                else:
                    fall = state.active_fall
                    fall.steps += 1
                    fall.min_z = min(fall.min_z, float(pos[2]))
                    fall.peak_downward_speed_mps = max(
                        fall.peak_downward_speed_mps, downward_speed
                    )
                    if az > 0:
                        fall.peak_impact_decel_mps2 = max(
                            fall.peak_impact_decel_mps2, az
                        )
                    # Abrupt upward velocity reversal in mid-air / grazing bounce.
                    if vz > 0.05:
                        self._finalize_fall(
                            state,
                            end_step=self.samples,
                            ended_support="bounce",
                            impact_decel=max(0.0, az),
                        )
            else:
                if state.active_fall is not None:
                    # Include the arrest/landing step height and deceleration.
                    state.active_fall.min_z = min(
                        state.active_fall.min_z, float(pos[2])
                    )
                    self._finalize_fall(
                        state,
                        end_step=self.samples,
                        ended_support=support,
                        impact_decel=max(0.0, az),
                    )

            state.prev_pos = pos
            state.prev_quat = quat
            state.prev_vz = vz

    def drop_events(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for label in OBJECT_LABELS:
            state = self.objects[label]
            events.extend(state.drop_events)
            # Also evaluate any still-active mid-air fall at evaluation time
            # without mutating live tracking state.
            if state.active_fall is not None:
                drop_height = max(
                    0.0, state.active_fall.start_z - state.active_fall.min_z
                )
                is_drop = drop_height >= HARD_DROP_HEIGHT_THRESHOLD_M or (
                    drop_height >= DROP_HEIGHT_THRESHOLD_M
                    and (
                        state.active_fall.peak_downward_speed_mps
                        >= DROP_SPEED_THRESHOLD_MPS
                        or state.active_fall.peak_impact_decel_mps2
                        >= DROP_IMPACT_DECEL_MPS2
                    )
                )
                if is_drop:
                    events.append(
                        {
                            "object": state.label,
                            "start_step": state.active_fall.start_step,
                            "end_step": self.samples,
                            "drop_height_m": round(drop_height, 5),
                            "peak_downward_speed_mps": round(
                                state.active_fall.peak_downward_speed_mps, 4
                            ),
                            "peak_impact_decel_mps2": round(
                                state.active_fall.peak_impact_decel_mps2, 4
                            ),
                            "ended_support": "in_flight",
                        }
                    )
        return events

    def max_unsupported_drop_m(self, label: str | None = None) -> float:
        labels = (label,) if label is not None else OBJECT_LABELS
        peak = 0.0
        for name in labels:
            state = self.objects[name]
            peak = max(peak, state.max_unsupported_drop_m)
            if state.active_fall is not None:
                peak = max(
                    peak, max(0.0, state.active_fall.start_z - state.active_fall.min_z)
                )
        return peak

    def no_drop_satisfied(self) -> bool:
        return len(self.drop_events()) == 0

    def either_object_advanced(self, fraction: float = 0.25) -> bool:
        for state in self.objects.values():
            if (
                state.advance >= fraction
                and state.initial_distance_m - state.closest_distance_m >= 0.01
            ):
                return True
        return False

    def report(self) -> dict[str, Any]:
        events = self.drop_events()
        per_object = {}
        for label in OBJECT_LABELS:
            state = self.objects[label]
            per_object[label] = {
                "initial_target_distance_m": round(state.initial_distance_m, 5),
                "closest_target_distance_m": round(state.closest_distance_m, 5),
                "best_target_distance_reduction_fraction": round(state.advance, 5),
                "initial_support": state.initial_support,
                "final_support": state.current_support,
                "max_unsupported_drop_m": round(self.max_unsupported_drop_m(label), 5),
                "peak_unsupported_downward_speed_mps": round(
                    state.peak_unsupported_downward_speed_mps, 4
                ),
                "peak_unsupported_impact_decel_mps2": round(
                    state.peak_unsupported_impact_decel_mps2, 4
                ),
                "unsupported_steps": state.unsupported_steps,
                "last_linear_speed_mps": round(state.last_linear_speed_mps, 5),
                "last_angular_speed_radps": round(state.last_angular_speed_radps, 5),
                "drop_count": sum(1 for e in events if e["object"] == label),
            }
        return {
            "physics_steps_sampled": self.samples,
            "max_drop_events": 0,
            "drop_event_count": len(events),
            "drop_events": events,
            "no_drop_satisfied": len(events) == 0,
            "max_unsupported_drop_m": round(self.max_unsupported_drop_m(), 5),
            "support_relationships": {
                label: {
                    "initial": self.objects[label].initial_support,
                    "final": self.objects[label].current_support,
                }
                for label in OBJECT_LABELS
            },
            "objects": per_object,
            "drop_detector_parameters": {
                "support_clearance_m": SUPPORT_CLEARANCE_M,
                "block_support_xy_margin_m": BLOCK_SUPPORT_XY_MARGIN_M,
                "gripper_hold_surface_margin_m": GRIPPER_HOLD_SURFACE_MARGIN_M,
                "bimanual_cradle_surface_margin_m": BIMANUAL_CRADLE_SURFACE_MARGIN_M,
                "gripper_open_release_ratio": GRIPPER_OPEN_RELEASE_RATIO,
                "fall_min_downward_speed_mps": FALL_MIN_DOWNWARD_SPEED_MPS,
                "drop_height_threshold_m": DROP_HEIGHT_THRESHOLD_M,
                "drop_speed_threshold_mps": DROP_SPEED_THRESHOLD_MPS,
                "drop_impact_decel_mps2": DROP_IMPACT_DECEL_MPS2,
                "hard_drop_height_threshold_m": HARD_DROP_HEIGHT_THRESHOLD_M,
                "settled_linear_speed_mps": SETTLED_LINEAR_SPEED_MPS,
                "settled_angular_speed_radps": SETTLED_ANGULAR_SPEED_RADPS,
            },
        }


def evaluate_support_dependent_final(
    poses: dict[str, tuple[Any, Any]],
    target_poses: dict[str, tuple[Any, Any]],
    *,
    table_top: float,
    sides: dict[str, float],
    target_sides: dict[str, float],
    target_shapes: dict[str, str],
    speeds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate terminal placement, tabletop support, and stability per object."""
    results: dict[str, Any] = {}
    for label in OBJECT_LABELS:
        target_label = TARGET_BY_OBJECT[label]
        pose = (as_array(poses[label][0])[:3], as_array(poses[label][1])[:4])
        tpose = (
            as_array(target_poses[target_label][0])[:3],
            as_array(target_poses[target_label][1])[:4],
        )
        side = float(sides[label])
        tside = float(target_sides[target_label])
        tshape = str(target_shapes.get(target_label, "square"))

        footprint = target_local_footprint(pose, side, tpose)
        radius = footprint_radius(footprint, tshape)
        in_target = target_contains_cube(pose, side, tpose, tside, tshape)

        face, up_cos = support_face(pose, side)
        tilt_deg = angle_degrees(up_cos)
        gaps = face[:, 2] - float(table_top)
        max_gap = float(np.max(gaps))
        min_gap = float(np.min(gaps))
        supported_on_table = (
            tilt_deg <= SUPPORT_TOLERANCE_DEG
            and max_gap <= CONTACT_GAP_M
            and min_gap >= -PENETRATION_M
        )

        lin_speed, ang_speed = (
            (0.0, 0.0) if speeds is None else speeds.get(label, (0.0, 0.0))
        )
        settled = (
            lin_speed <= SETTLED_LINEAR_SPEED_MPS
            and ang_speed <= SETTLED_ANGULAR_SPEED_RADPS
        )
        placed_and_stable = bool(in_target and supported_on_table and settled)
        results[label] = {
            "in_target": bool(in_target),
            "target_footprint_radius_m": round(radius, 5),
            "target_allowed_radius_m": round(tside / 2 + EDGE_TOLERANCE_M, 5),
            "resting_face_tilt_deg": round(tilt_deg, 4),
            "table_max_gap_m": round(max_gap, 5),
            "table_min_gap_m": round(min_gap, 5),
            "supported_on_table": bool(supported_on_table),
            "linear_speed_mps": round(float(lin_speed), 5),
            "angular_speed_radps": round(float(ang_speed), 5),
            "settled": bool(settled),
            "placed_and_stable": placed_and_stable,
        }
    placed_count = sum(1 for item in results.values() if item["placed_and_stable"])
    return {
        "objects": results,
        "placed_count": placed_count,
        "any_placed": placed_count >= 1,
        "all_placed": placed_count == len(OBJECT_LABELS),
    }


class support_dependent_transport(CustomTaskProgress, TaskEnv):
    """Move blue block and initially stacked orange cube to targets without dropping."""

    transport_label = ORANGE_CUBE_LABEL

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 1400
        self._support_trackers: dict[int, SupportDropTracker] = {}

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        self._support_trackers = {}
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def _pose(self, env_idx: int, label: str) -> tuple[np.ndarray, np.ndarray]:
        layout = self.scene_manager.layout_manager
        position, quaternion = layout.get_instance_pose(env_idx=env_idx, label=label)
        if position is None or quaternion is None:
            raise ValueError(f"missing scene pose: {label}")
        pos, quat = as_array(position), as_array(quaternion)
        norm = float(np.linalg.norm(quat))
        if (
            pos.size != 3
            or quat.size != 4
            or not np.isfinite(pos).all()
            or not np.isfinite(norm)
            or norm <= 1e-12
        ):
            raise ValueError(f"invalid scene pose: {label}")
        return pos, quat / norm

    def _geometry(
        self, env_idx: int
    ) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
        layout = self.scene_manager.layout_manager
        saved = getattr(layout, "saved_layouts", [None] * self.num_envs)[env_idx] or {}
        variation = saved.get("Table", {}).get("task_variation", {})
        sides = dict(DEFAULT_OBJECT_SIDES_M)
        sides.update(variation.get("cube_sides") or {})
        target_sides = dict(DEFAULT_TARGET_SIDES_M)
        if variation.get("blue_target_side") is not None:
            target_sides[BLUE_TARGET_LABEL] = float(variation["blue_target_side"])
        if variation.get("orange_target_side") is not None:
            target_sides[ORANGE_TARGET_LABEL] = float(variation["orange_target_side"])
        target_shapes = {
            BLUE_TARGET_LABEL: str(variation.get("blue_target_shape", "square")),
            ORANGE_TARGET_LABEL: str(variation.get("orange_target_shape", "square")),
        }
        return sides, target_sides, target_shapes

    def _table_top(self, env_idx: int, blue_side: float) -> float:
        layout = self.scene_manager.layout_manager
        saved = getattr(layout, "saved_layouts", [None] * self.num_envs)[env_idx] or {}
        table = saved.get("Table") or {}
        if "default_pos" in table and "scale" in table:
            return float(table["default_pos"][2]) + float(table["scale"][2]) / 2.0
        name = layout.get_instance_name(env_idx=env_idx, label=BLUE_BLOCK_LABEL)
        obj = layout.get_scene_object(env_idx, name)
        return float(obj.default_pos[2]) - blue_side / 2.0

    def _read_ee_states(self, env_idx: int) -> list[dict[str, Any]]:
        manager = getattr(self, "robot_manager", None)
        if manager is None:
            return []
        states: list[dict[str, Any]] = []
        for robot in getattr(manager, "robot_list", []):
            if getattr(robot, "type", None) != "target":
                continue
            try:
                endpose = manager.get_real_endpose(robot)[env_idx]
            except _SIM_READ_ERRORS as exc:
                logger.debug("End-effector pose unavailable for %s: %s", robot, exc)
                continue
            if endpose is None:
                continue
            ee_pos = as_array(endpose)[:3]
            opening = None
            if getattr(robot, "ee_type", None) == "gripper":
                try:
                    raw = manager.get_end_effector_real_val(
                        robot, env_idx_list=[env_idx]
                    )[env_idx]
                    val = float(as_array(raw)[0])
                    lo, hi = robot.gripper_scale
                    if hi > lo:
                        norm = max(0.0, min(1.0, (val - lo) / (hi - lo)))
                        opening = (
                            norm
                            if robot.gripper_move.get("sign", 1) == 1
                            else 1.0 - norm
                        )
                except _SIM_READ_ERRORS as exc:
                    logger.debug("Gripper opening unavailable for %s: %s", robot, exc)
                    opening = None
            states.append({"position": ee_pos, "gripper_opening": opening})
        return states

    def _start_custom_progress(self):
        self._support_trackers = {}
        dt = float(getattr(self, "dt", DEFAULT_STEP_DT_S) or DEFAULT_STEP_DT_S)
        for env_idx in self.get_running_env_idx_list():
            sides, _, _ = self._geometry(env_idx)
            table_top = self._table_top(env_idx, sides[BLUE_BLOCK_LABEL])
            poses = {label: self._pose(env_idx, label) for label in OBJECT_LABELS}
            targets = {
                tlabel: self._pose(env_idx, tlabel)[0]
                for tlabel in (BLUE_TARGET_LABEL, ORANGE_TARGET_LABEL)
            }
            self._support_trackers[env_idx] = SupportDropTracker(
                table_top=table_top,
                sides=sides,
                target_positions=targets,
                initial_poses=poses,
                dt=dt,
                ee_states=self._read_ee_states(env_idx),
            )
        parser = self.reward_manager.func_parser
        parser.support_no_drop = self._check_no_drop
        parser.support_advance = self._check_advance
        parser.support_one_placed = self._check_one_placed
        parser.support_both_placed = self._check_both_placed

    def sample_custom_progress(self, env_idx_list):
        dt = float(getattr(self, "dt", DEFAULT_STEP_DT_S) or DEFAULT_STEP_DT_S)
        for env_idx in env_idx_list:
            tracker = self._support_trackers.get(env_idx)
            if tracker is None:
                continue
            poses = {label: self._pose(env_idx, label) for label in OBJECT_LABELS}
            tracker.sample(poses, ee_states=self._read_ee_states(env_idx), dt=dt)

    def _final_assessment(self, env_idx: int) -> dict[str, Any]:
        sides, target_sides, target_shapes = self._geometry(env_idx)
        table_top = self._table_top(env_idx, sides[BLUE_BLOCK_LABEL])
        poses = {label: self._pose(env_idx, label) for label in OBJECT_LABELS}
        target_poses = {
            tlabel: self._pose(env_idx, tlabel)
            for tlabel in (BLUE_TARGET_LABEL, ORANGE_TARGET_LABEL)
        }
        tracker = self._support_trackers.get(env_idx)
        speeds = None
        if tracker is not None:
            speeds = {
                label: (
                    tracker.objects[label].last_linear_speed_mps,
                    tracker.objects[label].last_angular_speed_radps,
                )
                for label in OBJECT_LABELS
            }
        return evaluate_support_dependent_final(
            poses,
            target_poses,
            table_top=table_top,
            sides=sides,
            target_sides=target_sides,
            target_shapes=target_shapes,
            speeds=speeds,
        )

    def _check_no_drop(self, args) -> float:
        tracker = self._support_trackers.get(args["env_idx"])
        return float(tracker is not None and tracker.no_drop_satisfied())

    def _check_advance(self, args) -> float:
        tracker = self._support_trackers.get(args["env_idx"])
        if tracker is None:
            return 0.0
        return float(tracker.either_object_advanced(float(args.get("fraction", 0.25))))

    def _check_one_placed(self, args) -> float:
        return float(self._final_assessment(args["env_idx"])["any_placed"])

    def _check_both_placed(self, args) -> float:
        return float(self._final_assessment(args["env_idx"])["all_placed"])

    @staticmethod
    def _constraints_check():
        return ("support_no_drop", {})

    def run_reward(self):
        self._start_custom_progress()
        self.reward_manager.final_check(
            [
                ("support_no_drop", {}),
                ("support_both_placed", {}),
                self._arms_home_check(),
            ]
        )

    def get_score(self):
        self._register_custom_score(
            [
                (
                    "Move either object at least 25% closer to its target without dropping",
                    20,
                    [("support_advance", {"fraction": 0.25})],
                ),
                (
                    "Place one object stably in its target area without dropping",
                    45,
                    [("support_one_placed", {})],
                ),
                (
                    "Place both objects stably in their target areas without dropping",
                    80,
                    [("support_both_placed", {})],
                ),
            ]
        )

    def custom_episode_score(self, env_idx, succeeded):
        if succeeded:
            return 1.0
        if not self.reward_manager.check_once(self._constraints_check(), env_idx):
            return 0.0
        score = 0.0
        for _, points, checks in self._progress_tiers:
            if not all(
                self.reward_manager.check_once(check, env_idx) for check in checks
            ):
                break
            score = points / 100.0
        return score

    def custom_progress_report(self, env_idx, *, score=None):
        tracker = self._support_trackers.get(env_idx)
        if tracker is None:
            return None
        report = tracker.report()
        try:
            report["final_evaluation"] = self._final_assessment(env_idx)
        except _SIM_READ_ERRORS as exc:
            logger.debug(
                "Final support evaluation unavailable for env %s: %s", env_idx, exc
            )
            report["final_evaluation"] = None
        if score is not None and hasattr(self, "_progress_tiers"):
            report["credited_milestones"] = [
                {"label": label, "points": points, "credited": score * 100 >= points}
                for label, points, _ in self._progress_tiers
            ]
        return report

    def physical_diagnostic_measurements(self, env_idx):
        """Return final placement, tabletop support, and stability checks."""
        assessment = self._final_assessment(env_idx)
        for label in OBJECT_LABELS:
            item = assessment["objects"][label]
            nice = label.replace("_", " ").capitalize()
            yield {
                "id": f"support.{label}.target_footprint",
                "label": f"{nice} footprint radius in target",
                "comparison": "<=",
                "required": item["target_allowed_radius_m"],
                "unit": "m",
                "measure": lambda v=item["target_footprint_radius_m"]: v,
            }
            yield {
                "id": f"support.{label}.tilt",
                "label": f"{nice} resting-face tilt",
                "comparison": "<=",
                "required": SUPPORT_TOLERANCE_DEG,
                "unit": "deg",
                "measure": lambda v=item["resting_face_tilt_deg"]: v,
            }
            yield {
                "id": f"support.{label}.gap",
                "label": f"{nice} largest gap above table",
                "comparison": "<=",
                "required": CONTACT_GAP_M,
                "unit": "m",
                "measure": lambda v=item["table_max_gap_m"]: v,
            }
            yield {
                "id": f"support.{label}.lowest",
                "label": f"{nice} lowest gap above table",
                "comparison": ">=",
                "required": -PENETRATION_M,
                "unit": "m",
                "measure": lambda v=item["table_min_gap_m"]: v,
            }
            yield {
                "id": f"support.{label}.linear_speed",
                "label": f"{nice} final linear speed",
                "comparison": "<=",
                "required": SETTLED_LINEAR_SPEED_MPS,
                "unit": "m/s",
                "measure": lambda v=item["linear_speed_mps"]: v,
            }
            yield {
                "id": f"support.{label}.angular_speed",
                "label": f"{nice} final angular speed",
                "comparison": "<=",
                "required": SETTLED_ANGULAR_SPEED_RADPS,
                "unit": "rad/s",
                "measure": lambda v=item["angular_speed_radps"]: v,
            }

    def gen_instruction(self, env_idx):
        return [PUBLIC_INSTRUCTION]

    def gen_detailed_instruction(self, env_idx):
        return (
            "## Description\n\n"
            f"{PUBLIC_INSTRUCTION}\n\n"
            "## Scoring\n\n"
            "- 0: No significant progress or either object was dropped.\n"
            "- 20: Either object moved at least 25% closer to its target without dropping.\n"
            "- 45: One object placed stably inside its target area without dropping.\n"
            "- 80: Both objects placed stably inside their target areas without dropping.\n"
            "- 100: Both objects placed stably inside their target areas without dropping "
            "and both arms returned to their starting poses."
        )
