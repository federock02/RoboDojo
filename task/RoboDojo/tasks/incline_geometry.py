"""Pure pose geometry for the incline transport evaluator."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

RAMP_ANGLE_DEG = -18.0
RAMP_THICKNESS_M = 0.018
CUBE_SIDE_M = 0.055
TARGET_LOCAL_X_M = 0.0
TARGET_LOCAL_Y_M = -0.15
TARGET_SIDE_M = 0.14
TARGET_CENTER_TOLERANCE_M = (TARGET_SIDE_M - CUBE_SIDE_M) / 2.0
SURFACE_GAP_TOLERANCE_M = 0.012
SURFACE_TILT_TOLERANCE_DEG = 12.0
NEAR_TARGET_M = 0.14


def as_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float).reshape(-1)


def quaternion_matrix(quaternion: Any) -> np.ndarray:
    """Convert a normalized [w, x, y, z] quaternion to a rotation matrix."""
    q = as_array(quaternion)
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


def ramp_rotation_x(angle_deg: float = RAMP_ANGLE_DEG) -> np.ndarray:
    angle = math.radians(float(angle_deg))
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def quaternion_multiply(left: Any, right: Any) -> np.ndarray:
    """Multiply RoboDojo [w, x, y, z] quaternions."""
    lw, lx, ly, lz = as_array(left)
    rw, rx, ry, rz = as_array(right)
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=float,
    )


def seeded_incline_pose(
    seed: int,
    root_position: Any,
    start_x_m: float,
    start_y_m: float,
    *,
    ramp_thickness_m: float = RAMP_THICKNESS_M,
    cube_side_m: float = CUBE_SIDE_M,
    ramp_angle_deg: float = RAMP_ANGLE_DEG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return yawed rig quaternion and seed-aligned cube pose. Even seeds slope left-to-right."""
    if (
        isinstance(seed, bool)
        or not isinstance(seed, (int, np.integer))
        or not 0 <= seed <= 9
    ):
        raise ValueError("incline_transport supports seeds 0 through 9")
    yaw_deg = 90.0 if seed % 2 == 0 else -90.0
    yaw = math.radians(yaw_deg)
    root_q = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    slope = math.radians(ramp_angle_deg)
    slope_q = np.array([math.cos(slope / 2), math.sin(slope / 2), 0.0, 0.0])
    cube_q = quaternion_multiply(root_q, slope_q)
    local = ramp_rotation_x(ramp_angle_deg) @ np.array(
        [start_x_m, start_y_m, ramp_thickness_m / 2 + cube_side_m / 2]
    )
    c, sn = math.cos(yaw), math.sin(yaw)
    world_offset = np.array(
        [c * local[0] - sn * local[1], sn * local[0] + c * local[1], local[2]]
    )
    cube_position = as_array(root_position)[:3] + world_offset
    return root_q, cube_position, cube_q, int(yaw_deg)


def measure_cube_on_incline(
    cube_position: Any,
    cube_quaternion: Any,
    rig_position: Any,
    rig_quaternion: Any,
    *,
    target_x_m: float = TARGET_LOCAL_X_M,
    target_y_m: float = TARGET_LOCAL_Y_M,
    cube_side_m: float = CUBE_SIDE_M,
    ramp_thickness_m: float = RAMP_THICKNESS_M,
    ramp_angle_deg: float = RAMP_ANGLE_DEG,
) -> dict[str, float]:
    """Measure goal alignment, gap and tilt using the ramp's local frame.

    The asset root is table-aligned; the ramp deck is rotated inside it. Compose
    that fixed deck rotation with the measured root orientation before measuring.
    """
    cube_pos, rig_pos = as_array(cube_position), as_array(rig_position)
    if (
        cube_pos.size < 3
        or rig_pos.size < 3
        or not np.isfinite(cube_pos[:3]).all()
        or not np.isfinite(rig_pos[:3]).all()
    ):
        raise ValueError("invalid cube or ramp position")
    root_rotation = quaternion_matrix(rig_quaternion)
    ramp_rotation = root_rotation @ ramp_rotation_x(ramp_angle_deg)
    cube_rotation = quaternion_matrix(cube_quaternion)
    local_position = ramp_rotation.T @ (cube_pos[:3] - rig_pos[:3])
    offset_x = float(local_position[0] - target_x_m)
    offset_y = float(local_position[1] - target_y_m)
    normal = ramp_rotation[:, 2]
    ramp_surface_origin = rig_pos[:3] + ramp_rotation @ np.array(
        [0.0, 0.0, ramp_thickness_m / 2.0]
    )
    cube_half_extent_on_normal = (
        cube_side_m * float(np.sum(np.abs(cube_rotation.T @ normal))) / 2.0
    )
    surface_gap = float(
        np.dot(cube_pos[:3] - ramp_surface_origin, normal) - cube_half_extent_on_normal
    )
    normal_alignment = abs(float(np.dot(cube_rotation[:, 2], normal)))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, normal_alignment))))
    return {
        "target_offset_x_m": offset_x,
        "target_offset_y_m": offset_y,
        "target_center_error_m": max(abs(offset_x), abs(offset_y)),
        "target_distance_m": math.hypot(offset_x, offset_y),
        "surface_gap_m": surface_gap,
        "surface_tilt_deg": tilt,
    }
