"""Pure geometric checks for the guarded tool-selection retrieval task."""

from __future__ import annotations

import math
from typing import Any

PAYLOAD_HALF_X_M = 0.0275
PAYLOAD_HALF_Y_M = 0.065
TARGET_HALF_SIDE_M = 0.12


def target_axis_errors(payload_xy: Any, target_xy: Any) -> tuple[float, float]:
    payload = tuple(float(value) for value in payload_xy)
    target = tuple(float(value) for value in target_xy)
    if len(payload) != 2 or len(target) != 2 or not all(math.isfinite(v) for v in (*payload, *target)):
        raise ValueError("payload and target positions must contain two finite coordinates")
    return payload[0] - target[0], payload[1] - target[1]


def payload_fits_target(payload_xy: Any, target_xy: Any, *, tolerance_m: float = 0.005) -> bool:
    """Check that the body and forward eyelet footprint fit inside a square target."""
    dx, dy = target_axis_errors(payload_xy, target_xy)
    return (
        abs(dx) + PAYLOAD_HALF_X_M <= TARGET_HALF_SIDE_M + tolerance_m
        and abs(dy) + PAYLOAD_HALF_Y_M <= TARGET_HALF_SIDE_M + tolerance_m
    )


def seed_positions(seed: int) -> dict[str, tuple[float, float]]:
    """Deterministic scene offsets shared by the checked reference and seed writer."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 9:
        raise ValueError("seed must be an integer from 0 through 9")
    offsets = (-0.018, -0.014, -0.010, -0.006, -0.002, 0.002, 0.006, 0.010, 0.014, 0.018)
    return {
        "channel": (0.0, 0.17),
        "payload": (offsets[seed], 0.23 + 0.002 * (seed % 3 - 1)),
        "hook": (-0.22 + offsets[seed] * 0.5, -0.26),
        "paddle": (0.22 + offsets[seed] * 0.5, -0.26),
        "target": (-0.22 + offsets[9 - seed], -0.25 + 0.002 * (seed % 2)),
    }
