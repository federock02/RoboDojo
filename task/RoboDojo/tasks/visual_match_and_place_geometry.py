"""Seeded, observable geometry for matching a printed pattern to one block."""

from __future__ import annotations

from copy import deepcopy
import random

TASK = "visual_match_and_place"
PATTERN_ASSET_COUNT = 4
CUBE_SIDE_M = 0.072
CUBE_MASS_KG = 0.12
CARD_SIDE_M = 0.15
CARD_THICKNESS_M = 0.006
TRAY_OUTER_SIDE_M = 0.15
TRAY_WALL_M = 0.012
TRAY_WALL_HEIGHT_M = 0.018
TRAY_FLOOR_M = 0.006
TRAY_INNER_SIDE_M = TRAY_OUTER_SIDE_M - 2 * TRAY_WALL_M
TRAY_CENTER_TOLERANCE_M = (TRAY_INNER_SIDE_M - CUBE_SIDE_M) / 2
TRAY_VERTICAL_TOLERANCE_M = 0.015
CUBE_CENTER_Z_IN_TRAY_M = TRAY_FLOOR_M + CUBE_SIDE_M / 2
TABLE_SIZE_M = (1.4, 1.1, 0.05)
TABLE_CENTER_M = (0.0, -0.05, 0.74)
CANDIDATE_X_M = (-0.34, -0.115, 0.115, 0.34)
CANDIDATE_Y_M = -0.10
COLORS = {
    "red": (0.88, 0.12, 0.10),
    "blue": (0.08, 0.30, 0.86),
    "yellow": (0.96, 0.70, 0.08),
    "green": (0.10, 0.62, 0.26),
    "body": (0.78, 0.80, 0.78),
    "card": (0.94, 0.93, 0.87),
    "tray": (0.25, 0.34, 0.40),
    "tray_floor": (0.22, 0.68, 0.36),
}
# Row-major quadrants as seen from above; each pattern uses the same four colors.
PATTERNS = (
    ("red", "blue", "green", "yellow"),
    ("red", "green", "blue", "yellow"),
    ("blue", "yellow", "red", "green"),
    ("yellow", "red", "green", "blue"),
)


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 9:
        raise ValueError("visual_match_and_place supports seeds 0 through 9")
    return seed


def seeded_pattern_assignment(seed: int) -> tuple[int, int, tuple[int, ...]]:
    """Return reference pattern, matching slot, and pattern ID for each slot."""
    seed = _validate_seed(seed)
    reference_id = seed % PATTERN_ASSET_COUNT
    target_slot = (seed * 3 + 1) % PATTERN_ASSET_COUNT
    distractor_ids = [idx for idx in range(PATTERN_ASSET_COUNT) if idx != reference_id]
    random.Random(0x51A7 + seed).shuffle(distractor_ids)
    by_slot = list(distractor_ids)
    by_slot.insert(target_slot, reference_id)
    return reference_id, target_slot, tuple(by_slot)


def seed_layout(reference: dict, seed: int) -> dict:
    """Place the matching object and assign asset indices for one seed."""
    seed = _validate_seed(seed)
    layout = deepcopy(reference)
    layout.pop("task_variation", None)
    layout.pop("version", None)
    table = layout["Table"]
    table_top = table["default_pos"][2] + table["scale"][2] / 2
    reference_id, target_slot, pattern_ids = seeded_pattern_assignment(seed)

    candidates = layout["Rigid"]["visual_pattern_cube"]
    if len(candidates) != PATTERN_ASSET_COUNT:
        raise ValueError("reference layout must contain four pattern cubes")
    distractor_index = 0
    for slot, (entry, pattern_id) in enumerate(zip(candidates, pattern_ids, strict=True)):
        x_jitter = (((seed + slot * 3) % 5) - 2) * 0.004
        y_jitter = (((seed * 2 + slot) % 3) - 1) * 0.008
        entry.update(
            label="target" if slot == target_slot else f"distractor{distractor_index}",
            category_idx=pattern_id,
            default_pos=[
                CANDIDATE_X_M[slot] + x_jitter,
                CANDIDATE_Y_M + y_jitter,
                table_top + CUBE_SIDE_M / 2,
            ],
            default_ori=[1.0, 0.0, 0.0, 0.0],
        )
        if slot != target_slot:
            distractor_index += 1
        for axis, value in zip(("xlim", "ylim", "zlim"), entry["default_pos"], strict=True):
            entry[axis] = [value, value]

    card = layout["Geometry"]["visual_reference_card"][0]
    card_x = -0.40 + ((seed % 3) - 1) * 0.012
    card_y = 0.27 + (seed % 2) * 0.012
    card.update(
        category_idx=reference_id,
        default_pos=[card_x, card_y, table_top],
        default_ori=[1.0, 0.0, 0.0, 0.0],
    )
    tray = layout["Geometry"]["visual_match_tray"][0]
    tray_x = 0.40 - ((seed % 3) - 1) * 0.012
    tray_y = card_y
    tray.update(
        category_idx=0,
        default_pos=[tray_x, tray_y, table_top],
        default_ori=[1.0, 0.0, 0.0, 0.0],
    )
    for entry in (card, tray):
        # Older replay references omitted physics and defaulted to rigid.
        entry["physics"] = {"type": "geometry", "collision": True}
        for axis, value in zip(("xlim", "ylim", "zlim"), entry["default_pos"], strict=True):
            entry[axis] = [value, value]

    table["task_variation"] = {
        "version": 1,
        "task": TASK,
        "seed": seed,
        "reference_pattern": reference_id,
        "matching_candidate_slot": target_slot,
        "candidate_patterns_by_slot": list(pattern_ids),
    }
    return layout


def tray_offsets(block_position, tray_position) -> tuple[float, float, float]:
    """Return absolute center offsets from the tray's interior resting pose."""
    dx = abs(float(block_position[0]) - float(tray_position[0]))
    dy = abs(float(block_position[1]) - float(tray_position[1]))
    expected_z = float(tray_position[2]) + CUBE_CENTER_Z_IN_TRAY_M
    dz = abs(float(block_position[2]) - expected_z)
    return dx, dy, dz


def block_in_tray(block_position, tray_position) -> bool:
    dx, dy, dz = tray_offsets(block_position, tray_position)
    return dx <= TRAY_CENTER_TOLERANCE_M and dy <= TRAY_CENTER_TOLERANCE_M and dz <= TRAY_VERTICAL_TOLERANCE_M
