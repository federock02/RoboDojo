"""Focused checks for the seeded visual matching scene and placement metric."""

import json

import pytest

from scripts.custom_tasks import visual_match_and_place as builder
from task.RoboDojo.tasks.visual_match_and_place_geometry import (
    CARD_SIDE_M,
    CUBE_CENTER_Z_IN_TRAY_M,
    CUBE_SIDE_M,
    TRAY_CENTER_TOLERANCE_M,
    TRAY_OUTER_SIDE_M,
    block_in_tray,
    seed_layout,
    seeded_pattern_assignment,
    tray_offsets,
)


def test_each_seed_has_one_pattern_match_and_four_distinct_candidates():
    template = json.loads(builder.TEMPLATE.read_text())
    reference = builder.build_reference(template)
    assert len(builder.PATTERNS) == 4
    assert "task_variation" not in reference["Table"]

    # Exercise older references that lack explicit static-body configuration.
    for entries in reference["Geometry"].values():
        entries[0].pop("physics")

    fingerprints = set()
    for seed in range(10):
        layout = seed_layout(reference, seed)
        variation = layout["Table"]["task_variation"]
        assert variation["task"] == "visual_match_and_place"
        assert all(
            entries[0]["physics"] == {"type": "geometry", "collision": True} for entries in layout["Geometry"].values()
        )
        candidates = layout["Rigid"]["visual_pattern_cube"]
        target = [item for item in candidates if item["label"] == "target"]
        distractors = [item for item in candidates if item["label"].startswith("distractor")]
        assert len(target) == 1
        assert len(distractors) == 3
        assert target[0]["category_idx"] == layout["Geometry"]["visual_reference_card"][0]["category_idx"]
        assert {item["category_idx"] for item in candidates} == set(range(4))
        assert variation["seed"] == seed
        assert "task_variation" not in layout
        fingerprints.add(
            (
                tuple(item["category_idx"] for item in candidates),
                tuple(tuple(item["default_pos"]) for item in candidates),
                layout["Geometry"]["visual_reference_card"][0]["category_idx"],
            )
        )
    assert len(fingerprints) == 10


def test_seeded_objects_stay_on_table_and_clear_of_each_other():
    template = json.loads(builder.TEMPLATE.read_text())
    reference = builder.build_reference(template)
    table = reference["Table"]
    table_x, table_y = table["default_pos"][:2]
    table_sx, table_sy = table["scale"][:2]

    for seed in range(10):
        layout = seed_layout(reference, seed)
        candidates = layout["Rigid"]["visual_pattern_cube"]
        card = layout["Geometry"]["visual_reference_card"][0]
        tray = layout["Geometry"]["visual_match_tray"][0]
        footprints = [
            (item["default_pos"][:2], CUBE_SIDE_M / 2, f"block {slot}") for slot, item in enumerate(candidates)
        ] + [
            (card["default_pos"][:2], CARD_SIDE_M / 2, "reference card"),
            (tray["default_pos"][:2], TRAY_OUTER_SIDE_M / 2, "tray"),
        ]
        for (x, y), half_extent, label in footprints:
            assert table_x - table_sx / 2 <= x - half_extent
            assert x + half_extent <= table_x + table_sx / 2
            assert table_y - table_sy / 2 <= y - half_extent
            assert y + half_extent <= table_y + table_sy / 2

        for index, (position, half_extent, label) in enumerate(footprints):
            for other_position, other_half_extent, other_label in footprints[index + 1 :]:
                separated = (
                    abs(position[0] - other_position[0]) >= half_extent + other_half_extent
                    or abs(position[1] - other_position[1]) >= half_extent + other_half_extent
                )
                assert separated, f"seed {seed}: {label} overlaps {other_label}"


def test_matching_slot_and_pattern_cycle_across_supported_seeds():
    assignments = [seeded_pattern_assignment(seed) for seed in range(10)]
    assert {target_slot for _, target_slot, _ in assignments} == {0, 1, 2, 3}
    assert {reference_id for reference_id, _, _ in assignments} == {0, 1, 2, 3}


def test_tray_measurement_uses_physical_center_offsets_and_resting_height():
    tray = (0.2, -0.1, 0.765)
    center = (
        tray[0] + TRAY_CENTER_TOLERANCE_M,
        tray[1],
        tray[2] + CUBE_CENTER_Z_IN_TRAY_M,
    )
    assert block_in_tray(center, tray)
    assert tray_offsets(center, tray) == pytest.approx((TRAY_CENTER_TOLERANCE_M, 0.0, 0.0))
    assert not block_in_tray(
        (center[0] + 0.001, center[1], center[2]),
        tray,
    )
    assert not block_in_tray(
        (tray[0], tray[1], center[2] + 0.02),
        tray,
    )


def test_generated_assets_use_local_preview_materials_and_colliders():
    cube = builder._pattern_usd("VisualPatternCube", 0)
    card = builder._pattern_usd("VisualReferenceCard", 0, card=True)
    tray = builder._tray_usd()
    for source in (cube, card, tray):
        assert "UsdPreviewSurface" in source
        assert "omniverse-content-production" not in source
    assert cube.count("PatternTile") >= 4
    assert "PhysicsCollisionAPI" in cube
    assert tray.count("PhysicsCollisionAPI") == 5
    assert len({builder._pattern_usd("VisualPatternCube", idx) for idx in range(4)}) == 4
    assert len({builder._pattern_usd("VisualReferenceCard", idx, card=True) for idx in range(4)}) == 4
