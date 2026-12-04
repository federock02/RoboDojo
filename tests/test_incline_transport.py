import json
import math

import numpy as np
import pytest

from scripts.custom_tasks import incline_transport as builder
from task.RoboDojo.tasks.incline_geometry import measure_cube_on_incline
from task.RoboDojo.tasks.seeded_task_variants import TASKS, generate_layout


def test_target_pose_is_measured_as_inside_zone_and_supported():
    root_position = np.asarray(builder.ramp_root_position())
    angle = math.radians(builder.RAMP_ANGLE_DEG)
    q = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
    target_local = builder.rotate_x(
        (0.0, builder.TARGET_LOCAL_Y_M, builder.RAMP_THICKNESS_M / 2 + builder.CUBE_SIDE_M / 2)
    )
    cube_position = root_position + np.asarray(target_local)
    result = measure_cube_on_incline(cube_position, q, root_position, [1.0, 0.0, 0.0, 0.0])
    assert result["target_center_error_m"] == pytest.approx(0.0, abs=1e-9)
    assert result["surface_gap_m"] == pytest.approx(0.0, abs=1e-9)
    assert result["surface_tilt_deg"] == pytest.approx(0.0, abs=1e-6)


def test_cube_not_on_target_or_ramp_is_not_misclassified():
    root_position = np.asarray(builder.ramp_root_position())
    angle = math.radians(builder.RAMP_ANGLE_DEG)
    q = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
    local = builder.rotate_x(
        (0.08, builder.TARGET_LOCAL_Y_M, builder.RAMP_THICKNESS_M / 2 + builder.CUBE_SIDE_M / 2 + 0.03)
    )
    cube_position = root_position + np.asarray(local)
    result = measure_cube_on_incline(cube_position, q, root_position, [1.0, 0.0, 0.0, 0.0])
    assert result["target_center_error_m"] == pytest.approx(0.08, abs=1e-9)
    assert result["surface_gap_m"] == pytest.approx(0.03, abs=1e-9)


def test_target_center_tolerance_matches_visible_zone_clearance():
    assert builder.TARGET_SIDE_M > builder.CUBE_SIDE_M
    assert builder.TARGET_CENTER_TOLERANCE_M == pytest.approx((builder.TARGET_SIDE_M - builder.CUBE_SIDE_M) / 2)


def test_barrier_catches_payload_before_far_table_edge_and_closes_side_gaps():
    geometry = builder.barrier_geometry()
    assert geometry["outer_y_m"] < geometry["table_far_edge_m"]
    assert geometry["table_far_edge_m"] - geometry["outer_y_m"] < builder.CUBE_SIDE_M / 2
    assert geometry["side_clearance_m"] < builder.CUBE_SIDE_M / 2


def test_ramp_target_is_uphill_of_start_and_ten_seed_offsets_are_distinct():
    assert builder.TARGET_LOCAL_Y_M < builder.CUBE_START_Y_M
    assert len(set(builder.CUBE_START_X_OFFSETS_M)) == 10
    assert math.sin(abs(builder.RAMP_ANGLE_RAD)) * builder.RAMP_LENGTH_M > 0.1


def test_seed_layouts_preserve_asset_names_and_vary_only_cube_start():
    base = json.loads(builder.REFERENCE_TABLE.read_text())
    reference = builder.build_layout(0, base)
    assert builder.TASK in TASKS
    layouts = [generate_layout(reference, builder.TASK, seed) for seed in range(10)]
    offsets = [layout["Table"]["task_variation"]["cube_start_local_xy_m"][0] for layout in layouts]
    assert len(set(offsets)) == 10
    angle = math.radians(builder.RAMP_ANGLE_DEG)
    cube_quaternion = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
    root_position = np.asarray(builder.ramp_root_position())
    for seed, layout in enumerate(layouts):
        assert layout["Table"]["task_variation"]["seed"] == seed
        assert layout["Articulation"]["incline_rig"][0]["label"] == "incline_rig"
        cube = layout["Rigid"]["cube"][0]
        assert cube["label"] == "incline_cube"
        state = measure_cube_on_incline(cube["default_pos"], cube_quaternion, root_position, [1.0, 0.0, 0.0, 0.0])
        assert state["surface_gap_m"] == pytest.approx(0.0, abs=1e-9)
        assert state["surface_tilt_deg"] == pytest.approx(0.0, abs=1e-6)


def test_seed_range_is_validated():
    base = json.loads(builder.REFERENCE_TABLE.read_text())
    with pytest.raises(ValueError, match="seeds 0 through 9"):
        builder.build_layout(10, base)


def test_usd_contains_collision_stop_target_and_physics_material():
    usd = builder.incline_usd()
    assert 'Cube "DownhillCatchBarrier"' in usd
    assert 'Cube "TargetMarker"' in usd
    assert 'prepend apiSchemas = ["PhysicsCollisionAPI"]' in usd
    assert "float physics:staticFriction = 0.65" in usd
    assert 'defaultPrim = "InclineRig"' in usd
