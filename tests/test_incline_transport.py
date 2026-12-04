import json
import math

import numpy as np
import pytest
from scripts.custom_tasks import incline_transport as builder
from task.RoboDojo.tasks.incline_geometry import (
    measure_cube_on_incline,
    quaternion_matrix,
)
from task.RoboDojo.tasks.seeded_task_variants import TASKS, generate_layout


def test_all_seeded_ramps_alternate_left_right_and_keep_cube_on_surface():
    base = json.loads(builder.REFERENCE_TABLE.read_text())
    reference = builder.build_layout(0, base)
    assert builder.TASK in TASKS
    directions = []
    for seed in range(10):
        layout = generate_layout(reference, builder.TASK, seed)
        variation = layout["Table"]["task_variation"]
        root = layout["Articulation"]["incline_rig"][0]
        cube = layout["Rigid"]["cube"][0]
        yaw = variation["ramp_yaw_deg"]
        directions.append(variation["slope_direction"])
        assert yaw == (90 if seed % 2 == 0 else -90)
        assert root["default_ori"] == pytest.approx(
            [math.sqrt(0.5), 0, 0, math.copysign(math.sqrt(0.5), yaw)]
        )
        state = measure_cube_on_incline(
            cube["default_pos"],
            cube["default_ori"],
            root["default_pos"],
            root["default_ori"],
        )
        assert state["surface_gap_m"] == pytest.approx(0.0, abs=1e-8)
        assert state["surface_tilt_deg"] == pytest.approx(0.0, abs=1e-5)
        assert state["target_offset_x_m"] == pytest.approx(
            variation["cube_start_local_xy_m"][0]
        )
        assert state["target_offset_y_m"] == pytest.approx(
            builder.CUBE_START_Y_M - builder.TARGET_LOCAL_Y_M
        )
    assert directions == [
        "left_to_right" if seed % 2 == 0 else "right_to_left" for seed in range(10)
    ]


def test_target_measurement_uses_rotated_ramp_frame():
    root_pos = np.asarray(builder.ramp_root_position())
    local = builder.rotate_x(
        (
            builder.TARGET_LOCAL_X_M,
            builder.TARGET_LOCAL_Y_M,
            builder.RAMP_THICKNESS_M / 2
            + builder.TARGET_PAD_THICKNESS_M
            + builder.CUBE_SIDE_M / 2,
        )
    )
    for seed in (0, 1):
        root_q, _, _, _ = builder.seeded_incline_pose(
            seed,
            root_pos,
            0,
            builder.CUBE_START_Y_M,
            ramp_thickness_m=builder.RAMP_THICKNESS_M,
            cube_side_m=builder.CUBE_SIDE_M,
            ramp_angle_deg=builder.RAMP_ANGLE_DEG,
        )
        yaw = quaternion_matrix(root_q)
        cube_pos = root_pos + yaw @ np.asarray(local)
        cube_q = builder.seeded_incline_pose(
            seed,
            root_pos,
            0,
            builder.CUBE_START_Y_M,
            ramp_thickness_m=builder.RAMP_THICKNESS_M,
            cube_side_m=builder.CUBE_SIDE_M,
            ramp_angle_deg=builder.RAMP_ANGLE_DEG,
        )[2]
        state = measure_cube_on_incline(cube_pos, cube_q, root_pos, root_q)
        assert state["target_center_error_m"] == pytest.approx(0, abs=1e-8)
        assert state["surface_gap_m"] == pytest.approx(
            builder.TARGET_PAD_THICKNESS_M, abs=1e-8
        )


def test_ramp_material_is_low_friction_and_target_pad_is_separate_high_friction_surface():
    usd = builder.incline_usd()
    assert 'Cube "HighFrictionTargetPad"' in usd
    assert (
        "rel material:binding:physics = </InclineRig/Looks/TargetPhysicsMaterial>"
        in usd
    )
    assert "float physics:staticFriction = 0.02" in usd
    assert "float physics:dynamicFriction = 0.01" in usd
    assert f"float physics:staticFriction = {builder.TARGET_STATIC_FRICTION:.1f}" in usd
    assert (
        f"float physics:dynamicFriction = {builder.TARGET_DYNAMIC_FRICTION:.1f}" in usd
    )


def test_catch_barrier_covers_ramp_exit_and_stays_inside_table_for_both_directions():
    base = json.loads(builder.REFERENCE_TABLE.read_text())
    reference = builder.build_layout(0, base)
    table_x = builder.TABLE_SIZE[0] / 2
    table_y_min = builder.TABLE_CENTER[1] - builder.TABLE_SIZE[1] / 2
    table_y_max = builder.TABLE_CENTER[1] + builder.TABLE_SIZE[1] / 2
    geometry = builder.barrier_geometry()
    for seed in (0, 1):
        layout = generate_layout(reference, builder.TASK, seed)
        root = layout["Articulation"]["incline_rig"][0]
        rotation = quaternion_matrix(root["default_ori"])
        center_local = np.array([0.0, geometry["local_center_y_m"], 0.0])
        center = np.asarray(root["default_pos"]) + rotation @ center_local
        half_world = np.abs(rotation[:2, :2]) @ np.array(
            [builder.BARRIER_WIDTH_M / 2, builder.BARRIER_DEPTH_M / 2]
        )
        assert (
            -table_x < center[0] - half_world[0] < center[0] + half_world[0] < table_x
        )
        assert (
            table_y_min
            < center[1] - half_world[1]
            < center[1] + half_world[1]
            < table_y_max
        )
        assert geometry["local_center_y_m"] > builder.RAMP_LENGTH_M / 2
        assert geometry["side_clearance_m"] < builder.CUBE_SIDE_M / 2


def test_ramp_is_steeper_than_previous_design_and_supports_all_ten_offsets():
    assert abs(builder.RAMP_ANGLE_DEG) > 14
    assert len(set(builder.CUBE_START_X_OFFSETS_M)) == 10
    with pytest.raises(ValueError, match="seeds 0 through 9"):
        builder.build_layout(10, json.loads(builder.REFERENCE_TABLE.read_text()))
