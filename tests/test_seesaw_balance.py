from importlib import import_module
from pathlib import Path
from runpy import run_path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

from task.RoboDojo.tasks.seeded_task_variants import TASKS, generate_layout


def _load_module():
    reward_mod = ModuleType("env.reward_manager.reward_manager")
    reward_mod.RewardManager = object
    task_env_mod = ModuleType("env.environment.task_env")
    task_env_mod.TaskEnv = object
    with patch.dict(
        sys.modules,
        {
            "env.reward_manager.reward_manager": reward_mod,
            "env.environment.task_env": task_env_mod,
        },
    ):
        return import_module("task.RoboDojo.tasks.seesaw_balance")


@pytest.fixture(scope="module")
def setup():
    module = _load_module()
    builder = run_path(str(Path(__file__).parents[1] / "scripts/custom_tasks/seesaw_balance.py"))
    return module, builder


def _world_cube_positions(module, local_positions, origin, quaternion, angle):
    pivot = np.asarray(origin) + module.quaternion_matrix(quaternion) @ np.array([0, 0, module.BEAM_PIVOT_HEIGHT_M])
    rotation = module.quaternion_matrix(quaternion) @ module.beam_rotation_x(angle)
    return {f"cube_{index}": pivot + rotation @ np.asarray(point) for index, point in enumerate(local_positions)}


def test_counts_cubes_supported_by_deck_not_visual_slots(setup):
    module, _ = setup
    local = [(x, -0.17, module.CUBE_CENTER_HEIGHT_M) for x in (-0.055, 0, 0.055)]
    cubes = _world_cube_positions(module, local, [0, 0, 0], [1, 0, 0, 0], 0)
    cubes["off_deck"] = np.array([0.3, 0.3, 0.14])
    assert module.count_cubes_on_deck(cubes, [0, 0, 0], [1, 0, 0, 0], 0) == 3


def test_deck_measurement_tracks_pivot_and_nonzero_beam_angle(setup):
    module, _ = setup
    origin = np.array([0.1, -0.2, 0.7])
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    angle = np.deg2rad(7)
    cubes = _world_cube_positions(
        module,
        [(x, -0.17, module.CUBE_CENTER_HEIGHT_M) for x in (-0.05, 0, 0.05)],
        origin,
        quaternion,
        angle,
    )
    assert module.count_cubes_on_deck(cubes, origin, quaternion, angle) == 3
    assert module.count_cubes_on_deck(cubes, origin, quaternion, 0.0) == 0


def test_quaternion_normalization_and_invalid_value(setup):
    module, _ = setup
    np.testing.assert_allclose(module.quaternion_matrix([2, 0, 0, 0]), np.eye(3), atol=1e-12)
    with pytest.raises(ValueError, match="zero quaternion"):
        module.quaternion_matrix([0, 0, 0, 0])


def test_three_cubes_balance_fixed_counterweight_but_two_and_four_do_not(setup):
    _, builder = setup
    builder["validate_balance_design"]()
    counterweight = builder["BEAM_MASS_KG"] * builder["BEAM_CENTER_OF_MASS_Y_M"]
    one_cube = builder["CUBE_MASS_KG"] * abs(builder["BEAM_COUNTERWEIGHT_Y"])
    assert counterweight == pytest.approx(3 * one_cube)
    for count in (2, 4):
        residual_angle = abs((counterweight - count * one_cube) * 9.81 / builder["BEAM_JOINT_STIFFNESS_NM_PER_DEG"])
        assert residual_angle > builder["BALANCE_TOLERANCE_DEG"]


def test_no_visible_markers_and_all_seeds_are_registered(setup):
    module, builder = setup
    assert "seesaw_balance" in TASKS
    usd = builder["seesaw_usd"]()
    assert "Counterweight" in usd
    assert "BalanceMark" not in usd
    assert (
        "balance_slots"
        not in builder["build_layout"](0, __import__("json").loads(builder["REFERENCE_TABLE"].read_text()))["Table"][
            "task_variation"
        ]
    )
    reference = builder["build_layout"](0, __import__("json").loads(builder["REFERENCE_TABLE"].read_text()))
    layouts = [generate_layout(reference, "seesaw_balance", seed) for seed in range(10)]
    base = __import__("json").loads(builder["REFERENCE_TABLE"].read_text())
    for seed, layout in enumerate(layouts):
        direct_layout = builder["build_layout"](seed, base)
        for candidate in (layout, direct_layout):
            assert candidate["Table"]["default_pos"] == pytest.approx([0.0, -0.05, 0.74])
            seesaw = candidate["Articulation"]["seesaw_rig"][0]
            assert seesaw["default_pos"] == pytest.approx([0.0, 0.20, 0.765])
            assert [cube["default_pos"][1] for cube in candidate["Rigid"]["cube"]] == pytest.approx([-0.18] * 4)
        assert [cube["default_pos"] for cube in layout["Rigid"]["cube"]] == [
            cube["default_pos"] for cube in direct_layout["Rigid"]["cube"]
        ]
        orientation = layout["Articulation"]["seesaw_rig"][0]["default_ori"]
        beam_axis = module.quaternion_matrix(orientation) @ np.array([0, 1, 0])
        assert np.abs(beam_axis) == pytest.approx([1, 0, 0])
    arrangements = {tuple(tuple(c["default_pos"][:2]) for c in x["Rigid"]["cube"]) for x in layouts}
    assert len(arrangements) == 10
    assert all(x["Table"]["task_variation"]["seed"] == i for i, x in enumerate(layouts))
    with pytest.raises(ValueError, match="seeds 0 through 9"):
        generate_layout(reference, "seesaw_balance", 10)
