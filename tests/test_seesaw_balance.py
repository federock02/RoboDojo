"""CPU-only checks for seesaw slot geometry and quaternion conventions."""

from importlib import import_module
from pathlib import Path
from runpy import run_path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np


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


class SeesawBalanceGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()
        cls.builder = run_path(str(Path(__file__).parents[1] / "scripts/custom_tasks/seesaw_balance.py"))

    def _slot_positions(self, angle_rad):
        mod = self.mod
        slots = np.array([[x, mod.SLOT_Y_M, mod.SLOT_CENTER_Z_M] for x in mod.SLOT_X_M])
        return (mod.beam_rotation_x(angle_rad) @ slots.T).T

    def test_counts_three_cubes_and_ignores_the_fourth_off_slot(self):
        mod = self.mod
        positions = self._slot_positions(0.0)
        cubes = {f"cube_{index}": point for index, point in enumerate(positions)}
        cubes["extra"] = np.array([0.3, 0.3, 0.1])
        count = mod.count_occupied_balance_slots(cubes, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
        self.assertEqual(count, 3)

    def test_counts_only_two_distinct_positions(self):
        mod = self.mod
        positions = self._slot_positions(0.0)
        cubes = {f"cube_{index}": point for index, point in enumerate(positions[:2])}
        self.assertEqual(
            mod.count_occupied_balance_slots(cubes, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), 0.0),
            2,
        )

    def test_slot_targets_follow_beam_rotation(self):
        mod = self.mod
        angle = np.deg2rad(7.0)
        origin = np.array([0.1, -0.2, 0.7])
        quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        positions = self._slot_positions(angle) + origin
        cubes = {f"cube_{index}": point for index, point in enumerate(positions)}
        self.assertEqual(mod.count_occupied_balance_slots(cubes, origin, quaternion, angle), 3)

    def test_quaternion_is_normalized_before_rotation(self):
        mod = self.mod
        np.testing.assert_allclose(mod.quaternion_matrix([2.0, 0.0, 0.0, 0.0]), np.eye(3), atol=1e-12)
        with self.assertRaisesRegex(ValueError, "zero quaternion"):
            mod.quaternion_matrix([0.0, 0.0, 0.0, 0.0])

    def test_three_cubes_balance_but_two_or_four_do_not(self):
        builder = self.builder
        builder["validate_balance_design"]()
        counterweight = builder["BEAM_MASS_KG"] * builder["BEAM_CENTER_OF_MASS_Y_M"]
        one_cube = builder["CUBE_MASS_KG"] * abs(builder["BEAM_SLOT_Y"])
        stiffness = builder["BEAM_JOINT_STIFFNESS_NM_PER_DEG"]
        tolerance = builder["BALANCE_TOLERANCE_DEG"]
        self.assertAlmostEqual(counterweight - 3 * one_cube, 0.0, places=9)
        for count in (2, 4):
            residual_angle = abs((counterweight - count * one_cube) * 9.81 / stiffness)
            self.assertGreater(residual_angle, tolerance)

    def test_asset_bounds_start_at_the_table_surface(self):
        metadata = self.builder["seesaw_metadata"]()
        vertices = metadata["geometry"]["oriented_bbox"]["vertices"]
        self.assertAlmostEqual(min(vertex[2] for vertex in vertices), 0.0)
        self.assertGreater(max(vertex[2] for vertex in vertices), 0.15)

    def test_seed_builder_preserves_four_cubes_and_balance_geometry(self):
        builder = self.builder
        reference = __import__("json").loads(builder["REFERENCE_TABLE"].read_text())
        first = builder["build_layout"](1, reference)
        second = builder["build_layout"](2, reference)
        self.assertEqual(len(first["Rigid"]["cube"]), 4)
        self.assertNotEqual(
            [cube["default_pos"][:2] for cube in first["Rigid"]["cube"]],
            [cube["default_pos"][:2] for cube in second["Rigid"]["cube"]],
        )
        self.assertEqual(
            first["Table"]["task_variation"]["balance_slots"],
            second["Table"]["task_variation"]["balance_slots"],
        )
        layouts = [builder["build_layout"](seed, reference) for seed in range(10)]
        arrangements = {tuple(tuple(cube["default_pos"][:2]) for cube in layout["Rigid"]["cube"]) for layout in layouts}
        self.assertEqual(len(arrangements), 10)

    def test_slot_height_matches_cube_and_deck_clearance(self):
        mod = self.mod
        self.assertAlmostEqual(
            mod.SLOT_CENTER_Z_M,
            mod.BEAM_PIVOT_HEIGHT_M + mod.BEAM_HALF_THICKNESS_M + mod.CUBE_SIDE_M / 2,
        )


if __name__ == "__main__":
    unittest.main()
