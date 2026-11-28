"""CPU-only unit tests for support_dependent_transport drop detection and scoring."""

from importlib import import_module
import sys
from types import ModuleType, SimpleNamespace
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
        return import_module("task.RoboDojo.tasks.support_dependent_transport")


class SupportDependentTransportTest(unittest.TestCase):
    def test_controlled_lowering_passes_and_unsupported_fall_fails(self):
        mod = _load_module()
        table_top = 0.765
        blue_side = 0.16
        orange_side = 0.055
        dt = 1.0 / 60.0
        identity = np.array([1.0, 0.0, 0.0, 0.0])

        initial = {
            "blue_block": (np.array([-0.18, 0.0, table_top + blue_side / 2]), identity),
            "orange_cube": (
                np.array([-0.18, 0.0, table_top + blue_side + orange_side / 2]),
                identity,
            ),
        }
        targets = {
            "blue_target_zone": np.array([0.20, 0.08]),
            "orange_target_zone": np.array([0.20, -0.18]),
        }

        # Case 1: Controlled move of orange cube first, released 2 cm above tabletop.
        tracker = mod.SupportDropTracker(
            table_top=table_top,
            sides={"blue_block": blue_side, "orange_cube": orange_side},
            target_positions=targets,
            initial_poses=initial,
            dt=dt,
        )
        self.assertEqual(tracker.objects["orange_cube"].initial_support, "blue_block")
        self.assertEqual(tracker.objects["blue_block"].initial_support, "table")

        # Gripper lifts and smoothly lowers orange cube to 2 cm above table at target.
        for z_bottom in np.linspace(blue_side, 0.02, 20):
            orange_pos = np.array([0.20, -0.18, table_top + z_bottom + orange_side / 2])
            tracker.sample(
                {
                    "blue_block": initial["blue_block"],
                    "orange_cube": (orange_pos, identity),
                },
                ee_states=[{"position": orange_pos + np.array([0.0, 0.0, 0.02]), "gripper_opening": 0.2}],
                dt=dt,
            )
        # Gripper opens and releases cleanly from 2 cm above tabletop.
        for z_bottom in (0.015, 0.008, 0.0):
            orange_pos = np.array([0.20, -0.18, table_top + z_bottom + orange_side / 2])
            tracker.sample(
                {
                    "blue_block": initial["blue_block"],
                    "orange_cube": (orange_pos, identity),
                },
                ee_states=[{"position": orange_pos + np.array([0.0, 0.0, 0.12]), "gripper_opening": 1.0}],
                dt=dt,
            )
        self.assertTrue(tracker.no_drop_satisfied())
        self.assertEqual(tracker.drop_events(), [])

        # Case 2: Careless removal of blue block causes 16 cm unsupported drop of orange cube.
        drop_tracker = mod.SupportDropTracker(
            table_top=table_top,
            sides={"blue_block": blue_side, "orange_cube": orange_side},
            target_positions=targets,
            initial_poses=initial,
            dt=dt,
        )
        blue_moved = (np.array([0.20, 0.08, table_top + blue_side / 2]), identity)
        # Simulate free fall under gravity from z_bottom = 0.16 m down to 0.0 m.
        z0 = table_top + blue_side + orange_side / 2
        z_land = table_top + orange_side / 2
        for step in range(1, 14):
            t = step * dt
            z = max(z_land, z0 - 0.5 * 9.81 * t * t)
            drop_tracker.sample(
                {
                    "blue_block": blue_moved,
                    "orange_cube": (np.array([-0.18, 0.0, z]), identity),
                },
                ee_states=[],
                dt=dt,
            )
        self.assertFalse(drop_tracker.no_drop_satisfied())
        events = drop_tracker.drop_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["object"], "orange_cube")
        self.assertGreaterEqual(events[0]["drop_height_m"], 0.14)


if __name__ == "__main__":
    unittest.main()
