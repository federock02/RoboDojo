"""CPU-only unit tests for drawer_button_release lock state and evaluation."""

from importlib import import_module
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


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
        return import_module("task.RoboDojo.tasks.drawer_button_release")


class _FakeArticulation:
    def __init__(self, joint_name: str, lower: float, upper: float):
        self.dof_names = [joint_name]
        self.lower_joint_positions = [lower]
        self.upper_joint_positions = [upper]
        self.position = 0.0
        self.limits = (lower, upper)
        self.drive = {"stiffness": 0.0, "damping": 8.0, "max_force": 500.0}

    def get_joint_info(self, joint_name: str):
        assert joint_name == self.dof_names[0]
        return {
            "index": 0,
            "position": self.position,
            "lower": self.limits[0],
            "upper": self.limits[1],
        }

    def set_joint_limits(self, joint_name: str, lower: float, upper: float):
        self.limits = (lower, upper)

    def set_joint_drive(self, joint_name: str, **kwargs):
        self.drive.update(kwargs)

    def set_current_joint_positions(self, positions):
        self.position = float(positions[0])


class DrawerButtonReleaseTest(unittest.TestCase):
    def test_lock_unlock_no_relock_reset_and_button_only_not_success(self):
        mod = _load_module()
        task = mod.drawer_button_release.__new__(mod.drawer_button_release)
        drawer = _FakeArticulation("drawer_joint", 0.0, 0.16)
        button = _FakeArticulation("button_joint", -0.018, 0.0)
        objects = {"drawer": drawer, "button": button}

        task.num_envs = 1
        task.get_running_env_idx_list = lambda: [0]
        task.scene_manager = SimpleNamespace(
            layout_manager=SimpleNamespace(
                saved_layouts=[{}],
                get_instance_name=lambda env_idx, label: label,
                get_scene_object=lambda env_idx, inst_name: objects[inst_name],
            )
        )
        registered = []
        home_ok = {"value": True}
        parser = SimpleNamespace(all_robot_back_to_origin=lambda _: float(home_ok["value"]))

        def check_once(check, env_idx):
            name, args = check
            return bool(getattr(parser, name)({**args, "env_idx": env_idx}))

        task.reward_manager = SimpleNamespace(
            func_parser=parser,
            final_check=registered.extend,
            all_robot_back_to_origin=lambda: ("all_robot_back_to_origin", {}),
            check_once=check_once,
        )

        # Public instruction never reveals lock or button.
        instruction = task.gen_instruction(0)[0].lower()
        self.assertNotIn("lock", instruction)
        self.assertNotIn("button", instruction)
        self.assertNotIn("press", instruction)

        task.run_reward()
        task.get_score()
        self.assertEqual(drawer.limits, (0.0, 0.0))
        self.assertTrue(task._lock_states[0].locked)

        # Attempt to pull while locked -> physically clamped back to 0.
        drawer.position = 0.015
        task.sample_custom_progress([0])
        self.assertTrue(task._lock_states[0].locked)
        self.assertEqual(drawer.position, 0.0)
        self.assertGreater(task._lock_states[0].max_drawer_displacement_before_unlock_m, 0.0)

        # Press button past 8 mm -> unlocks without teleporting drawer open.
        button.position = -0.010
        task.sample_custom_progress([0])
        self.assertFalse(task._lock_states[0].locked)
        self.assertEqual(drawer.limits, (0.0, 0.16))
        self.assertEqual(drawer.position, 0.0)

        # Button springs back and is pressed again -> never relocks.
        button.position = 0.0
        task.sample_custom_progress([0])
        button.position = -0.012
        task.sample_custom_progress([0])
        self.assertFalse(task._lock_states[0].locked)

        # Button activation alone is NOT success!
        succeeded = all(check_once(c, 0) for c in registered)
        self.assertFalse(succeeded)
        self.assertEqual(task.custom_episode_score(0, succeeded), 0.30)

        # Pulling unlocked drawer past 10 cm succeeds with arms home.
        drawer.position = 0.12
        task.sample_custom_progress([0])
        succeeded = all(check_once(c, 0) for c in registered)
        self.assertTrue(succeeded)
        self.assertEqual(task.custom_episode_score(0, succeeded), 1.0)

        # Re-initializing (reset) restores locked & closed state.
        registered.clear()
        task.run_reward()
        self.assertTrue(task._lock_states[0].locked)
        self.assertEqual(drawer.limits, (0.0, 0.0))
        self.assertEqual(drawer.position, 0.0)
        self.assertEqual(button.position, 0.0)


if __name__ == "__main__":
    unittest.main()
