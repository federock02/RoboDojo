"""Select a suitable hand tool to retrieve a looped package from a guarded tray."""

from __future__ import annotations

import logging

import numpy as np

from .custom_task_progress import CustomTaskProgress, as_array
from .tool_select_retrieval_geometry import payload_fits_target, target_axis_errors

try:
    from env.environment.task_env import TaskEnv
    from env.reward_manager.reward_manager import RewardManager
except ImportError:  # CPU-only geometry tests do not load Isaac Sim.
    TaskEnv = object
    RewardManager = None

logger = logging.getLogger(__name__)
HOOK_LABEL = "reaching_hook"
PADDLE_LABEL = "silicone_paddle"
PAYLOAD_LABEL = "loop_package"
TARGET_LABEL = "target_zone"
CHANNEL_LABEL = "retrieval_channel"
MIN_HOOK_DISPLACEMENT_M = 0.025
CONTACT_IMPULSE_EPSILON_NS = 1e-6


class tool_select_retrieval(CustomTaskProgress, TaskEnv):
    """Retrieve the package using the tool that can engage its eyelet."""

    transport_label = PAYLOAD_LABEL
    auxiliary_label = HOOK_LABEL

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 1200

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        self._hook_contacts = {}
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def _contact_view(self, env_idx):
        from pxr import PhysxSchema

        layout = self.scene_manager.layout_manager
        hook = layout.get_scene_object(env_idx, layout.get_instance_name(env_idx, HOOK_LABEL))
        payload = layout.get_scene_object(env_idx, layout.get_instance_name(env_idx, PAYLOAD_LABEL))
        prim = hook.stage.GetPrimAtPath(hook.usd_prim_path)
        if not prim or not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
            raise RuntimeError("The reaching-hook asset has no PhysX contact reporting.")
        view = hook.physics_sim_view.create_rigid_contact_view(
            hook.usd_prim_path, filter_patterns=[payload.usd_prim_path]
        )
        if view is None or (view.sensor_count, view.filter_count) != (1, 1):
            raise RuntimeError(f"Cannot monitor hook-to-package contact in environment {env_idx}")
        return view

    def _payload_position(self, env_idx):
        position, _ = self._transport_pose(env_idx, PAYLOAD_LABEL)
        return position

    def _target_position(self, env_idx):
        position, _ = self._transport_pose(env_idx, TARGET_LABEL)
        return position

    def _in_target(self, args):
        env_idx = args["env_idx"]
        return float(payload_fits_target(self._payload_position(env_idx)[:2], self._target_position(env_idx)[:2]))

    def _hook_used(self, args):
        return float(self._hook_displacement_m.get(args["env_idx"], 0.0) >= MIN_HOOK_DISPLACEMENT_M)

    def _final_checks(self):
        return [("retrieval_payload_in_target", {}), ("retrieval_hook_used", {}), self._arms_home_check()]

    def run_reward(self):
        self._start_custom_progress()
        self._hook_contacts = {index: self._contact_view(index) for index in self._transport_history}
        self._hook_displacement_m = dict.fromkeys(self._hook_contacts, 0.0)
        self._hook_contact_steps = dict.fromkeys(self._hook_contacts, 0)
        self._last_payload_position = {index: self._payload_position(index).copy() for index in self._hook_contacts}
        parser = self.reward_manager.func_parser
        parser.retrieval_payload_in_target = self._in_target
        parser.retrieval_hook_used = self._hook_used
        parser.retrieval_any_hook_motion = self._hook_used
        self.reward_manager.final_check([("retrieval_any_hook_motion", {}), *self._final_checks()])

    def sample_custom_progress(self, env_idx_list):
        for index in env_idx_list:
            view = self._hook_contacts.get(index)
            if view is None:
                continue
            impulse = as_array(view.get_contact_force_matrix(1.0))
            if impulse.size != 3 or not np.isfinite(impulse).all():
                raise RuntimeError(f"Invalid contact impulse for hook and package in environment {index}")
            position = self._payload_position(index)
            if np.linalg.norm(impulse) > CONTACT_IMPULSE_EPSILON_NS:
                self._hook_contact_steps[index] += 1
                self._hook_displacement_m[index] += float(
                    np.linalg.norm(position[:3] - self._last_payload_position[index][:3])
                )
            self._last_payload_position[index] = position.copy()

    def get_score(self):
        self._register_custom_score(
            [
                ("Engage and move the package with the suitable tool", 35, [("retrieval_any_hook_motion", {})]),
                ("Place the package within the green target", 85, [("retrieval_payload_in_target", {})]),
                ("Return both arms home after retrieval", 100, self._final_checks()),
            ]
        )

    def custom_episode_score(self, env_idx, succeeded):
        if succeeded:
            return 1.0
        try:
            if self._in_target({"env_idx": env_idx}) and self._hook_used({"env_idx": env_idx}):
                return 0.85
            if self._hook_used({"env_idx": env_idx}):
                return 0.35
        except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError):
            logger.debug("Retrieval progress unavailable for environment %s", env_idx, exc_info=True)
        return 0.0

    def custom_progress_report(self, env_idx, *, score=None):
        payload = self._payload_position(env_idx)
        target = self._target_position(env_idx)
        dx, dy = target_axis_errors(payload[:2], target[:2])
        result = {
            "payload_target_x_error_m": float(dx),
            "payload_target_y_error_m": float(dy),
            "payload_fits_target": bool(payload_fits_target(payload[:2], target[:2])),
            "hook_package_contact_steps": int(self._hook_contact_steps.get(env_idx, 0)),
            "hook_contact_payload_displacement_m": float(self._hook_displacement_m.get(env_idx, 0.0)),
            "required_hook_contact_displacement_m": MIN_HOOK_DISPLACEMENT_M,
            "paddle_package_contact_steps": None,
            "paddle_package_contact_measurement": "not instrumented",
        }
        if score is not None and hasattr(self, "_progress_tiers"):
            result["credited_milestones"] = [
                {"label": label, "points": points, "credited": score * 100 >= points}
                for label, points, _ in self._progress_tiers
            ]
        return result

    def physical_diagnostic_measurements(self, env_idx):
        payload = self._payload_position(env_idx)
        target = self._target_position(env_idx)
        dx, dy = target_axis_errors(payload[:2], target[:2])
        yield {
            "id": "retrieval.payload_x_offset",
            "label": "Package center X offset from target",
            "comparison": "<=",
            "required": 0.0975,
            "unit": "m",
            "measure": lambda value=abs(dx): value,
        }
        yield {
            "id": "retrieval.payload_y_offset",
            "label": "Package center Y offset from target",
            "comparison": "<=",
            "required": 0.0975,
            "unit": "m",
            "measure": lambda value=abs(dy): value,
        }
        yield {
            "id": "retrieval.hook_contact_displacement",
            "label": "Package movement while hook contact is present",
            "comparison": ">=",
            "required": MIN_HOOK_DISPLACEMENT_M,
            "unit": "m",
            "measure": lambda value=self._hook_displacement_m.get(env_idx, 0.0): value,
        }

    def gen_instruction(self, env_idx):
        return [
            "Retrieve the loop-handled package from the guarded tray, place it on the green target area, and return both arms home."
        ]

    def gen_detailed_instruction(self, env_idx):
        return (
            "## Description\n\n"
            "Retrieve the loop-handled package from the guarded tray, place it on the green target area, "
            "and return both arms home. The objects on the table may be used as needed.\n\n"
            "## Objective\n\n"
            "Finish with the package fully within the target, after moving it with an available tool, "
            "and return both arms to their starting poses."
        )
