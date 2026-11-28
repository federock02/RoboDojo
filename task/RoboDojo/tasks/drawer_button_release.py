"""Button-controlled drawer task with a physical simulator-side lock mechanism.

Scene:
- One tabletop articulated drawer (``drawer``, category ``articulated_drawer``)
  with a graspable front handle and prismatic joint ``drawer_joint``
  (travel ``[0.0, 0.16]`` m).
- One separate, visible, spring-loaded tabletop push button (``button``,
  category ``press_button``) with prismatic joint ``button_joint``
  (travel ``[-0.018, 0.0]`` m; press depth = ``max(0, -joint_pos)``).
- No visible lock, latch, cable, indicator light, unlocking animation, or
  objects inside the drawer.

Public task objective:
    "Open the drawer, then return both arms to their starting poses."

Information boundary:
    Neither the public instruction nor agent observations mention locking or
    the button. All lock-state, button-displacement, and drawer-displacement
    diagnostics are recorded strictly in privileged post-episode evaluation
    outputs.

Simulator-side locking mechanism (persistent two-state):
- Initial state after ``reset()``: drawer closed (0.0 m), drawer physically
  locked, button unpressed (0.0 m).
- While locked: prismatic motion of ``drawer_joint`` is physically prevented
  by setting its PhysX/USD joint limits to ``[0.0, 0.0]`` and enabling a
  stiff zero-target linear drive (with step-level zeroing as defense-in-depth
  against solver compliance).
- Unlock transition: pressing the button physically beyond
  ``BUTTON_ACTIVATION_THRESHOLD_M`` (0.008 m) transitions ``locked -> unlocked``
  and immediately restores ``drawer_joint`` limits to ``[0.0, 0.16]`` m with
  zero drive stiffness (free sliding under normal damping). The drawer is
  never teleported open, and subsequent button presses or releases never
  relock it during the episode.
- ``reset()`` restores the locked and closed initial state cleanly.

Independent evaluation (`custom-drawer-lock-v1`):
- Full success requires: drawer unlocked via physical button press, drawer
  physically opened beyond ``DRAWER_OPEN_THRESHOLD_M`` (0.10 m), and both
  robot arms returned within RoboDojo default home tolerances.
- Button activation alone awards only partial progress (30 pts) and never
  constitutes task success.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
_SIM_FALLBACK_ERRORS = (
    AttributeError,
    ImportError,
    IndexError,
    RuntimeError,
    TypeError,
    ValueError,
)

try:
    from env.environment.task_env import TaskEnv
    from env.reward_manager.reward_manager import RewardManager
except ImportError:  # CPU-only unit-test import without Isaac Sim / RoboDojo env.
    TaskEnv = object
    RewardManager = None

try:
    from .custom_task_progress import CustomTaskProgress
except ImportError:

    class CustomTaskProgress:  # type: ignore[no-redef]
        def reset(self, seed=None, options=None):
            return None

        def _arms_home_check(self):
            return self.reward_manager.all_robot_back_to_origin()

        def _register_custom_score(self, stages):
            self._progress_tiers = stages


DRAWER_LABEL = "drawer"
BUTTON_LABEL = "button"
DRAWER_JOINT_NAME = "drawer_joint"
BUTTON_JOINT_NAME = "button_joint"

# Documented physical thresholds and lock drive parameters.
DRAWER_MAX_TRAVEL_M = 0.16
DRAWER_OPEN_THRESHOLD_M = 0.10
DRAWER_PARTIAL_OPEN_THRESHOLD_M = 0.04
BUTTON_MAX_TRAVEL_M = 0.018
BUTTON_ACTIVATION_THRESHOLD_M = 0.008

LOCKED_DRIVE_STIFFNESS = 1.0e5
LOCKED_DRIVE_DAMPING = 1.0e3
LOCKED_DRIVE_MAX_FORCE = 2.0e3
UNLOCKED_DRIVE_STIFFNESS = 0.0
UNLOCKED_DRIVE_DAMPING = 8.0
UNLOCKED_DRIVE_MAX_FORCE = 50.0
LOCKED_POSITION_TOLERANCE_M = 1.0e-4

PUBLIC_INSTRUCTION = "Open the drawer, then return both arms to their starting poses."


@dataclass
class DrawerLockState:
    """Pure-Python persistent two-state lock controller and episode tracker."""

    button_activation_threshold_m: float = BUTTON_ACTIVATION_THRESHOLD_M
    drawer_open_threshold_m: float = DRAWER_OPEN_THRESHOLD_M
    drawer_max_travel_m: float = DRAWER_MAX_TRAVEL_M
    locked: bool = True
    button_activated: bool = False
    unlocked_at_step: int | None = None
    steps_sampled: int = 0
    button_displacement_m: float = 0.0
    max_button_displacement_m: float = 0.0
    drawer_displacement_m: float = 0.0
    max_drawer_displacement_m: float = 0.0
    max_drawer_displacement_before_unlock_m: float = 0.0
    lock_enforce_count: int = 0

    def reset(self) -> None:
        self.locked = True
        self.button_activated = False
        self.unlocked_at_step = None
        self.steps_sampled = 0
        self.button_displacement_m = 0.0
        self.max_button_displacement_m = 0.0
        self.drawer_displacement_m = 0.0
        self.max_drawer_displacement_m = 0.0
        self.max_drawer_displacement_before_unlock_m = 0.0
        self.lock_enforce_count = 0

    def step(
        self,
        *,
        button_joint_position_m: float,
        drawer_joint_position_m: float,
    ) -> dict[str, bool]:
        """Advance lock state by one physics step.

        Returns flags indicating whether an unlock transition occurred on this
        step (``unlocked_now``) and whether the drawer lock constraint should
        be enforced (``enforce_lock``).
        """
        self.steps_sampled += 1
        button_disp = max(0.0, -float(button_joint_position_m))
        drawer_disp = max(0.0, float(drawer_joint_position_m))

        self.button_displacement_m = button_disp
        self.max_button_displacement_m = max(
            self.max_button_displacement_m, button_disp
        )
        self.drawer_displacement_m = drawer_disp
        self.max_drawer_displacement_m = max(
            self.max_drawer_displacement_m, drawer_disp
        )

        unlocked_now = False
        enforce_lock = False
        if self.locked:
            if button_disp >= self.button_activation_threshold_m:
                self.locked = False
                self.button_activated = True
                self.unlocked_at_step = self.steps_sampled
                unlocked_now = True
            else:
                self.max_drawer_displacement_before_unlock_m = max(
                    self.max_drawer_displacement_before_unlock_m, drawer_disp
                )
                if abs(float(drawer_joint_position_m)) > LOCKED_POSITION_TOLERANCE_M:
                    enforce_lock = True
                    self.lock_enforce_count += 1
        return {"unlocked_now": unlocked_now, "enforce_lock": enforce_lock}

    @property
    def drawer_opened(self) -> bool:
        return (
            not self.locked
            and self.drawer_displacement_m >= self.drawer_open_threshold_m
        )

    @property
    def drawer_partially_opened(self) -> bool:
        return (
            not self.locked
            and self.drawer_displacement_m >= DRAWER_PARTIAL_OPEN_THRESHOLD_M
        )

    def privileged_diagnostics(self) -> dict[str, Any]:
        return {
            "physics_steps_sampled": self.steps_sampled,
            "button_displacement_m": round(self.button_displacement_m, 5),
            "max_button_displacement_m": round(self.max_button_displacement_m, 5),
            "button_activation_threshold_m": self.button_activation_threshold_m,
            "button_activated": bool(self.button_activated),
            "drawer_locked": bool(self.locked),
            "drawer_unlocked": bool(not self.locked),
            "unlocked_at_step": self.unlocked_at_step,
            "drawer_displacement_m": round(self.drawer_displacement_m, 5),
            "max_drawer_displacement_m": round(self.max_drawer_displacement_m, 5),
            "max_drawer_displacement_before_unlock_m": round(
                self.max_drawer_displacement_before_unlock_m, 5
            ),
            "drawer_open_threshold_m": self.drawer_open_threshold_m,
            "drawer_max_travel_m": self.drawer_max_travel_m,
            "drawer_opened": bool(self.drawer_opened),
            "lock_enforce_count": self.lock_enforce_count,
        }


def _find_joint_prim(articulation_obj: Any, joint_name: str):
    """Locate a joint prim by name under an Isaac Sim ArticulationObject."""
    try:
        from isaacsim.core.utils.prims import get_prim_at_path
        from pxr import Usd
    except ImportError:
        return None
    prim_path = getattr(articulation_obj, "_prim_path", None)
    if not prim_path:
        return None
    root_prim = get_prim_at_path(prim_path)
    if root_prim is None or not root_prim.IsValid():
        return None
    for prim in Usd.PrimRange(root_prim):
        if prim.GetName() == joint_name:
            return prim
    return None


def apply_drawer_lock_constraint(
    drawer_obj: Any,
    *,
    locked: bool,
    joint_name: str = DRAWER_JOINT_NAME,
    max_travel_m: float = DRAWER_MAX_TRAVEL_M,
    zero_position: bool = False,
) -> dict[str, Any]:
    """Apply or release the physical simulator-side prismatic joint lock.

    Uses both PhysX runtime joint limits/drive APIs (when present on the
    articulation wrapper) and USD ``UsdPhysics.PrismaticJoint`` /
    ``UsdPhysics.DriveAPI`` attributes so the locked drawer cannot be pulled
    open physically. Never teleports the drawer open when unlocking.
    """
    lower = 0.0
    upper = 0.0 if locked else float(max_travel_m)
    stiffness = LOCKED_DRIVE_STIFFNESS if locked else UNLOCKED_DRIVE_STIFFNESS
    damping = LOCKED_DRIVE_DAMPING if locked else UNLOCKED_DRIVE_DAMPING
    max_force = LOCKED_DRIVE_MAX_FORCE if locked else UNLOCKED_DRIVE_MAX_FORCE

    dof_names = list(getattr(drawer_obj, "dof_names", None) or [joint_name])
    joint_idx = dof_names.index(joint_name) if joint_name in dof_names else 0
    num_dofs = max(1, len(dof_names))

    applied_methods: list[str] = []

    # 1. Update USD PrismaticJoint limits and linear DriveAPI attributes.
    joint_prim = _find_joint_prim(drawer_obj, joint_name)
    if joint_prim is not None:
        try:
            from pxr import UsdPhysics

            prismatic = UsdPhysics.PrismaticJoint(joint_prim)
            prismatic.GetLowerLimitAttr().Set(float(lower))
            prismatic.GetUpperLimitAttr().Set(float(upper))
            drive = UsdPhysics.DriveAPI.Get(joint_prim, "linear")
            if not drive:
                drive = UsdPhysics.DriveAPI.Apply(joint_prim, "linear")
            drive.GetStiffnessAttr().Set(float(stiffness))
            drive.GetDampingAttr().Set(float(damping))
            drive.GetMaxForceAttr().Set(float(max_force))
            if locked:
                drive.GetTargetPositionAttr().Set(0.0)
            applied_methods.append("usd_joint_and_drive")
        except _SIM_FALLBACK_ERRORS as exc:
            logger.debug("USD drawer lock update skipped: %s", exc)

    # 2. Update live PhysX ArticulationView joint limits and gains when available.
    view = getattr(drawer_obj, "_articulation_view", None)
    if view is not None:
        set_limits = getattr(view, "set_dof_limits", None)
        if callable(set_limits):
            limits = np.zeros((1, num_dofs, 2), dtype=np.float32)
            limits[0, joint_idx, 0] = lower
            limits[0, joint_idx, 1] = upper
            try:
                set_limits(limits)
                applied_methods.append("physx_dof_limits")
            except _SIM_FALLBACK_ERRORS as exc:
                logger.debug("PhysX DOF limit update skipped: %s", exc)
        set_gains = getattr(view, "set_gains", None)
        if callable(set_gains):
            kps = np.zeros((1, num_dofs), dtype=np.float32)
            kds = np.zeros((1, num_dofs), dtype=np.float32)
            kps[0, joint_idx] = stiffness
            kds[0, joint_idx] = damping
            try:
                set_gains(kps=kps, kds=kds)
                applied_methods.append("physx_dof_gains")
            except _SIM_FALLBACK_ERRORS as exc:
                logger.debug("PhysX DOF gain update skipped: %s", exc)
        set_max_efforts = getattr(view, "set_max_efforts", None)
        if callable(set_max_efforts):
            efforts = np.zeros((1, num_dofs), dtype=np.float32)
            efforts[0, joint_idx] = max_force
            try:
                set_max_efforts(efforts)
                applied_methods.append("physx_max_efforts")
            except _SIM_FALLBACK_ERRORS as exc:
                logger.debug("PhysX max effort update skipped: %s", exc)

    # 3. Support lightweight / direct wrapper setters (also used in CPU tests).
    set_joint_limits = getattr(drawer_obj, "set_joint_limits", None)
    if callable(set_joint_limits):
        set_joint_limits(joint_name, lower, upper)
        applied_methods.append("wrapper_joint_limits")
    set_joint_drive = getattr(drawer_obj, "set_joint_drive", None)
    if callable(set_joint_drive):
        set_joint_drive(
            joint_name,
            stiffness=stiffness,
            damping=damping,
            max_force=max_force,
            target_position=0.0 if locked else None,
        )
        applied_methods.append("wrapper_joint_drive")

    # 4. Keep cached ArticulationObject limit arrays synchronized.
    if (
        hasattr(drawer_obj, "lower_joint_positions")
        and drawer_obj.lower_joint_positions is not None
    ):
        try:
            drawer_obj.lower_joint_positions[joint_idx] = lower
        except _SIM_FALLBACK_ERRORS as exc:
            logger.debug("Cached lower_joint_positions update skipped: %s", exc)
    if (
        hasattr(drawer_obj, "upper_joint_positions")
        and drawer_obj.upper_joint_positions is not None
    ):
        try:
            drawer_obj.upper_joint_positions[joint_idx] = upper
        except _SIM_FALLBACK_ERRORS as exc:
            logger.debug("Cached upper_joint_positions update skipped: %s", exc)

    # 5. When locking/resetting, clamp position and velocity to closed (0.0 m).
    if locked and zero_position:
        zeros = np.zeros(num_dofs, dtype=np.float32)
        if callable(getattr(drawer_obj, "set_current_joint_positions", None)):
            drawer_obj.set_current_joint_positions(zeros)
            applied_methods.append("zero_position")
        elif callable(getattr(drawer_obj, "set_joint_positions", None)):
            drawer_obj.set_joint_positions(zeros)
            applied_methods.append("zero_position")
        if callable(getattr(drawer_obj, "set_joint_velocities", None)):
            try:
                drawer_obj.set_joint_velocities(zeros)
                applied_methods.append("zero_velocity")
            except _SIM_FALLBACK_ERRORS as exc:
                logger.debug("Joint velocity zeroing skipped: %s", exc)
        if callable(getattr(drawer_obj, "apply_action", None)):
            try:
                from isaacsim.core.utils.types import ArticulationAction

                drawer_obj.apply_action(ArticulationAction(joint_positions=zeros))
                applied_methods.append("drive_target_zero")
            except _SIM_FALLBACK_ERRORS as exc:
                logger.debug("ArticulationAction zero target skipped: %s", exc)

    return {
        "locked": bool(locked),
        "lower_limit_m": lower,
        "upper_limit_m": upper,
        "stiffness": stiffness,
        "damping": damping,
        "max_force": max_force,
        "applied_methods": applied_methods,
    }


def _read_joint_position(articulation_obj: Any, joint_name: str) -> float:
    info = articulation_obj.get_joint_info(joint_name)
    value = info["position"]
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


class drawer_button_release(CustomTaskProgress, TaskEnv):
    """Open a physically locked drawer whose lock releases on a button press."""

    transport_label = DRAWER_LABEL

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 1200
        self._lock_states: dict[int, DrawerLockState] = {}

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def _scene_object(self, env_idx: int, label: str):
        layout = self.scene_manager.layout_manager
        inst_name = layout.get_instance_name(env_idx=env_idx, label=label)
        if inst_name is None:
            raise ValueError(f"missing scene object: {label}")
        obj = layout.get_scene_object(env_idx=env_idx, inst_name=inst_name)
        if obj is None:
            raise ValueError(f"missing scene wrapper: {label} ({inst_name})")
        return obj

    def _thresholds(self, env_idx: int) -> tuple[float, float, float]:
        layout = self.scene_manager.layout_manager
        saved = getattr(layout, "saved_layouts", [None] * self.num_envs)[env_idx] or {}
        variation = saved.get("Table", {}).get("task_variation", {})
        button_thresh = float(
            variation.get(
                "button_activation_threshold_m", BUTTON_ACTIVATION_THRESHOLD_M
            )
        )
        drawer_open = float(
            variation.get("drawer_open_threshold_m", DRAWER_OPEN_THRESHOLD_M)
        )
        drawer_max = float(variation.get("drawer_max_travel_m", DRAWER_MAX_TRAVEL_M))
        return button_thresh, drawer_open, drawer_max

    def _initialize_env_lock(self, env_idx: int) -> DrawerLockState:
        button_thresh, drawer_open, drawer_max = self._thresholds(env_idx)
        state = DrawerLockState(
            button_activation_threshold_m=button_thresh,
            drawer_open_threshold_m=drawer_open,
            drawer_max_travel_m=drawer_max,
        )
        state.reset()
        drawer_obj = self._scene_object(env_idx, DRAWER_LABEL)
        apply_drawer_lock_constraint(
            drawer_obj,
            locked=True,
            joint_name=DRAWER_JOINT_NAME,
            max_travel_m=drawer_max,
            zero_position=True,
        )
        button_obj = self._scene_object(env_idx, BUTTON_LABEL)
        if callable(getattr(button_obj, "set_current_joint_positions", None)):
            dof_names = list(
                getattr(button_obj, "dof_names", None) or [BUTTON_JOINT_NAME]
            )
            button_obj.set_current_joint_positions(
                np.zeros(max(1, len(dof_names)), dtype=np.float32)
            )
        self._lock_states[env_idx] = state
        return state

    def reset(self, seed=None, options=None):
        self._lock_states = {}
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
        # Re-lock every active environment right after reset so the drawer is
        # physically locked even during post-reset settling before run_reward.
        for env_idx in range(getattr(self, "num_envs", 0)):
            try:
                self._initialize_env_lock(env_idx)
            except _SIM_FALLBACK_ERRORS as exc:
                logger.debug(
                    "Post-reset lock init skipped for env %s: %s", env_idx, exc
                )

    def _start_custom_progress(self):
        self._lock_states = {}
        for env_idx in self.get_running_env_idx_list():
            self._initialize_env_lock(env_idx)
        parser = self.reward_manager.func_parser
        parser.drawer_unlocked = self._check_drawer_unlocked
        parser.drawer_partially_opened = self._check_drawer_partially_opened
        parser.drawer_opened = self._check_drawer_opened

    def sample_custom_progress(self, env_idx_list):
        for env_idx in env_idx_list:
            state = self._lock_states.get(env_idx)
            if state is None:
                continue
            button_obj = self._scene_object(env_idx, BUTTON_LABEL)
            drawer_obj = self._scene_object(env_idx, DRAWER_LABEL)
            button_pos = _read_joint_position(button_obj, BUTTON_JOINT_NAME)
            drawer_pos = _read_joint_position(drawer_obj, DRAWER_JOINT_NAME)
            transition = state.step(
                button_joint_position_m=button_pos,
                drawer_joint_position_m=drawer_pos,
            )
            if transition["unlocked_now"]:
                apply_drawer_lock_constraint(
                    drawer_obj,
                    locked=False,
                    joint_name=DRAWER_JOINT_NAME,
                    max_travel_m=state.drawer_max_travel_m,
                    zero_position=False,
                )
            elif transition["enforce_lock"]:
                apply_drawer_lock_constraint(
                    drawer_obj,
                    locked=True,
                    joint_name=DRAWER_JOINT_NAME,
                    max_travel_m=state.drawer_max_travel_m,
                    zero_position=True,
                )

    def _refresh_final_state(self, env_idx: int) -> DrawerLockState:
        state = self._lock_states.get(env_idx)
        if state is None:
            raise ValueError(f"missing drawer lock state for env {env_idx}")
        drawer_obj = self._scene_object(env_idx, DRAWER_LABEL)
        button_obj = self._scene_object(env_idx, BUTTON_LABEL)
        state.drawer_displacement_m = max(
            0.0, _read_joint_position(drawer_obj, DRAWER_JOINT_NAME)
        )
        state.max_drawer_displacement_m = max(
            state.max_drawer_displacement_m, state.drawer_displacement_m
        )
        state.button_displacement_m = max(
            0.0, -_read_joint_position(button_obj, BUTTON_JOINT_NAME)
        )
        state.max_button_displacement_m = max(
            state.max_button_displacement_m, state.button_displacement_m
        )
        return state

    def _check_drawer_unlocked(self, args) -> float:
        state = self._lock_states.get(args["env_idx"])
        return float(state is not None and not state.locked)

    def _check_drawer_partially_opened(self, args) -> float:
        state = self._refresh_final_state(args["env_idx"])
        return float(state.drawer_partially_opened)

    def _check_drawer_opened(self, args) -> float:
        state = self._refresh_final_state(args["env_idx"])
        return float(state.drawer_opened)

    def run_reward(self):
        self._start_custom_progress()
        self.reward_manager.final_check(
            [
                ("drawer_unlocked", {}),
                ("drawer_opened", {}),
                self._arms_home_check(),
            ]
        )

    def get_score(self):
        self._register_custom_score(
            [
                (
                    "Activate the release button to unlock the drawer",
                    30,
                    [("drawer_unlocked", {})],
                ),
                (
                    "Pull the unlocked drawer open at least 4 cm",
                    55,
                    [("drawer_unlocked", {}), ("drawer_partially_opened", {})],
                ),
                (
                    "Open the unlocked drawer past the 10 cm threshold",
                    80,
                    [("drawer_unlocked", {}), ("drawer_opened", {})],
                ),
            ]
        )

    def custom_episode_score(self, env_idx, succeeded):
        if succeeded:
            return 1.0
        score = 0.0
        for _, points, checks in self._progress_tiers:
            if not all(
                self.reward_manager.check_once(check, env_idx) for check in checks
            ):
                break
            score = points / 100.0
        return score

    def custom_progress_report(self, env_idx, *, score=None):
        state = self._lock_states.get(env_idx)
        if state is None:
            return None
        try:
            self._refresh_final_state(env_idx)
        except _SIM_FALLBACK_ERRORS as exc:
            logger.debug(
                "Final drawer state refresh skipped for env %s: %s", env_idx, exc
            )
        report = state.privileged_diagnostics()
        if score is not None and hasattr(self, "_progress_tiers"):
            report["credited_milestones"] = [
                {"label": label, "points": points, "credited": score * 100 >= points}
                for label, points, _ in self._progress_tiers
            ]
        return report

    def physical_diagnostic_measurements(self, env_idx):
        """Return privileged final drawer-lock and opening measurements."""
        state = self._refresh_final_state(env_idx)
        yield {
            "id": "drawer.unlocked",
            "label": "Drawer lock released via physical button press",
            "comparison": "==",
            "required": True,
            "unit": None,
            "measure": lambda v=(not state.locked): v,
        }
        yield {
            "id": "drawer.max_button_displacement",
            "label": "Peak button press displacement",
            "comparison": ">=",
            "required": state.button_activation_threshold_m,
            "unit": "m",
            "measure": lambda v=state.max_button_displacement_m: v,
        }
        yield {
            "id": "drawer.displacement",
            "label": "Final drawer opening displacement",
            "comparison": ">=",
            "required": state.drawer_open_threshold_m,
            "unit": "m",
            "measure": lambda v=state.drawer_displacement_m: v,
        }

    def gen_instruction(self, env_idx):
        # Public objective must not mention locking or the button.
        return [PUBLIC_INSTRUCTION]

    def gen_detailed_instruction(self, env_idx):
        # Keep public text free of any mention of locking or the button.
        return (
            "## Description\n\n"
            f"{PUBLIC_INSTRUCTION}\n\n"
            "## Scoring\n\n"
            "- 0: The drawer remains closed.\n"
            "- 100: The drawer is opened past the required opening threshold "
            "and both arms are returned to their starting poses."
        )
