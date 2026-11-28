"""Build the checked-in reference layouts for support_dependent_transport and drawer_button_release."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "task/RoboDojo/tasks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from drawer_button_assets import (
    BUTTON_BASE_BOTTOM_Z_M,
    BUTTON_CATEGORY,
    DRAWER_CATEGORY,
    DRAWER_HEIGHT_M,
    DRAWER_MAX_TRAVEL_M,
)

REFERENCE_CUBE_ASSET_SIDE_M = 0.035
NATIVE_TARGET_SIDE_M = 0.2233600115334982

BLUE_BLOCK_SIDE_M = 0.16
ORANGE_CUBE_SIDE_M = 0.055
BLUE_TARGET_SIDE_M = 0.24
ORANGE_TARGET_SIDE_M = 0.14
BLUE_COLOR = [0.08, 0.35, 0.90]
ORANGE_COLOR = [0.98, 0.45, 0.05]
TARGET_VISUAL_CLEARANCE_M = 0.0025

SUPPORT_DEPENDENT_TASK = "support_dependent_transport"
DRAWER_BUTTON_TASK = "drawer_button_release"
BUTTON_ACTIVATION_THRESHOLD_M = 0.008
DRAWER_OPEN_THRESHOLD_M = 0.10


def _set_limits(obj: dict) -> None:
    for axis, value in zip(("xlim", "ylim", "zlim"), obj["default_pos"], strict=True):
        obj[axis] = [value, value]


def build_support_dependent(reference: dict) -> dict:
    layout = copy.deepcopy(reference)
    layout.pop("Articulation", None)
    table = layout["Table"]
    table_top = table["default_pos"][2] + table["scale"][2] / 2.0

    blue = copy.deepcopy(reference["Rigid"]["cube"][0])
    blue.update(
        label="blue_block",
        category="cube",
        category_idx=0,
        default_pos=[-0.18, -0.05, table_top + BLUE_BLOCK_SIDE_M / 2.0],
        default_ori=[1.0, 0.0, 0.0, 0.0],
        qpos=[1.0, 0.0, 0.0, 0.0],
        rotate_deg=0.0,
        rotate_rand=False,
        scale=[BLUE_BLOCK_SIDE_M / REFERENCE_CUBE_ASSET_SIDE_M] * 3,
        physics={
            "type": "rigid",
            "mass": 0.4,
            "static_friction": 0.6,
            "dynamic_friction": 0.5,
            "restitution": 0.0,
        },
        visual={"color": list(BLUE_COLOR)},
        relative_plane="Table",
        margin=0.0,
        need_check_stable=True,
    )

    orange = copy.deepcopy(reference["Rigid"]["cube"][0])
    orange.update(
        label="orange_cube",
        category="cube",
        category_idx=0,
        default_pos=[
            -0.18,
            -0.05,
            table_top + BLUE_BLOCK_SIDE_M + ORANGE_CUBE_SIDE_M / 2.0,
        ],
        default_ori=[1.0, 0.0, 0.0, 0.0],
        qpos=[1.0, 0.0, 0.0, 0.0],
        rotate_deg=0.0,
        rotate_rand=False,
        scale=[ORANGE_CUBE_SIDE_M / REFERENCE_CUBE_ASSET_SIDE_M] * 3,
        physics={
            "type": "rigid",
            "mass": 0.08,
            "static_friction": 0.65,
            "dynamic_friction": 0.55,
            "restitution": 0.0,
        },
        visual={"color": list(ORANGE_COLOR)},
        relative_plane="Table",
        margin=0.0,
        need_check_stable=True,
    )

    blue_target = copy.deepcopy(reference["Geometry"]["checkerboard"][0])
    blue_target.update(
        label="blue_target_zone",
        category="checkerboard",
        category_idx=0,
        default_pos=[0.22, 0.04, table_top + TARGET_VISUAL_CLEARANCE_M],
        default_ori=[1.0, 0.0, 0.0, 0.0],
        qpos=[1.0, 0.0, 0.0, 0.0],
        rotate_deg=0.0,
        rotate_rand=False,
        scale=[BLUE_TARGET_SIDE_M / NATIVE_TARGET_SIDE_M] * 2 + [0.00625],
        physics={"type": "geometry", "collision": False},
        visual={},
        relative_plane="Table",
        margin=0.0,
    )

    orange_target = copy.deepcopy(reference["Geometry"]["checkerboard"][0])
    orange_target.update(
        label="orange_target_zone",
        category="checkerboard",
        category_idx=0,
        default_pos=[0.22, -0.18, table_top + TARGET_VISUAL_CLEARANCE_M],
        default_ori=[1.0, 0.0, 0.0, 0.0],
        qpos=[1.0, 0.0, 0.0, 0.0],
        rotate_deg=0.0,
        rotate_rand=False,
        scale=[ORANGE_TARGET_SIDE_M / NATIVE_TARGET_SIDE_M] * 2 + [0.00625],
        physics={"type": "geometry", "collision": False},
        visual={},
        relative_plane="Table",
        margin=0.0,
    )

    for obj in (blue, orange, blue_target, orange_target):
        _set_limits(obj)

    layout["Rigid"] = {"cube": [blue, orange]}
    layout["Geometry"] = {"checkerboard": [blue_target, orange_target]}
    layout["Table"]["task_variation"] = {
        "version": 1,
        "task": SUPPORT_DEPENDENT_TASK,
        "cube_sides": {
            "blue_block": BLUE_BLOCK_SIDE_M,
            "orange_cube": ORANGE_CUBE_SIDE_M,
        },
        "blue_target_side": BLUE_TARGET_SIDE_M,
        "orange_target_side": ORANGE_TARGET_SIDE_M,
        "blue_target_shape": "square",
        "orange_target_shape": "square",
        "blue_target_color": list(BLUE_COLOR),
        "orange_target_color": list(ORANGE_COLOR),
        "pattern": "checker",
    }
    return layout


def build_drawer_button(reference: dict) -> dict:
    layout = copy.deepcopy(reference)
    table = layout["Table"]
    table_top = table["default_pos"][2] + table["scale"][2] / 2.0

    # Local +Y is the drawer opening direction; quaternion [0, 0, 0, 1] (180 deg Z)
    # aims the front handle and pull corridor toward the robot (-Y).
    drawer = {
        "category": DRAWER_CATEGORY,
        "category_idx": 0,
        "group": None,
        "xlim": [-0.08, -0.08],
        "ylim": [0.08, 0.08],
        "zlim": [table_top + DRAWER_HEIGHT_M / 2.0, table_top + DRAWER_HEIGHT_M / 2.0],
        "qpos": [0.0, 0.0, 0.0, 1.0],
        "rotate_deg": 180.0,
        "rotate_rand": False,
        "relative_plane": "Table",
        "place_tag": None,
        "margin": 0.0,
        "check_mode": "bbox",
        "need_check_stable": False,
        "label": "drawer",
        "default_pos": [-0.08, 0.08, table_top + DRAWER_HEIGHT_M / 2.0],
        "default_ori": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
        "physics": {
            "type": "articulation",
            "fixed_base": True,
            "reset_drive": True,
        },
        "visual": {},
    }

    button_z = table_top - BUTTON_BASE_BOTTOM_Z_M
    button = {
        "category": BUTTON_CATEGORY,
        "category_idx": 0,
        "group": None,
        "xlim": [0.18, 0.18],
        "ylim": [-0.14, -0.14],
        "zlim": [button_z, button_z],
        "qpos": [1.0, 0.0, 0.0, 0.0],
        "rotate_deg": 0.0,
        "rotate_rand": False,
        "relative_plane": "Table",
        "place_tag": None,
        "margin": 0.0,
        "check_mode": "bbox",
        "need_check_stable": False,
        "label": "button",
        "default_pos": [0.18, -0.14, button_z],
        "default_ori": [1.0, 0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "physics": {
            "type": "articulation",
            "fixed_base": True,
            "reset_drive": True,
        },
        "visual": {},
    }

    layout["Rigid"] = {}
    layout["Geometry"] = {}
    layout["Articulation"] = {
        DRAWER_CATEGORY: [drawer],
        BUTTON_CATEGORY: [button],
    }
    layout["Table"]["task_variation"] = {
        "version": 1,
        "task": DRAWER_BUTTON_TASK,
        "drawer_yaw_deg": 180.0,
        "drawer_max_travel_m": DRAWER_MAX_TRAVEL_M,
        "drawer_open_threshold_m": DRAWER_OPEN_THRESHOLD_M,
        "button_activation_threshold_m": BUTTON_ACTIVATION_THRESHOLD_M,
    }
    return layout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        f"{SUPPORT_DEPENDENT_TASK}.json": build_support_dependent(reference),
        f"{DRAWER_BUTTON_TASK}.json": build_drawer_button(reference),
    }
    for name, payload in outputs.items():
        path = args.output_dir / name
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    main()
