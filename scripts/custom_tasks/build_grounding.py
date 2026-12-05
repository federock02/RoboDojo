"""Generate the five paired grounding scenes into one RoboDojo checkout."""

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.custom_tasks.visual_match_and_place import (
    _bounds_metadata,
    _usd_end,
    _usd_start,
)
from task.RoboDojo.tasks.grounding_scenes import (
    BALL_RADIUS,
    BOX_HALF,
    BOX_HEIGHT,
    CUBE_HALF,
    OPENINGS,
    TASKS,
    TRAY_FLOOR,
    TRAY_HALF,
    objects_for,
)

BLUE = (0.06, 0.22, 0.85)
GREEN = (0.12, 0.68, 0.26)
GRAY = (0.58, 0.60, 0.61)
ORANGE = (0.95, 0.40, 0.08)


def shape(name, kind, center, dimensions, color, collision=True):
    api = ' (prepend apiSchemas = ["PhysicsCollisionAPI"])' if collision else ""
    if kind == "Cube":
        attrs = f"double size = 1\n        float3 xformOp:scale = {tuple(dimensions)}"
        ops = '["xformOp:translate","xformOp:scale"]'
    elif kind == "Sphere":
        attrs = f"double radius = {dimensions[0]}"
        ops = '["xformOp:translate"]'
    else:
        attrs = f'double radius = {dimensions[0]}\n        double height = {dimensions[1]}\n        token axis = "Z"'
        ops = '["xformOp:translate"]'
    opacity = 0.28 if name.startswith("Glass") else 1.0
    return f'''    def {kind} "{name}"{api} {{
        {attrs}
        float3 xformOp:translate = {tuple(center)}
        uniform token[] xformOpOrder = {ops}
        color3f[] primvars:displayColor = [{tuple(color)}]
        float[] primvars:displayOpacity = [{opacity}]
    }}
'''


def asset(name):
    mass = 0.09
    if name in {"cube", "orange_cube"}:
        size = (2 * CUBE_HALF,) * 3
        parts = [shape("Block", "Cube", (0, 0, 0), size, BLUE if name == "cube" else ORANGE)]
    elif name == "ball":
        size = (2 * BALL_RADIUS,) * 3
        parts = [shape("Ball", "Sphere", (0, 0, 0), (BALL_RADIUS,), ORANGE)]
    elif name == "line":
        mass = 0
        size = (0.004, 0.49, 0.001)
        parts = [shape("Mark", "Cube", (0, 0, 0), size, GRAY, False)]
    elif name in {"bottle", "cylinder"}:
        bottle = name == "bottle"
        size = (0.044, 0.044, 0.092 if bottle else 0.048)
        parts = [
            shape(
                "Body",
                "Cylinder",
                (0, 0, -0.013 if bottle else 0),
                (0.022, 0.066 if bottle else 0.048),
                GREEN,
            )
        ]
        if bottle:
            parts.append(shape("Neck", "Cylinder", (0, 0, 0.033), (0.011, 0.026), GREEN))
    else:
        mass = 0
        box = name in OPENINGS
        half = BOX_HALF if box else TRAY_HALF
        height = BOX_HEIGHT if box else 0.027
        thick = 0.004
        color = GREEN if name in {"tray", "striped_green_tray"} else GRAY
        size = (2 * half, 2 * half, height)
        parts = [
            shape(
                "Floor",
                "Cube",
                (0, 0, TRAY_FLOOR / 2),
                (2 * half, 2 * half, TRAY_FLOOR),
                color,
            )
        ]
        for sign in (-1, 1):
            tag = "Pos" if sign > 0 else "Neg"
            prefix = "Glass" if box else "Wall"
            parts.extend(
                [
                    shape(
                        prefix + "X" + tag,
                        "Cube",
                        (sign * (half - thick / 2), 0, height / 2),
                        (thick, 2 * half, height),
                        color,
                    ),
                    shape(
                        prefix + "Y" + tag,
                        "Cube",
                        (0, sign * (half - thick / 2), height / 2),
                        (2 * half - 2 * thick, thick, height),
                        color,
                    ),
                ]
            )
            if box:
                opening = OPENINGS[name]
                span = half - opening / 2
                parts.extend(
                    [
                        shape(
                            "TopX" + tag,
                            "Cube",
                            (sign * (half - span / 2), 0, height - thick / 2),
                            (span, 2 * half, thick),
                            GRAY,
                        ),
                        shape(
                            "TopY" + tag,
                            "Cube",
                            (0, sign * (half - span / 2), height - thick / 2),
                            (opening, span, thick),
                            GRAY,
                        ),
                    ]
                )
        if name.startswith("striped"):
            for i in range(5):
                parts.append(
                    shape(
                        "Stripe" + str(i),
                        "Cube",
                        ((i - 2) * 0.024, 0, TRAY_FLOOR + 0.0003),
                        (0.009, 0.13, 0.0005),
                        (0.98, 0.98, 0.98),
                        False,
                    )
                )
    root_name = "GroundingObject"
    api = '"PhysicsRigidBodyAPI", "PhysicsMassAPI"' if mass else ""
    center = (0, 0, size[2] / 2) if not mass and name != "line" else (0, 0, 0)
    usd = (
        _usd_start(root_name, api)
        + (f"    float physics:mass = {mass}\n" if mass else "")
        + "".join(parts)
        + _usd_end()
    )
    return usd, _bounds_metadata(size, center, mass)


def write(root, seeds, tasks=TASKS):
    template = root / "task/RoboDojo/custom_variant_reference_v1/support_dependent_transport.json"
    base = json.loads(template.read_text())
    for task in tasks:
        for seed in seeds:
            variant = "invalid" if seed % 2 else "valid"
            shift = ((seed // 2) % 9 - 4) * 0.007
            layout = {k: v for k, v in base.items() if k not in {"Rigid", "Geometry", "Articulation"}}
            layout["Table"] = dict(
                layout["Table"],
                task_variation={"version": 1, "seed": seed, "task": task},
            )
            top = layout["Table"]["default_pos"][2] + layout["Table"]["scale"][2] / 2
            for asset_name, label, x, y, z, fixed in objects_for(task, variant, shift):
                kind = "Geometry" if fixed else "Rigid"
                category = "grounding_" + asset_name
                entry = dict(
                    label=label,
                    category=category,
                    scale=[1, 1, 1],
                    category_idx=0,
                    relative_plane="Table",
                    default_pos=[x, y, top + z],
                    default_ori=[1, 0, 0, 0],
                    physics={"type": "geometry", "collision": asset_name != "line"}
                    if fixed
                    else {"type": "rigid", "mass": 0.09},
                )
                layout.setdefault(kind, {}).setdefault(category, []).append(entry)
                path = root / "Assets/Object/RoboDojo" / kind / category / "00000"
                path.mkdir(parents=True, exist_ok=True)
                usd, meta = asset(asset_name)
                (path / "object.usd").write_text(usd)
                (path / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
            replay = root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed) / (task + "_0.json")
            replay.parent.mkdir(parents=True, exist_ok=True)
            replay.write_text(json.dumps(layout, indent=2) + "\n")
            if seed == 0:
                (template.parent / (task + ".json")).write_bytes(replay.read_bytes())
                cfg = {}
                for kind in ("Rigid", "Geometry"):
                    for category, objs in layout.get(kind, {}).items():
                        for obj in objs:
                            cfg.setdefault(kind, []).append(
                                {
                                    "common": {
                                        "relative_plane": "Table",
                                        "physics": obj["physics"],
                                        "rotate_rand": False,
                                        "margin": 0,
                                    },
                                    "category": [{"name": category, "index": [0]}],
                                    "select_mode": {
                                        "nums": [1],
                                        "mode": "unique",
                                        "label": [obj["label"]],
                                    },
                                }
                            )
                (root / "task/RoboDojo/config" / (task + ".yml")).write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    args = parser.parse_args()
    write(args.root, args.seeds, args.tasks)
