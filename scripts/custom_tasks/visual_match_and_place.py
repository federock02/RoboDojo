"""Build the visual-match assets and deterministic layouts for seeds 0-9."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from task.RoboDojo.tasks.visual_match_and_place_geometry import (
    CARD_SIDE_M,
    CARD_THICKNESS_M,
    COLORS,
    CUBE_MASS_KG,
    CUBE_SIDE_M,
    PATTERNS,
    TASK,
    TRAY_FLOOR_M,
    TRAY_OUTER_SIDE_M,
    TRAY_WALL_HEIGHT_M,
    TRAY_WALL_M,
    seed_layout,
)

TEMPLATE = ROOT / "task/RoboDojo/custom_variant_reference_v1/tool_select_retrieval.json"
ASSETS = {
    "visual_pattern_cube": ("Rigid", "visual_pattern_cube"),
    "visual_reference_card": ("Geometry", "visual_reference_card"),
    "visual_match_tray": ("Geometry", "visual_match_tray"),
}


def _tuple(values):
    return "(" + ", ".join(f"{float(value):.6f}" for value in values) + ")"


def _material(name: str, color: tuple[float, float, float], root_name: str) -> str:
    return (
        f'    def Material "{name}" {{\n'
        f"        token outputs:surface.connect = </{root_name}/Looks/{name}/Shader.outputs:surface>\n"
        '        def Shader "Shader" {\n'
        '            uniform token info:id = "UsdPreviewSurface"\n'
        f"            color3f inputs:diffuseColor = {_tuple(color)}\n"
        "            float inputs:roughness = 0.72\n"
        "            token outputs:surface\n"
        "        }\n"
        "    }\n"
    )


def _cube(name, size, center, color, material, root_name, *, collision=False):
    api = 'prepend apiSchemas = ["PhysicsCollisionAPI"]' if collision else ""
    return (
        f'    def Cube "{name}" ({api}) {{\n'
        "        double size = 1.0\n"
        f"        float3 xformOp:translate = {_tuple(center)}\n"
        f"        float3 xformOp:scale = {_tuple(size)}\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]\n'
        f"        color3f[] primvars:displayColor = [{_tuple(color)}]\n"
        f"        rel material:binding = </{root_name}/Looks/{material}>\n"
        "    }\n"
    )


def _usd_start(root_name, root_api=""):
    api = f"prepend apiSchemas = [{root_api}]" if root_api else ""
    return (
        "#usda 1.0\n(\n"
        f'    defaultPrim = "{root_name}"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        ")\n"
        f'def Xform "{root_name}" ({api}) {{\n'
    )


def _usd_end():
    return "}\n"


def _pattern_usd(root_name, pattern_id, *, card=False):
    side = CARD_SIDE_M if card else CUBE_SIDE_M
    thickness = CARD_THICKNESS_M if card else side
    base_color = COLORS["card"] if card else COLORS["body"]
    materials = dict(COLORS)
    body_usd = _cube(
        "CardBase" if card else "BlockBody",
        (side, side, thickness),
        (0.0, 0.0, thickness / 2 if card else 0.0),
        base_color,
        "base",
        root_name,
        collision=True,
    )
    tile_side = (side - (0.018 if card else 0.012)) / 2
    gap = 0.004
    tile_offset = tile_side / 2 + gap / 2
    tile_z = thickness + 0.00025 if card else side / 2 + 0.00025
    for index, color_name in enumerate(PATTERNS[pattern_id]):
        x = -tile_offset if index % 2 == 0 else tile_offset
        y = -tile_offset if index // 2 == 0 else tile_offset
        body_usd += _cube(
            f"PatternTile{index}",
            (tile_side, tile_side, 0.0005),
            (x, y, tile_z),
            materials[color_name],
            color_name,
            root_name,
        )
    looks = '    def Scope "Looks" {\n'
    for name in ("base", *COLORS.keys()):
        color = base_color if name == "base" else materials[name]
        looks += _material(name, color, root_name)
    looks += "    }\n"
    root_attrs = ""
    if not card:
        root_attrs = f"    float physics:mass = {CUBE_MASS_KG:.6f}\n"
    return (
        _usd_start(
            root_name,
            '"PhysicsRigidBodyAPI", "PhysicsMassAPI"' if not card else "",
        )
        + root_attrs
        + looks
        + body_usd
        + _usd_end()
    )


def _tray_usd():
    root_name = "VisualMatchTray"
    half = TRAY_OUTER_SIDE_M / 2
    wall_center = half - TRAY_WALL_M / 2
    body = _cube(
        "TrayFloor",
        (TRAY_OUTER_SIDE_M, TRAY_OUTER_SIDE_M, TRAY_FLOOR_M),
        (0.0, 0.0, TRAY_FLOOR_M / 2),
        COLORS["tray_floor"],
        "floor",
        root_name,
        collision=True,
    )
    wall_z = TRAY_FLOOR_M + TRAY_WALL_HEIGHT_M / 2
    body += _cube(
        "WallLeft",
        (TRAY_WALL_M, TRAY_OUTER_SIDE_M, TRAY_WALL_HEIGHT_M),
        (-wall_center, 0.0, wall_z),
        COLORS["tray"],
        "wall",
        root_name,
        collision=True,
    )
    body += _cube(
        "WallRight",
        (TRAY_WALL_M, TRAY_OUTER_SIDE_M, TRAY_WALL_HEIGHT_M),
        (wall_center, 0.0, wall_z),
        COLORS["tray"],
        "wall",
        root_name,
        collision=True,
    )
    body += _cube(
        "WallNear",
        (TRAY_OUTER_SIDE_M - 2 * TRAY_WALL_M, TRAY_WALL_M, TRAY_WALL_HEIGHT_M),
        (0.0, -wall_center, wall_z),
        COLORS["tray"],
        "wall",
        root_name,
        collision=True,
    )
    body += _cube(
        "WallFar",
        (TRAY_OUTER_SIDE_M - 2 * TRAY_WALL_M, TRAY_WALL_M, TRAY_WALL_HEIGHT_M),
        (0.0, wall_center, wall_z),
        COLORS["tray"],
        "wall",
        root_name,
        collision=True,
    )
    looks = '    def Scope "Looks" {\n'
    looks += _material("floor", COLORS["tray_floor"], root_name)
    looks += _material("wall", COLORS["tray"], root_name)
    looks += "    }\n"
    return _usd_start(root_name) + looks + body + _usd_end()


def _bounds_metadata(size, center, mass):
    sx, sy, sz = size
    cx, cy, cz = center
    vertices = [[cx + x * sx / 2, cy + y * sy / 2, cz + z * sz / 2] for x, y, z in product((-1, 1), repeat=3)]
    return {
        "physics": {"mass": mass, "friction": 0.55, "size": list(size)},
        "geometry": {
            "aligned_bbox": {"vertices": vertices, "extents": list(size)},
            "oriented_bbox": {"vertices": vertices, "extents": list(size)},
            "bbox": list(size),
            "center": list(center),
            "radius": sum((v / 2) ** 2 for v in size) ** 0.5,
        },
        "active": {},
    }


def _write_asset(root, category, index, usd, metadata):
    source = root / "task/RoboDojo/custom_assets" / category / f"{index:05d}"
    kind, runtime_category = ASSETS[category]
    runtime = root / f"Assets/Object/RoboDojo/{kind}/{runtime_category}/{index:05d}"
    source.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(parents=True, exist_ok=True)
    (source / "object.usd").write_text(usd)
    (source / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    shutil.copy2(source / "object.usd", runtime / "object.usd")
    shutil.copy2(source / "metadata.json", runtime / "metadata.json")
    return (
        source / "object.usd",
        source / "metadata.json",
        runtime / "object.usd",
        runtime / "metadata.json",
    )


def build_reference(template):
    layout = json.loads(json.dumps(template))
    layout.pop("task_variation", None)
    layout.pop("version", None)
    layout["Table"].pop("task_variation", None)
    table_top = layout["Table"]["default_pos"][2] + layout["Table"]["scale"][2] / 2
    cube_entries = []
    for index in range(len(PATTERNS)):
        cube_entries.append(
            {
                "label": f"candidate{index}",
                "relative_plane": "Table",
                "category_idx": index,
                "default_pos": [0.0, 0.0, table_top + CUBE_SIDE_M / 2],
                "default_ori": [1.0, 0.0, 0.0, 0.0],
            }
        )
    layout["Rigid"] = {"visual_pattern_cube": cube_entries}
    layout["Geometry"] = {
        "visual_reference_card": [
            {
                "label": "reference_card",
                "physics": {"type": "geometry", "collision": True},
                "category_idx": 0,
                "default_pos": [-0.40, 0.27, table_top],
                "default_ori": [1.0, 0.0, 0.0, 0.0],
            }
        ],
        "visual_match_tray": [
            {
                "label": "target_tray",
                "physics": {"type": "geometry", "collision": True},
                "category_idx": 0,
                "default_pos": [0.40, 0.27, table_top],
                "default_ori": [1.0, 0.0, 0.0, 0.0],
            }
        ],
    }
    return layout


def build_assets(root):
    written = []
    cube_meta = _bounds_metadata((CUBE_SIDE_M,) * 3, (0.0, 0.0, 0.0), CUBE_MASS_KG)
    card_meta = _bounds_metadata(
        (CARD_SIDE_M, CARD_SIDE_M, CARD_THICKNESS_M),
        (0.0, 0.0, CARD_THICKNESS_M / 2),
        0.0,
    )
    tray_meta = _bounds_metadata(
        (
            TRAY_OUTER_SIDE_M,
            TRAY_OUTER_SIDE_M,
            TRAY_FLOOR_M + TRAY_WALL_HEIGHT_M,
        ),
        (
            0.0,
            0.0,
            (TRAY_FLOOR_M + TRAY_WALL_HEIGHT_M) / 2,
        ),
        0.0,
    )
    for pattern_id in range(len(PATTERNS)):
        written.extend(
            _write_asset(
                root,
                "visual_pattern_cube",
                pattern_id,
                _pattern_usd("VisualPatternCube", pattern_id),
                cube_meta,
            )
        )
        written.extend(
            _write_asset(
                root,
                "visual_reference_card",
                pattern_id,
                _pattern_usd("VisualReferenceCard", pattern_id, card=True),
                card_meta,
            )
        )
    written.extend(_write_asset(root, "visual_match_tray", 0, _tray_usd(), tray_meta))
    return written


def write_all(root=ROOT, seeds=range(10)):
    root = Path(root).resolve()
    table_root = root / "task/RoboDojo/custom_variant_reference_v1"
    reference_path = table_root / f"{TASK}.json"
    template = json.loads(TEMPLATE.read_text())
    reference = build_reference(template)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text(json.dumps(reference, indent=2) + "\n")
    written = [reference_path, *build_assets(root)]
    for seed in seeds:
        path = root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed) / f"{TASK}_0.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(seed_layout(reference, seed), indent=2) + "\n")
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(10))
    args = parser.parse_args()
    paths = write_all(args.root, args.seeds)
    print(f"Wrote {len(paths)} visual-match assets and seed layouts")


if __name__ == "__main__":
    main()
