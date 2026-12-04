"""Build the incline transport asset and deterministic seed layouts 0-9."""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from task.RoboDojo.tasks.incline_geometry import seeded_incline_pose
from task.RoboDojo.tasks.seeded_task_variants import (
    INCLINE_START_X_OFFSETS_M,
    generate_layout,
)

TASK = "incline_transport"
ASSET_CATEGORY = "incline_rig"
REFERENCE_TABLE = (
    ROOT / "task/RoboDojo/custom_variant_reference_v1/support_dependent_transport.json"
)
TABLE_CENTER = (0.0, -0.05)
TABLE_SIZE = (1.4, 1.1, 0.05)
TABLE_CENTER_Z = 0.74
TABLE_TOP_Z = TABLE_CENTER_Z + TABLE_SIZE[2] / 2
RAMP_LENGTH_M = 0.50
RAMP_WIDTH_M = 0.50
RAMP_THICKNESS_M = 0.018
RAMP_ANGLE_DEG = -18.0
RAMP_CENTER = (0.0, 0.185)
RAMP_ANGLE_RAD = math.radians(RAMP_ANGLE_DEG)
RAIL_WIDTH_M = 0.020
RAIL_HEIGHT_M = 0.018
CUBE_SIDE_M = 0.055
CUBE_MASS_KG = 0.15
CUBE_START_Y_M = 0.15
CUBE_START_X_OFFSETS_M = INCLINE_START_X_OFFSETS_M
TARGET_LOCAL_X_M = 0.0
TARGET_LOCAL_Y_M = -0.15
TARGET_SIDE_M = 0.14
TARGET_CENTER_TOLERANCE_M = (TARGET_SIDE_M - CUBE_SIDE_M) / 2.0
TARGET_PAD_THICKNESS_M = 0.001
RAMP_STATIC_FRICTION = 0.02
RAMP_DYNAMIC_FRICTION = 0.01
TARGET_STATIC_FRICTION = 1.5
TARGET_DYNAMIC_FRICTION = 1.2
BARRIER_WIDTH_M = RAMP_WIDTH_M + 0.04
BARRIER_DEPTH_M = 0.025
BARRIER_HEIGHT_M = 0.11
BARRIER_EDGE_CLEARANCE_M = 0.0075
RAMP_MASS_KG = 20.0


def rotate_x(point):
    x, y, z = (float(v) for v in point)
    c, s = math.cos(RAMP_ANGLE_RAD), math.sin(RAMP_ANGLE_RAD)
    return (x, c * y - s * z, s * y + c * z)


def ramp_root_position():
    y = RAMP_CENTER[1]
    z = (
        TABLE_TOP_Z
        + math.sin(abs(RAMP_ANGLE_RAD)) * RAMP_LENGTH_M / 2
        + math.cos(RAMP_ANGLE_RAD) * RAMP_THICKNESS_M / 2
    )
    return (RAMP_CENTER[0], y, z)


def barrier_geometry():
    local_center_y = RAMP_LENGTH_M / 2 + BARRIER_EDGE_CLEARANCE_M + BARRIER_DEPTH_M / 2
    return {
        "local_center_y_m": local_center_y,
        "local_outer_y_m": local_center_y + BARRIER_DEPTH_M / 2,
        "side_clearance_m": (BARRIER_WIDTH_M - RAMP_WIDTH_M) / 2,
    }


def _tuple(values):
    return "(" + ", ".join(f"{float(value):.6f}" for value in values) + ")"


def _cube_prim(
    name, size, center, color, *, collidable=True, angle_deg=0.0, target_pad=False
):
    api = 'prepend apiSchemas = ["PhysicsCollisionAPI"]' if collidable else ""
    physics_binding = (
        "            rel material:binding:physics = </InclineRig/Looks/TargetPhysicsMaterial>\n"
        if target_pad
        else "            rel material:binding:physics = </InclineRig/Looks/PhysicsMaterial>\n"
    )
    return (
        f'        def Cube "{name}" (\n            {api}\n        ) {{\n'
        "            double size = 1.0\n"
        f"            float3 xformOp:translate = {_tuple(center)}\n"
        f"            float3 xformOp:rotateXYZ = {_tuple((angle_deg, 0.0, 0.0))}\n"
        f"            float3 xformOp:scale = {_tuple(size)}\n"
        '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]\n'
        f"            color3f primvars:displayColor = [{_tuple(color)}]\n"
        "            rel material:binding = </InclineRig/Looks/VisualMaterial>\n"
        + physics_binding
        + "        }\n"
    )


def incline_usd():
    brown = (0.39, 0.27, 0.17)
    rail_color = (0.31, 0.22, 0.14)
    target_green = (0.18, 0.82, 0.28)
    pieces = _cube_prim(
        "RampDeck",
        (RAMP_WIDTH_M, RAMP_LENGTH_M, RAMP_THICKNESS_M),
        (0.0, 0.0, 0.0),
        brown,
        angle_deg=RAMP_ANGLE_DEG,
    )
    rail_x = RAMP_WIDTH_M / 2 - RAIL_WIDTH_M / 2
    rail_z = RAMP_THICKNESS_M / 2 + RAIL_HEIGHT_M / 2
    for name, x in (("LeftRail", -rail_x), ("RightRail", rail_x)):
        pieces += _cube_prim(
            name,
            (RAIL_WIDTH_M, RAMP_LENGTH_M, RAIL_HEIGHT_M),
            rotate_x((x, 0.0, rail_z)),
            rail_color,
            angle_deg=RAMP_ANGLE_DEG,
        )
    target_center = rotate_x(
        (
            TARGET_LOCAL_X_M,
            TARGET_LOCAL_Y_M,
            RAMP_THICKNESS_M / 2 + TARGET_PAD_THICKNESS_M / 2,
        )
    )
    pieces += _cube_prim(
        "HighFrictionTargetPad",
        (TARGET_SIDE_M, TARGET_SIDE_M, TARGET_PAD_THICKNESS_M),
        target_center,
        target_green,
        collidable=True,
        angle_deg=RAMP_ANGLE_DEG,
        target_pad=True,
    )
    _, _, root_z = ramp_root_position()
    barrier = (
        0.0,
        barrier_geometry()["local_center_y_m"],
        TABLE_TOP_Z + BARRIER_HEIGHT_M / 2 - root_z,
    )
    pieces += _cube_prim(
        "DownhillCatchBarrier",
        (BARRIER_WIDTH_M, BARRIER_DEPTH_M, BARRIER_HEIGHT_M),
        barrier,
        rail_color,
    )
    return (
        '#usda 1.0\n(\n    defaultPrim = "InclineRig"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "InclineRig" (\n'
        '    prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]\n'
        ") {\n"
        "    bool physxArticulation:enabledSelfCollisions = false\n"
        '    def Xform "incline_base" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
        "    ) {\n"
        f"        float physics:mass = {RAMP_MASS_KG}\n"
        f"{pieces}"
        "    }\n"
        '    def PhysicsFixedJoint "WorldFixedJoint" {\n'
        "        rel physics:body1 = </InclineRig/incline_base>\n"
        "        point3f physics:localPos0 = (0, 0, 0)\n"
        "        point3f physics:localPos1 = (0, 0, 0)\n"
        "        quatf physics:localRot0 = (1, 0, 0, 0)\n"
        "        quatf physics:localRot1 = (1, 0, 0, 0)\n"
        "        bool physics:jointEnabled = true\n"
        "    }\n"
        '    def Scope "Looks" {\n'
        '        def Material "VisualMaterial" {\n'
        "            token outputs:surface.connect = "
        "</InclineRig/Looks/VisualMaterial/PreviewSurface.outputs:surface>\n"
        '            def Shader "PrimvarReader" {\n'
        '                uniform token info:id = "UsdPrimvarReader_float3"\n'
        '                token inputs:varname = "displayColor"\n'
        "                float3 outputs:result\n"
        "            }\n"
        '            def Shader "PreviewSurface" {\n'
        '                uniform token info:id = "UsdPreviewSurface"\n'
        "                color3f inputs:diffuseColor.connect = "
        "</InclineRig/Looks/VisualMaterial/PrimvarReader.outputs:result>\n"
        "                float inputs:roughness = 0.82\n"
        "                float inputs:metallic = 0.0\n"
        "                token outputs:surface\n"
        "            }\n"
        "        }\n"
        '        def Material "PhysicsMaterial" (\n'
        '            prepend apiSchemas = ["PhysicsMaterialAPI"]\n'
        "        ) {\n"
        f"            float physics:staticFriction = {RAMP_STATIC_FRICTION}\n"
        f"            float physics:dynamicFriction = {RAMP_DYNAMIC_FRICTION}\n"
        "            float physics:restitution = 0.0\n"
        "        }\n"
        '        def Material "TargetPhysicsMaterial" (\n'
        '            prepend apiSchemas = ["PhysicsMaterialAPI"]\n'
        "        ) {\n"
        f"            float physics:staticFriction = {TARGET_STATIC_FRICTION}\n"
        f"            float physics:dynamicFriction = {TARGET_DYNAMIC_FRICTION}\n"
        "            float physics:restitution = 0.0\n"
        "        }\n"
        "    }\n}\n"
    )


def _rotated_box_vertices(size, center, angle_deg):
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    half = tuple(float(v) / 2 for v in size)
    vertices = []
    for sx, sy, sz in product((-1.0, 1.0), repeat=3):
        x, y, z = sx * half[0], sy * half[1], sz * half[2]
        vertices.append(
            [center[0] + x, center[1] + c * y - s * z, center[2] + s * y + c * z]
        )
    return vertices


def incline_metadata():
    rail_x = RAMP_WIDTH_M / 2 - RAIL_WIDTH_M / 2
    rail_z = RAMP_THICKNESS_M / 2 + RAIL_HEIGHT_M / 2
    marker_center = rotate_x(
        (
            TARGET_LOCAL_X_M,
            TARGET_LOCAL_Y_M,
            RAMP_THICKNESS_M / 2 + TARGET_PAD_THICKNESS_M / 2,
        )
    )
    root_z = ramp_root_position()[2]
    barrier_center = (
        0.0,
        barrier_geometry()["local_center_y_m"],
        TABLE_TOP_Z + BARRIER_HEIGHT_M / 2 - root_z,
    )
    features = [
        (
            (RAMP_WIDTH_M, RAMP_LENGTH_M, RAMP_THICKNESS_M),
            (0.0, 0.0, 0.0),
            RAMP_ANGLE_DEG,
        ),
        (
            (RAIL_WIDTH_M, RAMP_LENGTH_M, RAIL_HEIGHT_M),
            rotate_x((-rail_x, 0.0, rail_z)),
            RAMP_ANGLE_DEG,
        ),
        (
            (RAIL_WIDTH_M, RAMP_LENGTH_M, RAIL_HEIGHT_M),
            rotate_x((rail_x, 0.0, rail_z)),
            RAMP_ANGLE_DEG,
        ),
        (
            (TARGET_SIDE_M, TARGET_SIDE_M, TARGET_PAD_THICKNESS_M),
            marker_center,
            RAMP_ANGLE_DEG,
        ),
        ((BARRIER_WIDTH_M, BARRIER_DEPTH_M, BARRIER_HEIGHT_M), barrier_center, 0.0),
    ]
    points = [
        point
        for size, center, angle in features
        for point in _rotated_box_vertices(size, center, angle)
    ]
    lower = [min(p[axis] for p in points) for axis in range(3)]
    upper = [max(p[axis] for p in points) for axis in range(3)]
    extents = [upper[i] - lower[i] for i in range(3)]
    vertices = [
        [x, y, z] for x, y, z in product(*[(lower[i], upper[i]) for i in range(3)])
    ]
    bounds = {"extents": extents, "vertices": vertices}
    return {
        "physics": {
            "mass": RAMP_MASS_KG,
            "friction": RAMP_STATIC_FRICTION,
            "size": extents,
        },
        "geometry": {
            "aligned_bbox": bounds,
            "oriented_bbox": bounds,
            "bbox": extents,
            "center": [(lower[i] + upper[i]) / 2 for i in range(3)],
            "radius": math.sqrt(sum((e / 2) ** 2 for e in extents)),
        },
        "active": {},
        "passive": {
            "functional": {
                "incline": {
                    "slope_deg": abs(RAMP_ANGLE_DEG),
                    "ramp_static_friction": RAMP_STATIC_FRICTION,
                    "ramp_dynamic_friction": RAMP_DYNAMIC_FRICTION,
                    "target_static_friction": TARGET_STATIC_FRICTION,
                    "target_dynamic_friction": TARGET_DYNAMIC_FRICTION,
                    "goal_local_xy_m": [TARGET_LOCAL_X_M, TARGET_LOCAL_Y_M],
                    "downhill_barrier": True,
                }
            }
        },
    }


def build_layout(seed: int, base: dict) -> dict:
    if not 0 <= seed <= 9:
        raise ValueError("incline_transport supports seeds 0 through 9")
    layout = {
        key: copy.deepcopy(base[key])
        for key in ("Room", "Table", "Ground", "Background")
    }
    table = layout["Table"]
    table.update(
        scale=list(TABLE_SIZE),
        default_pos=[*TABLE_CENTER, TABLE_CENTER_Z],
        default_ori=[1.0, 0.0, 0.0, 0.0],
    )
    x_start = CUBE_START_X_OFFSETS_M[seed]
    table["task_variation"] = {
        "version": 1,
        "task": TASK,
        "seed": seed,
        "ramp_angle_deg": RAMP_ANGLE_DEG,
        "ramp_length_m": RAMP_LENGTH_M,
        "cube_side_m": CUBE_SIDE_M,
        "cube_start_local_xy_m": [x_start, CUBE_START_Y_M],
        "target_local_xy_m": [TARGET_LOCAL_X_M, TARGET_LOCAL_Y_M],
        "target_side_m": TARGET_SIDE_M,
        "downhill_barrier": barrier_geometry(),
    }
    root_position = list(ramp_root_position())
    root_orientation, cube_position, cube_quaternion, yaw_deg = seeded_incline_pose(
        seed,
        root_position,
        x_start,
        CUBE_START_Y_M,
        ramp_thickness_m=RAMP_THICKNESS_M,
        cube_side_m=CUBE_SIDE_M,
        ramp_angle_deg=RAMP_ANGLE_DEG,
    )
    layout["Table"]["task_variation"].update(
        ramp_yaw_deg=yaw_deg,
        slope_direction="left_to_right" if yaw_deg > 0 else "right_to_left",
    )
    layout["Articulation"] = {
        ASSET_CATEGORY: [
            {
                "category": ASSET_CATEGORY,
                "category_idx": 0,
                "group": None,
                "xlim": [root_position[0], root_position[0]],
                "ylim": [root_position[1], root_position[1]],
                "zlim": [0.0, 0.0],
                "qpos": root_orientation.tolist(),
                "rotate_deg": 0.0,
                "rotate_rand": False,
                "relative_plane": "Table",
                "place_tag": None,
                "margin": 0.0,
                "check_mode": "bbox",
                "need_check_stable": False,
                "label": "incline_rig",
                "default_pos": root_position,
                "default_ori": root_orientation.tolist(),
                "scale": [1.0, 1.0, 1.0],
                "physics": {"type": "articulation", "reset_drive": True},
                "visual": {},
            }
        ]
    }
    cube_position = cube_position.tolist()
    cube_quaternion = cube_quaternion.tolist()
    layout["Rigid"] = {
        "cube": [
            {
                "category": "cube",
                "category_idx": 0,
                "group": None,
                "xlim": [cube_position[0], cube_position[0]],
                "ylim": [cube_position[1], cube_position[1]],
                "zlim": [cube_position[2], cube_position[2]],
                "qpos": cube_quaternion,
                "rotate_deg": 0.0,
                "rotate_rand": False,
                "relative_plane": "Table",
                "place_tag": None,
                "margin": 0.0,
                "check_mode": "bbox",
                "need_check_stable": True,
                "label": "incline_cube",
                "default_pos": cube_position,
                "default_ori": cube_quaternion,
                "scale": [CUBE_SIDE_M / 0.035] * 3,
                "physics": {
                    "type": "rigid",
                    "mass": CUBE_MASS_KG,
                    "static_friction": RAMP_STATIC_FRICTION,
                    "dynamic_friction": RAMP_DYNAMIC_FRICTION,
                    "restitution": 0.0,
                },
                "visual": {"color": [0.95, 0.32, 0.08]},
            }
        ]
    }
    layout["Geometry"] = {}
    return layout


def validate_design():
    barrier = barrier_geometry()
    if barrier["local_outer_y_m"] <= RAMP_LENGTH_M / 2:
        raise ValueError("downhill barrier must intercept the ramp exit")
    if barrier["side_clearance_m"] >= CUBE_SIDE_M / 2:
        raise ValueError("cube could pass around the downhill barrier")
    if abs(RAMP_ANGLE_DEG) <= 14 or TARGET_LOCAL_Y_M >= CUBE_START_Y_M:
        raise ValueError("slope must be steeper and target must be uphill of the start")
    if len(set(CUBE_START_X_OFFSETS_M)) != 10:
        raise ValueError("seeds must produce ten distinct cube starting offsets")
    if (
        max(abs(x) for x in CUBE_START_X_OFFSETS_M) + CUBE_SIDE_M / 2
        >= RAMP_WIDTH_M / 2 - RAIL_WIDTH_M
    ):
        raise ValueError("cube starting positions must remain between the rails")
    for seed in range(10):
        root_q, position, cube_q, yaw = seeded_incline_pose(
            seed,
            ramp_root_position(),
            CUBE_START_X_OFFSETS_M[seed],
            CUBE_START_Y_M,
            ramp_thickness_m=RAMP_THICKNESS_M,
            cube_side_m=CUBE_SIDE_M,
            ramp_angle_deg=RAMP_ANGLE_DEG,
        )
        if not all(
            math.isfinite(float(v)) for v in (*root_q, *position, *cube_q)
        ) or yaw not in (-90, 90):
            raise ValueError("invalid seeded incline pose")


def write_all(root: Path = ROOT):
    validate_design()
    source = root / "task/RoboDojo/custom_assets" / ASSET_CATEGORY / "00000"
    source.mkdir(parents=True, exist_ok=True)
    usd_path = source / "object.usd"
    metadata_path = source / "metadata.json"
    usd_path.write_text(incline_usd())
    metadata_path.write_text(json.dumps(incline_metadata(), indent=2) + "\n")
    runtime = root / "Assets/Object/RoboDojo/Articulation" / ASSET_CATEGORY / "00000"
    runtime.mkdir(parents=True, exist_ok=True)
    shutil.copy2(usd_path, runtime / usd_path.name)
    shutil.copy2(metadata_path, runtime / metadata_path.name)
    base = json.loads(REFERENCE_TABLE.read_text())
    reference_path = root / "task/RoboDojo/custom_variant_reference_v1" / f"{TASK}.json"
    reference = build_layout(0, base)
    reference_path.write_text(json.dumps(reference, indent=2) + "\n")
    written = [
        usd_path,
        metadata_path,
        runtime / usd_path.name,
        runtime / metadata_path.name,
        reference_path,
    ]
    for seed in range(10):
        path = (
            root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed) / f"{TASK}_0.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(generate_layout(reference, TASK, seed), indent=2) + "\n"
        )
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    paths = write_all(args.root.resolve())
    print(f"Wrote {len(paths)} incline-transport task and seed artifacts")


if __name__ == "__main__":
    main()
