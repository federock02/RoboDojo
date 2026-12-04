"""Build the seesaw asset and deterministic layouts for seeds 0 through 9."""

from __future__ import annotations

import argparse
import copy
from itertools import permutations, product
import json
import math
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
TASK = "seesaw_balance"
ASSET_CATEGORY = "seesaw_rig"
REFERENCE_TABLE = ROOT / "task/RoboDojo/custom_variant_reference_v1/support_dependent_transport.json"

TABLE_CENTER = (0.0, -0.05)
TABLE_SIZE = (1.4, 1.1, 0.05)
TABLE_CENTER_Z = 0.74
BEAM_PIVOT_HEIGHT = 0.10
BEAM_SIZE = (0.22, 0.60, 0.025)
BEAM_MASS_KG = 0.30
BEAM_CENTER_OF_MASS_Y_M = 0.068
BEAM_JOINT_STIFFNESS_NM_PER_DEG = 0.04
BEAM_JOINT_DAMPING_NM_S_PER_DEG = 0.008
BALANCE_TOLERANCE_DEG = 1.5
BEAM_COUNTERWEIGHT_Y = 0.17
BEAM_SLOT_X = (-0.055, 0.0, 0.055)
BEAM_SLOT_Y = -0.17
CUBE_SIDE = 0.05
CUBE_MASS_KG = 0.04
CUBE_START_POINTS = ((-0.27, -0.43), (-0.09, -0.43), (0.09, -0.43), (0.27, -0.43))
CUBE_COLORS = ((0.12, 0.38, 0.92), (0.92, 0.18, 0.12), (0.12, 0.72, 0.26), (0.72, 0.18, 0.82))
CUBE_LABELS = tuple(f"balance_cube_{index}" for index in range(1, 5))


def _tuple(values):
    return "(" + ", ".join(f"{float(value):.6f}" for value in values) + ")"


def _cube_prim(name, size, center, color, *, collidable=True):
    schema = 'prepend apiSchemas = ["PhysicsCollisionAPI"]' if collidable else ""
    return (
        f'        def Cube "{name}" (\n'
        f"            {schema}\n"
        "        ) {\n"
        "            double size = 1.0\n"
        f"            float3 xformOp:translate = {_tuple(center)}\n"
        f"            float3 xformOp:scale = {_tuple(size)}\n"
        '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]\n'
        f"            color3f primvars:displayColor = [{_tuple(color)}]\n"
        "            rel material:binding = </SeesawRig/Looks/SeesawMaterial>\n"
        "        }\n"
    )


def seesaw_usd() -> str:
    brown = (0.40, 0.27, 0.16)
    base_color = (0.28, 0.30, 0.32)
    weight_color = (0.92, 0.48, 0.08)
    slot_color = (0.25, 0.72, 0.64)
    base_shapes = _cube_prim("Foot", (0.16, 0.16, 0.018), (0.0, 0.0, 0.009), base_color) + _cube_prim(
        "Pedestal", (0.065, 0.065, 0.082), (0.0, 0.0, 0.059), base_color
    )
    beam_shapes = _cube_prim("Deck", BEAM_SIZE, (0.0, 0.0, 0.0), brown)
    beam_shapes += _cube_prim(
        "Counterweight",
        (0.085, 0.095, 0.045),
        (0.0, BEAM_COUNTERWEIGHT_Y, 0.028),
        weight_color,
    )
    for index, x in enumerate(BEAM_SLOT_X, start=1):
        beam_shapes += _cube_prim(
            f"BalanceMark{index}",
            (0.049, 0.049, 0.0006),
            (x, BEAM_SLOT_Y, BEAM_SIZE[2] / 2 + 0.0003),
            slot_color,
            collidable=False,
        )
    return (
        '#usda 1.0\n(\n    defaultPrim = "SeesawRig"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "SeesawRig" (\n'
        '    prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]\n'
        ") {\n"
        "    bool physxArticulation:enabledSelfCollisions = false\n"
        '    def Xform "seesaw_base" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
        "    ) {\n"
        "        float physics:mass = 5.0\n"
        f"{base_shapes}"
        "    }\n"
        '    def PhysicsFixedJoint "WorldFixedJoint" {\n'
        "        rel physics:body1 = </SeesawRig/seesaw_base>\n"
        "        point3f physics:localPos0 = (0, 0, 0)\n"
        "        point3f physics:localPos1 = (0, 0, 0)\n"
        "        quatf physics:localRot0 = (1, 0, 0, 0)\n"
        "        quatf physics:localRot1 = (1, 0, 0, 0)\n"
        "        bool physics:jointEnabled = true\n"
        "    }\n"
        '    def Xform "beam_body" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
        "    ) {\n"
        f"        float physics:mass = {BEAM_MASS_KG}\n"
        f"        point3f physics:centerOfMass = (0, {BEAM_CENTER_OF_MASS_Y_M}, 0)\n"
        "        float3 xformOp:translate = (0, 0, 0.1)\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        f"{beam_shapes}"
        "    }\n"
        '    def PhysicsRevoluteJoint "seesaw_joint" (\n'
        '        prepend apiSchemas = ["PhysicsDriveAPI:angular"]\n'
        "    ) {\n"
        '        uniform token physics:axis = "X"\n'
        "        rel physics:body0 = </SeesawRig/seesaw_base>\n"
        "        rel physics:body1 = </SeesawRig/beam_body>\n"
        "        point3f physics:localPos0 = (0, 0, 0.1)\n"
        "        point3f physics:localPos1 = (0, 0, 0)\n"
        "        quatf physics:localRot0 = (1, 0, 0, 0)\n"
        "        quatf physics:localRot1 = (1, 0, 0, 0)\n"
        "        float physics:lowerLimit = -15.0\n"
        "        float physics:upperLimit = 15.0\n"
        '        uniform token drive:angular:physics:type = "force"\n'
        f"        float drive:angular:physics:stiffness = {BEAM_JOINT_STIFFNESS_NM_PER_DEG}\n"
        f"        float drive:angular:physics:damping = {BEAM_JOINT_DAMPING_NM_S_PER_DEG}\n"
        "        float drive:angular:physics:targetPosition = 0.0\n"
        "        float drive:angular:physics:maxForce = 5.0\n"
        "    }\n"
        '    def Scope "Looks" {\n'
        '        def Material "SeesawMaterial" {\n'
        "            token outputs:surface.connect = </SeesawRig/Looks/SeesawMaterial/PreviewSurface.outputs:surface>\n"
        '            def Shader "PrimvarReader" {\n'
        '                uniform token info:id = "UsdPrimvarReader_float3"\n'
        '                token inputs:varname = "displayColor"\n'
        "                float3 outputs:result\n"
        "            }\n"
        '            def Shader "PreviewSurface" {\n'
        '                uniform token info:id = "UsdPreviewSurface"\n'
        "                color3f inputs:diffuseColor.connect = "
        "</SeesawRig/Looks/SeesawMaterial/PrimvarReader.outputs:result>\n"
        "                float inputs:roughness = 0.75\n"
        "                float inputs:metallic = 0.0\n"
        "                token outputs:surface\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
    )


def seesaw_metadata() -> dict:
    x, y, z0, z1 = 0.11, 0.30, 0.0, 0.151
    vertices = [[a, b, c] for a, b, c in product((-x, x), (-y, y), (z0, z1))]
    extents = [2 * x, 2 * y, z1 - z0]
    bounds = {"extents": extents, "vertices": vertices}
    return {
        "physics": {"mass": 5.3, "friction": 0.8, "size": extents},
        "geometry": {
            "aligned_bbox": bounds,
            "oriented_bbox": bounds,
            "bbox": extents,
            "center": [0.0, 0.0, (z0 + z1) / 2],
            "radius": 0.34,
        },
        "active": {},
        "passive": {
            "functional": {
                "balance": {
                    "parent_joint": ["seesaw_joint"],
                    "axis": "X",
                    "lower_limit_deg": -15.0,
                    "upper_limit_deg": 15.0,
                    "neutral_angle_deg": 0.0,
                }
            }
        },
    }


def _rigid_cube(label, position, color):
    side = CUBE_SIDE
    return {
        "category": "cube",
        "category_idx": 0,
        "group": None,
        "xlim": [position[0], position[0]],
        "ylim": [position[1], position[1]],
        "zlim": [side / 2 + 0.003, side / 2 + 0.003],
        "qpos": [1.0, 0.0, 0.0, 0.0],
        "rotate_deg": 0.0,
        "rotate_rand": False,
        "relative_plane": "Table",
        "place_tag": None,
        "margin": 0.0,
        "check_mode": "bbox",
        "need_check_stable": True,
        "label": label,
        "default_pos": [position[0], position[1], table_top() + side / 2 + 0.003],
        "default_ori": [1.0, 0.0, 0.0, 0.0],
        "scale": [side / 0.035] * 3,
        "physics": {
            "type": "rigid",
            "mass": CUBE_MASS_KG,
            "static_friction": 0.8,
            "dynamic_friction": 0.7,
            "restitution": 0.0,
        },
        "visual": {"color": list(color)},
    }


def table_top() -> float:
    return TABLE_CENTER_Z + TABLE_SIZE[2] / 2


def build_layout(seed: int, base: dict) -> dict:
    if not 0 <= seed <= 9:
        raise ValueError("seesaw_balance supports seeds 0 through 9")
    layout = {key: copy.deepcopy(base[key]) for key in ("Room", "Table", "Ground", "Background")}
    table = layout["Table"]
    table["scale"] = list(TABLE_SIZE)
    table["default_pos"] = [TABLE_CENTER[0], TABLE_CENTER[1], TABLE_CENTER_Z]
    table["default_ori"] = [1.0, 0.0, 0.0, 0.0]
    table["task_variation"] = {
        "version": 1,
        "task": TASK,
        "seed": seed,
        "balance_slots": [[x, BEAM_SLOT_Y, BEAM_PIVOT_HEIGHT + BEAM_SIZE[2] / 2 + CUBE_SIDE / 2] for x in BEAM_SLOT_X],
        "cube_side_m": CUBE_SIDE,
        "cube_mass_kg": CUBE_MASS_KG,
        "beam_angle_tolerance_deg": BALANCE_TOLERANCE_DEG,
    }
    starts = tuple(permutations(CUBE_START_POINTS))[seed]
    layout["Rigid"] = {
        "cube": [
            _rigid_cube(label, point, color)
            for label, point, color in zip(CUBE_LABELS, starts, CUBE_COLORS, strict=True)
        ]
    }
    position = [TABLE_CENTER[0], TABLE_CENTER[1], table_top()]
    layout["Articulation"] = {
        "seesaw_rig": [
            {
                "category": ASSET_CATEGORY,
                "category_idx": 0,
                "group": None,
                "xlim": [position[0], position[0]],
                "ylim": [position[1], position[1]],
                "zlim": [0.0, 0.0],
                "qpos": [1.0, 0.0, 0.0, 0.0],
                "rotate_deg": 0.0,
                "rotate_rand": False,
                "relative_plane": "Table",
                "place_tag": None,
                "margin": 0.0,
                "check_mode": "bbox",
                "need_check_stable": False,
                "label": "seesaw",
                "default_pos": position,
                "default_ori": [1.0, 0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "physics": {"type": "articulation", "reset_drive": True},
                "visual": {},
            }
        ]
    }
    layout["Geometry"] = {}
    return layout


def validate_balance_design() -> None:
    counterweight_moment_kg_m = BEAM_MASS_KG * BEAM_CENTER_OF_MASS_Y_M
    one_cube_moment_kg_m = CUBE_MASS_KG * abs(BEAM_SLOT_Y)
    if not math.isclose(
        counterweight_moment_kg_m,
        3 * one_cube_moment_kg_m,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("three cubes must balance the seesaw counterweight")
    for count in (2, 4):
        residual_torque_nm = (counterweight_moment_kg_m - count * one_cube_moment_kg_m) * 9.81
        residual_angle_deg = abs(residual_torque_nm) / BEAM_JOINT_STIFFNESS_NM_PER_DEG
        if residual_angle_deg <= BALANCE_TOLERANCE_DEG:
            raise ValueError(f"{count} cubes would meet the level tolerance ({residual_angle_deg:.3f} deg)")


def write_all(root: Path = ROOT) -> list[Path]:
    validate_balance_design()
    source = root / "task/RoboDojo/custom_assets" / ASSET_CATEGORY / "00000"
    source.mkdir(parents=True, exist_ok=True)
    usd = source / "object.usd"
    metadata = source / "metadata.json"
    usd.write_text(seesaw_usd())
    metadata.write_text(json.dumps(seesaw_metadata(), indent=2) + "\n")
    runtime = root / "Assets/Object/RoboDojo/Articulation" / ASSET_CATEGORY / "00000"
    runtime.mkdir(parents=True, exist_ok=True)
    shutil.copy2(usd, runtime / usd.name)
    shutil.copy2(metadata, runtime / metadata.name)

    base = json.loads(REFERENCE_TABLE.read_text())
    reference = build_layout(0, base)
    reference_dir = root / "task/RoboDojo/custom_variant_reference_v1"
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference_path = reference_dir / f"{TASK}.json"
    reference_path.write_text(json.dumps(reference, indent=2) + "\n")
    written = [usd, metadata, runtime / usd.name, runtime / metadata.name, reference_path]
    for seed in range(10):
        seed_layout = build_layout(seed, base)
        path = root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed) / f"{TASK}_0.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(seed_layout, indent=2) + "\n")
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    paths = write_all(args.root.resolve())
    print(f"Wrote {len(paths)} seesaw task and seed artifacts")


if __name__ == "__main__":
    main()
