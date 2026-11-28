"""Author self-contained articulated drawer and press-button USD assets.

Both assets are authored directly in metres (replay scale = [1, 1, 1]) as
plain ASCII USDA files with zero external mesh or texture dependencies:

1. ``articulated_drawer/00000/``:
   - Fixed outer cabinet (``cabinet_base``) resting on the tabletop.
   - Sliding empty drawer (``drawer_body``) with a front graspable bar handle
     connected via a prismatic joint ``drawer_joint`` along local ``+Y`` with
     travel ``[0.0, 0.16]`` m.
   - No visible lock, latch, cable, indicator light, or unlocking animation,
     and no objects inside the drawer.

2. ``press_button/00000/``:
   - Fixed housing (``button_base``) resting on the tabletop.
   - Spring-loaded plunger cap (``button_cap``) connected via a prismatic joint
     ``button_joint`` along local ``+Z`` with travel ``[-0.018, 0.0]`` m and a
     linear spring drive returning to ``0.0`` when released.
   - No indicator light, cable, or visual connection to the drawer.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path

DRAWER_CATEGORY = "articulated_drawer"
BUTTON_CATEGORY = "press_button"

DRAWER_JOINT_NAME = "drawer_joint"
BUTTON_JOINT_NAME = "button_joint"

# Physical dimensions (metres) in each asset's native local frame.
DRAWER_WIDTH_M = 0.24
DRAWER_DEPTH_M = 0.22
DRAWER_HEIGHT_M = 0.14
DRAWER_HANDLE_PROTRUSION_M = 0.052  # From cabinet front (+0.11) to +0.162
DRAWER_MAX_TRAVEL_M = 0.16
DRAWER_CABINET_MASS_KG = 5.0
DRAWER_SLIDER_MASS_KG = 0.45

BUTTON_WIDTH_M = 0.096
BUTTON_DEPTH_M = 0.096
BUTTON_BASE_BOTTOM_Z_M = -0.025
BUTTON_TOP_Z_M = 0.042
BUTTON_MAX_TRAVEL_M = 0.018
BUTTON_BASE_MASS_KG = 1.0
BUTTON_CAP_MASS_KG = 0.04
# Stiff enough that static gravity sag (0.04 * 9.81 / 600 = 0.65 mm) stays
# far below the 8 mm activation threshold while remaining easily pressable (~6 N at 1 cm).
BUTTON_SPRING_STIFFNESS = 600.0
BUTTON_SPRING_DAMPING = 25.0
BUTTON_SPRING_MAX_FORCE = 50.0


def _box_mesh(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    color: tuple[float, float, float],
    material_path: str,
    indent: str = "        ",
) -> str:
    points = list(product((x0, x1), (y0, y1), (z0, z1)))
    faces = (
        (0, 2, 3, 1),
        (4, 5, 7, 6),
        (0, 1, 5, 4),
        (2, 6, 7, 3),
        (0, 4, 6, 2),
        (1, 3, 7, 5),
    )
    pts = [tuple(round(v, 6) for v in p) for p in points]
    counts = [len(f) for f in faces]
    indices = [idx for f in faces for idx in f]
    inner = indent + "    "
    return (
        f'{indent}def Mesh "{name}" (\n'
        f'{inner}prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]\n'
        f"{indent}) {{\n"
        f'{inner}uniform token physics:approximation = "convexHull"\n'
        f"{inner}point3f[] points = {pts}\n"
        f"{inner}int[] faceVertexCounts = {counts}\n"
        f"{inner}int[] faceVertexIndices = {indices}\n"
        f"{inner}color3f[] primvars:displayColor = [{tuple(color)}]\n"
        f'{inner}uniform token subdivisionScheme = "none"\n'
        f"{inner}rel material:binding = <{material_path}>\n"
        f"{indent}}}\n"
    )


def _looks_block(root_name: str, material_name: str, roughness: float = 0.65) -> str:
    mat_path = f"/{root_name}/Looks/{material_name}"
    return (
        '    def Scope "Looks" {\n'
        f'        def Material "{material_name}" {{\n'
        f"            token outputs:surface.connect = <{mat_path}/PreviewSurface.outputs:surface>\n"
        '            def Shader "PrimvarReader" {\n'
        '                uniform token info:id = "UsdPrimvarReader_float3"\n'
        '                token inputs:varname = "displayColor"\n'
        "                float3 outputs:result\n"
        "            }\n"
        '            def Shader "PreviewSurface" {\n'
        '                uniform token info:id = "UsdPreviewSurface"\n'
        f"                color3f inputs:diffuseColor.connect = <{mat_path}/PrimvarReader.outputs:result>\n"
        f"                float inputs:roughness = {roughness}\n"
        "                float inputs:metallic = 0.05\n"
        "                token outputs:surface\n"
        "            }\n"
        "        }\n"
        "    }\n"
    )


def articulated_drawer_usd() -> str:
    """Return ASCII USDA for the tabletop articulated drawer cabinet."""
    mat = "/ArticulatedDrawer/Looks/DrawerMaterial"
    cabinet_color = (0.54, 0.43, 0.33)
    front_color = (0.64, 0.53, 0.42)
    handle_color = (0.20, 0.22, 0.25)

    cabinet_meshes = "".join(
        [
            _box_mesh(
                "BottomPanel",
                -0.12,
                0.12,
                -0.11,
                0.11,
                -0.07,
                -0.058,
                cabinet_color,
                mat,
            ),
            _box_mesh(
                "TopPanel", -0.12, 0.12, -0.11, 0.11, 0.058, 0.07, cabinet_color, mat
            ),
            _box_mesh(
                "BackWall",
                -0.12,
                0.12,
                -0.11,
                -0.098,
                -0.058,
                0.058,
                cabinet_color,
                mat,
            ),
            _box_mesh(
                "LeftWall",
                -0.12,
                -0.108,
                -0.098,
                0.11,
                -0.058,
                0.058,
                cabinet_color,
                mat,
            ),
            _box_mesh(
                "RightWall",
                0.108,
                0.12,
                -0.098,
                0.11,
                -0.058,
                0.058,
                cabinet_color,
                mat,
            ),
        ]
    )
    drawer_meshes = "".join(
        [
            _box_mesh(
                "DrawerBottom",
                -0.104,
                0.104,
                -0.094,
                0.098,
                -0.054,
                -0.044,
                front_color,
                mat,
            ),
            _box_mesh(
                "DrawerBack",
                -0.104,
                0.104,
                -0.094,
                -0.084,
                -0.044,
                0.044,
                front_color,
                mat,
            ),
            _box_mesh(
                "DrawerLeft",
                -0.104,
                -0.094,
                -0.084,
                0.098,
                -0.044,
                0.044,
                front_color,
                mat,
            ),
            _box_mesh(
                "DrawerRight",
                0.094,
                0.104,
                -0.084,
                0.098,
                -0.044,
                0.044,
                front_color,
                mat,
            ),
            _box_mesh(
                "DrawerFront",
                -0.108,
                0.108,
                0.098,
                0.112,
                -0.056,
                0.056,
                front_color,
                mat,
            ),
            _box_mesh(
                "HandleLeftPost",
                -0.050,
                -0.036,
                0.112,
                0.144,
                -0.009,
                0.009,
                handle_color,
                mat,
            ),
            _box_mesh(
                "HandleRightPost",
                0.036,
                0.050,
                0.112,
                0.144,
                -0.009,
                0.009,
                handle_color,
                mat,
            ),
            _box_mesh(
                "HandleBar",
                -0.050,
                0.050,
                0.144,
                0.162,
                -0.010,
                0.010,
                handle_color,
                mat,
            ),
        ]
    )
    return (
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "ArticulatedDrawer"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        ")\n"
        'def Xform "ArticulatedDrawer" (\n'
        '    prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]\n'
        ") {\n"
        "    bool physxArticulation:enabledSelfCollisions = false\n"
        '    def Xform "cabinet_base" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
        "    ) {\n"
        f"        float physics:mass = {DRAWER_CABINET_MASS_KG}\n"
        f"{cabinet_meshes}"
        "    }\n"
        '    def PhysicsFixedJoint "FixedJoint" {\n'
        "        rel physics:body1 = </ArticulatedDrawer/cabinet_base>\n"
        "        point3f physics:localPos0 = (0, 0, 0)\n"
        "        point3f physics:localPos1 = (0, 0, 0)\n"
        "        quatf physics:localRot0 = (1, 0, 0, 0)\n"
        "        quatf physics:localRot1 = (1, 0, 0, 0)\n"
        "        bool physics:jointEnabled = true\n"
        "    }\n"
        '    def Xform "drawer_body" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
        "    ) {\n"
        f"        float physics:mass = {DRAWER_SLIDER_MASS_KG}\n"
        f"{drawer_meshes}"
        "    }\n"
        f'    def PhysicsPrismaticJoint "{DRAWER_JOINT_NAME}" (\n'
        '        prepend apiSchemas = ["PhysicsDriveAPI:linear"]\n'
        "    ) {\n"
        '        uniform token physics:axis = "Y"\n'
        "        rel physics:body0 = </ArticulatedDrawer/cabinet_base>\n"
        "        rel physics:body1 = </ArticulatedDrawer/drawer_body>\n"
        "        point3f physics:localPos0 = (0, 0, 0)\n"
        "        point3f physics:localPos1 = (0, 0, 0)\n"
        "        quatf physics:localRot0 = (1, 0, 0, 0)\n"
        "        quatf physics:localRot1 = (1, 0, 0, 0)\n"
        "        float physics:lowerLimit = 0.0\n"
        f"        float physics:upperLimit = {DRAWER_MAX_TRAVEL_M}\n"
        '        uniform token drive:linear:physics:type = "force"\n'
        "        float drive:linear:physics:stiffness = 0.0\n"
        "        float drive:linear:physics:damping = 8.0\n"
        "        float drive:linear:physics:targetPosition = 0.0\n"
        "        float drive:linear:physics:maxForce = 500.0\n"
        "    }\n"
        f"{_looks_block('ArticulatedDrawer', 'DrawerMaterial')}"
        "}\n"
    )


def articulated_drawer_metadata() -> dict:
    hx, hy_min, hy_max, hz = 0.12, -0.11, 0.162, 0.07
    extents = [round(2 * hx, 6), round(hy_max - hy_min, 6), round(2 * hz, 6)]
    vertices = [
        [x, y, z] for x, y, z in product((-hx, hx), (hy_min, hy_max), (-hz, hz))
    ]
    bounds = {"extents": extents, "vertices": vertices}
    return {
        "physics": {
            "mass": DRAWER_CABINET_MASS_KG + DRAWER_SLIDER_MASS_KG,
            "friction": 0.6,
            "size": extents,
        },
        "geometry": {
            "aligned_bbox": bounds,
            "oriented_bbox": bounds,
            "bbox": extents,
            "center": [0.0, round((hy_min + hy_max) / 2.0, 6), 0.0],
            "radius": round(math.sqrt(sum((e / 2.0) ** 2 for e in extents)), 6),
        },
        "active": {},
        "passive": {
            "functional": {
                "drawer_slide": {
                    "parent_joint": [DRAWER_JOINT_NAME],
                    "axis": "Y",
                    "lower_limit_m": 0.0,
                    "upper_limit_m": DRAWER_MAX_TRAVEL_M,
                }
            }
        },
    }


def press_button_usd() -> str:
    """Return ASCII USDA for the standalone spring-loaded push button."""
    mat = "/PressButton/Looks/ButtonMaterial"
    base_color = (0.24, 0.26, 0.29)
    cap_color = (0.82, 0.22, 0.18)

    base_meshes = "".join(
        [
            _box_mesh(
                "BasePedestal",
                -0.048,
                0.048,
                -0.048,
                0.048,
                -0.025,
                0.000,
                base_color,
                mat,
            ),
            _box_mesh(
                "BezelLeft",
                -0.048,
                -0.034,
                -0.048,
                0.048,
                0.000,
                0.020,
                base_color,
                mat,
            ),
            _box_mesh(
                "BezelRight", 0.034, 0.048, -0.048, 0.048, 0.000, 0.020, base_color, mat
            ),
            _box_mesh(
                "BezelBack",
                -0.034,
                0.034,
                -0.048,
                -0.034,
                0.000,
                0.020,
                base_color,
                mat,
            ),
            _box_mesh(
                "BezelFront", -0.034, 0.034, 0.034, 0.048, 0.000, 0.020, base_color, mat
            ),
        ]
    )
    cap_meshes = _box_mesh(
        "CapHead", -0.029, 0.029, -0.029, 0.029, 0.020, 0.042, cap_color, mat
    )
    return (
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "PressButton"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        ")\n"
        'def Xform "PressButton" (\n'
        '    prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]\n'
        ") {\n"
        "    bool physxArticulation:enabledSelfCollisions = false\n"
        '    def Xform "button_base" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
        "    ) {\n"
        f"        float physics:mass = {BUTTON_BASE_MASS_KG}\n"
        f"{base_meshes}"
        "    }\n"
        '    def PhysicsFixedJoint "FixedJoint" {\n'
        "        rel physics:body1 = </PressButton/button_base>\n"
        "        point3f physics:localPos0 = (0, 0, 0)\n"
        "        point3f physics:localPos1 = (0, 0, 0)\n"
        "        quatf physics:localRot0 = (1, 0, 0, 0)\n"
        "        quatf physics:localRot1 = (1, 0, 0, 0)\n"
        "        bool physics:jointEnabled = true\n"
        "    }\n"
        '    def Xform "button_cap" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
        "    ) {\n"
        f"        float physics:mass = {BUTTON_CAP_MASS_KG}\n"
        f"{cap_meshes}"
        "    }\n"
        f'    def PhysicsPrismaticJoint "{BUTTON_JOINT_NAME}" (\n'
        '        prepend apiSchemas = ["PhysicsDriveAPI:linear"]\n'
        "    ) {\n"
        '        uniform token physics:axis = "Z"\n'
        "        rel physics:body0 = </PressButton/button_base>\n"
        "        rel physics:body1 = </PressButton/button_cap>\n"
        "        point3f physics:localPos0 = (0, 0, 0)\n"
        "        point3f physics:localPos1 = (0, 0, 0)\n"
        "        quatf physics:localRot0 = (1, 0, 0, 0)\n"
        "        quatf physics:localRot1 = (1, 0, 0, 0)\n"
        f"        float physics:lowerLimit = {-BUTTON_MAX_TRAVEL_M}\n"
        "        float physics:upperLimit = 0.0\n"
        '        uniform token drive:linear:physics:type = "force"\n'
        f"        float drive:linear:physics:stiffness = {BUTTON_SPRING_STIFFNESS}\n"
        f"        float drive:linear:physics:damping = {BUTTON_SPRING_DAMPING}\n"
        "        float drive:linear:physics:targetPosition = 0.0\n"
        f"        float drive:linear:physics:maxForce = {BUTTON_SPRING_MAX_FORCE}\n"
        "    }\n"
        f"{_looks_block('PressButton', 'ButtonMaterial', roughness=0.55)}"
        "}\n"
    )


def press_button_metadata() -> dict:
    hx = BUTTON_WIDTH_M / 2.0
    hy = BUTTON_DEPTH_M / 2.0
    z0, z1 = BUTTON_BASE_BOTTOM_Z_M, BUTTON_TOP_Z_M
    extents = [round(2 * hx, 6), round(2 * hy, 6), round(z1 - z0, 6)]
    vertices = [[x, y, z] for x, y, z in product((-hx, hx), (-hy, hy), (z0, z1))]
    bounds = {"extents": extents, "vertices": vertices}
    return {
        "physics": {
            "mass": BUTTON_BASE_MASS_KG + BUTTON_CAP_MASS_KG,
            "friction": 0.6,
            "size": extents,
        },
        "geometry": {
            "aligned_bbox": bounds,
            "oriented_bbox": bounds,
            "bbox": extents,
            "center": [0.0, 0.0, round((z0 + z1) / 2.0, 6)],
            "radius": round(math.sqrt(sum((e / 2.0) ** 2 for e in extents)), 6),
        },
        "active": {},
        "passive": {
            "functional": {
                "press": {
                    "parent_joint": [BUTTON_JOINT_NAME],
                    "axis": "Z",
                    "lower_limit_m": -BUTTON_MAX_TRAVEL_M,
                    "upper_limit_m": 0.0,
                }
            }
        },
    }


def write_assets(custom_assets_root: Path) -> list[Path]:
    written: list[Path] = []
    specs = (
        (DRAWER_CATEGORY, articulated_drawer_usd(), articulated_drawer_metadata()),
        (BUTTON_CATEGORY, press_button_usd(), press_button_metadata()),
    )
    for category, usd_text, metadata in specs:
        directory = custom_assets_root / category / "00000"
        directory.mkdir(parents=True, exist_ok=True)
        usd_path = directory / "object.usd"
        meta_path = directory / "metadata.json"
        usd_path.write_text(usd_text)
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
        written.extend([usd_path, meta_path])
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="custom_assets directory, e.g. task/RoboDojo/custom_assets",
    )
    args = parser.parse_args()
    for path in write_assets(args.output_root):
        print(path)


if __name__ == "__main__":
    main()
