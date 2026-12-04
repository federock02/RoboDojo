"""Build realistic candidate tools and layouts for guarded loop retrieval."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "task/RoboDojo/tasks"))
from seeded_task_variants import TOOL_SELECT_RETRIEVAL_TASK, generate_layout

TASK = TOOL_SELECT_RETRIEVAL_TASK
TEMPLATE = ROOT / "task/RoboDojo/custom_variant_reference_v1/tool_pull_cube.json"
REFERENCE = ROOT / "task/RoboDojo/custom_variant_reference_v1/tool_select_retrieval.json"
ROOF_SLOT_WIDTH_M = 0.035
PADDLE_BLADE_WIDTH_M = 0.10

CATEGORIES = {
    "reaching_hook": ("Rigid", (0.035, 0.36, 0.080), 0.18),
    "silicone_paddle": ("Rigid", (0.10, 0.38, 0.045), 0.16),
    "loop_payload": ("Rigid", (0.062, 0.10, 0.095), 0.12),
    "retrieval_channel": ("Geometry", (0.20, 0.34, 0.142), 0.0),
}
COLORS = {
    "grip": (0.15, 0.22, 0.27),
    "accent": (0.92, 0.48, 0.12),
    "steel": (0.62, 0.66, 0.68),
    "paddle": (0.12, 0.43, 0.35),
    "payload": (0.83, 0.69, 0.43),
    "channel": (0.42, 0.45, 0.46),
}


def _box_points(center, size):
    cx, cy, cz = center
    sx, sy, sz = size
    return [
        (cx + x * sx / 2, cy + y * sy / 2, cz + z * sz / 2)
        for x, y, z in (
            (-1, -1, -1),
            (-1, -1, 1),
            (-1, 1, -1),
            (-1, 1, 1),
            (1, -1, -1),
            (1, -1, 1),
            (1, 1, -1),
            (1, 1, 1),
        )
    ]


def _faces(points, color, *, collision=True, material=None):
    counts = [4, 4, 4, 4, 4, 4]
    indices = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7]
    api = 'prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]' if collision else ""
    binding = f"        rel material:binding = </ToolSelect/Looks/{material}>\n" if material else ""
    return (
        f'    def Mesh "Part{_faces.serial}" ({api}) {{\n'
        '        uniform token physics:approximation = "convexHull"\n'
        f"        point3f[] points = {[tuple(round(v, 6) for v in p) for p in points]}\n"
        f"        int[] faceVertexCounts = {counts}\n"
        f"        int[] faceVertexIndices = {indices}\n"
        f"        color3f[] primvars:displayColor = [{tuple(color)}]\n"
        '        uniform token subdivisionScheme = "none"\n'
        f"{binding}"
        "    }\n"
    )


_faces.serial = 0


def _box(name, center, size, color, *, collision=True):
    points = _box_points(center, size)
    body = _faces(points, color, collision=collision)
    _faces.serial += 1
    return body.replace(f'"Part{_faces.serial - 1}"', f'"{name}"')


def _rod(name, start, end, radius, color, *, sides=12):
    a, b = tuple(start), tuple(end)
    axis = [b[i] - a[i] for i in range(3)]
    length = math.sqrt(sum(value * value for value in axis))
    if length < 1e-9:
        raise ValueError("rod endpoints must differ")
    direction = [value / length for value in axis]
    helper = [1.0, 0.0, 0.0] if abs(direction[0]) < 0.8 else [0.0, 1.0, 0.0]
    dot = sum(direction[i] * helper[i] for i in range(3))
    u = [helper[i] - dot * direction[i] for i in range(3)]
    norm = math.sqrt(sum(value * value for value in u))
    u = [value / norm for value in u]
    v = [
        direction[1] * u[2] - direction[2] * u[1],
        direction[2] * u[0] - direction[0] * u[2],
        direction[0] * u[1] - direction[1] * u[0],
    ]
    points = []
    for center in (a, b):
        points.extend(
            tuple(
                center[i]
                + radius * (math.cos(2 * math.pi * j / sides) * u[i] + math.sin(2 * math.pi * j / sides) * v[i])
                for i in range(3)
            )
            for j in range(sides)
        )
    counts = [sides, sides] + [4] * sides
    indices = list(range(sides - 1, -1, -1)) + list(range(sides, 2 * sides))
    for i in range(sides):
        j = (i + 1) % sides
        indices.extend((i, j, sides + j, sides + i))
    _faces.serial += 1
    return (
        f'    def Mesh "{name}" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]) {{\n'
        '        uniform token physics:approximation = "convexHull"\n'
        f"        point3f[] points = {[tuple(round(v, 6) for v in p) for p in points]}\n"
        f"        int[] faceVertexCounts = {counts}\n"
        f"        int[] faceVertexIndices = {indices}\n"
        f"        color3f[] primvars:displayColor = [{tuple(color)}]\n"
        '        uniform token subdivisionScheme = "none"\n'
        "    }\n"
    )


def _rounded_blade():
    outline = []
    # Rounded-end scraper head, about 10 cm wide and 7 cm long.
    for cx, cy, start in ((-0.036, 0.105, 90), (0.036, 0.105, 0), (0.036, 0.145, -90), (-0.036, 0.145, 180)):
        for step in range(5):
            angle = math.radians(start + 90 * step / 4)
            outline.append((cx + 0.014 * math.cos(angle), cy + 0.014 * math.sin(angle)))
    points = [(x, y, z) for z in (0.008, 0.020) for x, y in outline]
    n = len(outline)
    faces = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    faces.extend((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n))
    counts = [len(face) for face in faces]
    indices = [index for face in faces for index in face]
    _faces.serial += 1
    return (
        f'    def Mesh "RoundedScraperBlade" (prepend apiSchemas = '
        f'["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]) {{\n'
        '        uniform token physics:approximation = "convexHull"\n'
        f"        point3f[] points = {[tuple(round(v, 6) for v in p) for p in points]}\n"
        f"        int[] faceVertexCounts = {counts}\n"
        f"        int[] faceVertexIndices = {indices}\n"
        f"        color3f[] primvars:displayColor = [{COLORS['paddle']}]\n"
        '        uniform token subdivisionScheme = "none"\n'
        "    }\n"
    )


def rigid_usd(kind):
    parts = []
    if kind == "reaching_hook":
        parts += [_rod("Grip", (0, -0.19, 0.016), (0, -0.10, 0.016), 0.015, COLORS["grip"])]
        for y in (-0.175, -0.155, -0.135, -0.115):
            parts.append(
                _rod(
                    f"GripRib{int((y + 0.2) * 1000)}",
                    (0, y - 0.002, 0.016),
                    (0, y + 0.002, 0.016),
                    0.016,
                    COLORS["accent"],
                    sides=10,
                )
            )
        parts += [_rod("SteelShaft", (0, -0.10, 0.018), (0, 0.13, 0.018), 0.0055, COLORS["steel"])]
        hook_path = (
            (0, 0.12, 0.018),
            (0, 0.145, 0.018),
            (0, 0.166, 0.030),
            (0, 0.170, 0.050),
            (0, 0.160, 0.066),
            (0, 0.141, 0.068),
            (0, 0.128, 0.056),
        )
        parts += [
            _rod(f"HookCurve{i}", a, b, 0.006, COLORS["steel"])
            for i, (a, b) in enumerate(zip(hook_path, hook_path[1:]))
        ]
        root, mass = "ReachingHook", CATEGORIES[kind][2]
    elif kind == "silicone_paddle":
        parts += [_rod("WoodHandle", (0, -0.19, 0.016), (0, -0.10, 0.016), 0.014, COLORS["grip"])]
        parts += [_rod("HandleFerrule", (0, -0.105, 0.016), (0, -0.085, 0.016), 0.010, COLORS["accent"])]
        parts += [_rod("SteelNeck", (0, -0.09, 0.016), (0, 0.105, 0.016), 0.006, COLORS["steel"])]
        parts += [_rounded_blade()]
        root, mass = "SiliconePaddle", CATEGORIES[kind][2]
    elif kind == "loop_payload":
        parts += [_box("PackageBody", (0, 0, 0.025), (0.055, 0.06, 0.05), COLORS["payload"])]
        # A vertical, rounded metal eyelet projects from the front face of the package.
        ring_y, ring_z, rx, rz, tube = -0.034, 0.064, 0.018, 0.027, 0.0035
        ring = [
            (rx * math.cos(2 * math.pi * i / 20), ring_y, ring_z + rz * math.sin(2 * math.pi * i / 20))
            for i in range(21)
        ]
        parts += [
            _rod(f"Eyelet{i}", a, b, tube, COLORS["steel"], sides=8) for i, (a, b) in enumerate(zip(ring, ring[1:]))
        ]
        root, mass = "LoopPackage", CATEGORIES[kind][2]
    else:
        raise ValueError(kind)
    _faces.serial = 0
    return (
        f'#usda 1.0\n( defaultPrim = "{root}"\n    metersPerUnit = 1\n    upAxis = "Z" )\n'
        f'def Xform "{root}" (prepend apiSchemas = '
        '["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxContactReportAPI"]) {\n'
        f"    float physics:mass = {mass}\n"
        "    float physxContactReport:threshold = 0\n" + "".join(parts) + "}\n"
    )


def channel_usd():
    parts = []

    def add(name, center, size):
        parts.append(_box(name, center, size, COLORS["channel"]))

    # Open-front tray rails and a raised hood. The 3.5 cm center slot admits the
    # slim hook while excluding the wide paddle face and direct gripper access.
    for x in (-0.082, 0.082):
        add(f"SideWall{str(x).replace('-', 'M').replace('.', 'P')}", (x, 0, 0.040), (0.016, 0.34, 0.080))
    for x in (-0.05375, 0.05375):
        add(f"RoofRail{str(x).replace('-', 'M').replace('.', 'P')}", (x, 0.015, 0.135), (0.0725, 0.300, 0.012))
    # Front stop, with a wide low opening for the package to pass through.
    add("FrontStopLeft", (-0.077, -0.165, 0.033), (0.084, 0.014, 0.066))
    add("FrontStopRight", (0.077, -0.165, 0.033), (0.084, 0.014, 0.066))
    add("RearStop", (0, 0.168, 0.030), (0.18, 0.014, 0.060))
    parts.append(_box("TrayFloor", (0, 0, 0.002), (0.18, 0.34, 0.004), (0.52, 0.53, 0.52)))
    _faces.serial = 0
    return (
        '#usda 1.0\n( defaultPrim = "RetrievalChannel"\n    metersPerUnit = 1\n    upAxis = "Z" )\n'
        'def Xform "RetrievalChannel" {\n' + "".join(parts) + "}\n"
    )


def _metadata(kind):
    _, size, mass = CATEGORIES[kind]
    sx, sy, sz = size
    if kind == "loop_payload":
        # Actual local bounds include the forward eyelet and the body above z=0.
        lower, upper = (-sx / 2, -0.07, 0.0), (sx / 2, 0.03, 0.095)
        size = (sx, upper[1] - lower[1], upper[2] - lower[2])
        center = tuple((lower[i] + upper[i]) / 2 for i in range(3))
        vertices = [
            (center[0] + x * size[0] / 2, center[1] + y * size[1] / 2, center[2] + z * size[2] / 2)
            for x, y, z in (
                (-1, -1, -1),
                (-1, -1, 1),
                (-1, 1, -1),
                (-1, 1, 1),
                (1, -1, -1),
                (1, -1, 1),
                (1, 1, -1),
                (1, 1, 1),
            )
        ]
    else:
        center = (0.0, 0.0, sz / 2)
        vertices = [
            (x * sx / 2, y * sy / 2, center[2] + z * sz / 2)
            for x, y, z in (
                (-1, -1, -1),
                (-1, -1, 1),
                (-1, 1, -1),
                (-1, 1, 1),
                (1, -1, -1),
                (1, -1, 1),
                (1, 1, -1),
                (1, 1, 1),
            )
        ]
    bounds = {"vertices": vertices, "extents": list(size)}
    return {
        "physics": {"mass": mass, "friction": 0.55, "size": list(size)},
        "geometry": {
            "aligned_bbox": bounds,
            "oriented_bbox": bounds,
            "bbox": list(size),
            "center": list(center),
            "radius": math.sqrt(sum(v * v for v in size)) / 2,
        },
        "active": {},
    }


def build_assets():
    for category in CATEGORIES:
        stage, _, _ = CATEGORIES[category]
        source = ROOT / "task/RoboDojo/custom_assets" / category / "00000"
        runtime = ROOT / "Assets/Object/RoboDojo" / stage / category / "00000"
        source.mkdir(parents=True, exist_ok=True)
        runtime.mkdir(parents=True, exist_ok=True)
        usd = channel_usd() if category == "retrieval_channel" else rigid_usd(category)
        (source / "object.usd").write_text(usd)
        (source / "metadata.json").write_text(json.dumps(_metadata(category), indent=2) + "\n")
        shutil.copy2(source / "object.usd", runtime / "object.usd")
        shutil.copy2(source / "metadata.json", runtime / "metadata.json")


def build_reference(template):
    layout = copy.deepcopy(template)
    table = layout["Table"]
    top = table["default_pos"][2] + table["scale"][2] / 2
    native = copy.deepcopy(template["Rigid"]["cube"][0])

    def rigid(label, category, pos, color, mass):
        obj = copy.deepcopy(native)
        obj.update(
            label=label,
            category=category,
            category_idx=0,
            default_pos=pos,
            default_ori=[1.0, 0.0, 0.0, 0.0],
            qpos=[1.0, 0.0, 0.0, 0.0],
            rotate_deg=0.0,
            rotate_rand=False,
            scale=[1.0, 1.0, 1.0],
            relative_plane="Table",
            margin=0.0,
            need_check_stable=False,
            physics={
                "type": "rigid",
                "mass": mass,
                "static_friction": 0.55,
                "dynamic_friction": 0.45,
                "restitution": 0.0,
            },
            visual={},
        )
        for axis, value in zip(("xlim", "ylim", "zlim"), pos, strict=True):
            obj[axis] = [value, value]
        return obj

    hook = rigid("reaching_hook", "reaching_hook", [-0.22, -0.26, top], COLORS["steel"], 0.18)
    paddle = rigid("silicone_paddle", "silicone_paddle", [0.22, -0.26, top], COLORS["paddle"], 0.16)
    payload = rigid("loop_package", "loop_payload", [0.0, 0.23, top + 0.025], COLORS["payload"], 0.12)
    target = copy.deepcopy(template["Geometry"]["checkerboard"][0])
    target.update(
        label="target_zone",
        default_pos=[-0.22, -0.25, top + 0.0025],
        default_ori=[1.0, 0.0, 0.0, 0.0],
        qpos=[1.0, 0.0, 0.0, 0.0],
        rotate_deg=0.0,
        rotate_rand=False,
        scale=[0.24 / 0.2233600115334982] * 2 + [0.00625],
        physics={"type": "geometry", "collision": False},
        visual={"color": [0.1, 0.8, 0.2]},
        relative_plane="Table",
        margin=0.0,
    )
    channel = copy.deepcopy(target)
    channel.update(
        label="retrieval_channel",
        category="retrieval_channel",
        category_idx=0,
        default_pos=[0.0, 0.17, top],
        scale=[1.0, 1.0, 1.0],
        physics={"type": "geometry", "collision": True},
        visual={},
    )
    for obj in (target, channel):
        for axis, value in zip(("xlim", "ylim", "zlim"), obj["default_pos"], strict=True):
            obj[axis] = [value, value]
    layout["Rigid"] = {"reaching_hook": [hook], "silicone_paddle": [paddle], "loop_payload": [payload]}
    layout["Geometry"] = {"checkerboard": [target], "retrieval_channel": [channel]}
    layout["Table"]["task_variation"] = {"version": 1, "task": TOOL_SELECT_RETRIEVAL_TASK}
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=ROOT / "task/RoboDojo/custom_variant_reference_v1/tool_pull_cube.json"
    )
    parser.add_argument(
        "--output-reference",
        type=Path,
        default=ROOT / "task/RoboDojo/custom_variant_reference_v1/tool_select_retrieval.json",
    )
    args = parser.parse_args()
    build_assets()
    template = json.loads(args.reference.read_text())
    reference = build_reference(template)
    args.output_reference.parent.mkdir(parents=True, exist_ok=True)
    args.output_reference.write_text(json.dumps(reference, indent=2) + "\n")
    seed_root = ROOT / "Assets/Eval_Layout/RoboDojo/arx_x5"
    for seed in range(10):
        layout = generate_layout(reference, TOOL_SELECT_RETRIEVAL_TASK, seed)
        path = seed_root / str(seed) / f"{TOOL_SELECT_RETRIEVAL_TASK}_0.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(layout, indent=2) + "\n")
    print(args.output_reference)
    print(f"wrote ten seed layouts under {seed_root}")


if __name__ == "__main__":
    main()
