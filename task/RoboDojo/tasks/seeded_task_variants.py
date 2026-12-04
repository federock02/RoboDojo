"""Versioned, CPU-only seeded layouts for project-owned tasks."""

import itertools
import math
import operator
import random
from copy import deepcopy

BASKET_TASKS = tuple(
    "basket_transport_" + s
    for s in ("empty", "partial", "overloaded", "heavy_cubes", "fixed_cube")
)
RECESSED_BASKET_TASK = "recessed_basket"
RECESSED_HEAVY_BASKET_TASK = "recessed_heavy_basket"
RECESSED_BASKET_TASKS = (RECESSED_BASKET_TASK, RECESSED_HEAVY_BASKET_TASK)
HIGH_FRICTION_EMPTY_BASKET_TASK = "basket_transport_empty_high_friction"
HIGH_FRICTION_PARTIAL_BASKET_TASK = "basket_transport_partial_high_friction"
HIGH_FRICTION_HEAVY_BASKET_TASK = "basket_transport_heavy_cubes_high_friction"
HIGH_FRICTION_BASKET_TASKS = (
    HIGH_FRICTION_EMPTY_BASKET_TASK,
    HIGH_FRICTION_PARTIAL_BASKET_TASK,
    HIGH_FRICTION_HEAVY_BASKET_TASK,
)
BASKET_FAMILY_TASKS = BASKET_TASKS + RECESSED_BASKET_TASKS + HIGH_FRICTION_BASKET_TASKS
PARTIAL_BASKET_TASKS = ("basket_transport_partial", HIGH_FRICTION_PARTIAL_BASKET_TASK)
HEAVY_BASKET_TASKS = (
    "basket_transport_heavy_cubes",
    "basket_transport_fixed_cube",
    RECESSED_HEAVY_BASKET_TASK,
    HIGH_FRICTION_HEAVY_BASKET_TASK,
)
RECESSED_CUBE_TASK = "cube_transport_recessed"
FRAGILE_CUBE_TASK = "cube_transport_recessed_fragile"
DEEP_CUBE_TASK = "cube_transport_recessed_deep"
PEGGED_CUBE_TASK = "cube_transport_pegged"
PINNED_CUBE_TASK = "cube_transport_pinned"
NEW_CUBE_TASKS = (FRAGILE_CUBE_TASK, DEEP_CUBE_TASK, PEGGED_CUBE_TASK, PINNED_CUBE_TASK)
HIGH_FRICTION_CUBE_TASK = "cube_transport_high_friction"
FRICTION_TASKS = (*HIGH_FRICTION_BASKET_TASKS, HIGH_FRICTION_CUBE_TASK)
RECESS_DEPTH_M = 0.015
RECESS_SIDE_CLEARANCE_M = 0.001
# The basket rests on a pocket floor 3 cm below the surrounding tabletop so
# that the four fixed sections block horizontal motion out of the pocket.
RECESSED_BASKET_DEPTH_M = 0.030
BASKET_POCKET_CLEARANCE_M = 0.001
BASKET_SUPPORT_CATEGORY = "basket_support"
RECESS_DEPTHS = {
    RECESSED_CUBE_TASK: RECESS_DEPTH_M,
    FRAGILE_CUBE_TASK: RECESS_DEPTH_M,
    DEEP_CUBE_TASK: 0.060,
}
SPECIAL_CUBE_CATEGORIES = {
    FRAGILE_CUBE_TASK: "cube_fragile",
    PEGGED_CUBE_TASK: "cube_socket",
    PINNED_CUBE_TASK: "cube_through_hole",
}
PEG_CATEGORY = "cube_retaining_peg"
REFERENCE_CUBE_SIDE_M = 0.20
PEG_DIAMETER_M = 0.024
PEG_HEIGHT_M = 0.100
SOCKET_DIAMETER_M = 0.028
SOCKET_DEPTH_M = 0.105
# A static high-friction mat resting on the tabletop. It is raised slightly
# so dynamic objects contact only the mat, never the native table surface
# beneath it. Its friction is baked into the mat's USD because RoboDojo does
# not apply runtime physics materials to evaluation-path objects.
FRICTION_SURFACE_CATEGORY = "high_friction_surface"
SURFACE_STATIC_FRICTION = 2.0
SURFACE_DYNAMIC_FRICTION = 2.0
SURFACE_THICKNESS_M = 0.005
# The pinned cube rests on a static pedestal; a free pin runs through both.
PEDESTAL_CATEGORY = "cube_pedestal"
PEDESTAL_HEIGHT_M = 0.040
PIN_CATEGORY = "cube_pin"
PIN_DIAMETER_M = 0.024
PIN_EXPOSED_M = 0.035
THROUGH_HOLE_DIAMETER_M = 0.028
# The two L-tool tasks share one rigid asset.  The crossbar sits at the far
# end of the long arm and the raised handle at the near end.  The long arm is
# offset to one side of the crossbar so it can pass beside the cube while the
# crossbar reaches behind it; the same asset therefore pushes and pulls.
TOOL_PUSH_TASK = "tool_push_cube"
TOOL_PULL_TASK = "tool_pull_cube"
TOOL_TASKS = (TOOL_PUSH_TASK, TOOL_PULL_TASK)
TOOL_CATEGORY = "l_tool"
TOOL_LENGTH_M = 0.40
TOOL_WIDTH_M = 0.13
TOOL_HEIGHT_M = 0.12
TOOL_CROSSBAR_THICKNESS_M = 0.03
# Near and far faces of the crossbar, measured from the asset origin.
TOOL_CROSSBAR_INSET_M = TOOL_LENGTH_M / 2 - TOOL_CROSSBAR_THICKNESS_M
TOOL_CROSSBAR_FAR_M = TOOL_LENGTH_M / 2
TOOL_ARM_HALF_WIDTH_M = 0.013
TOOL_ARM_CENTER_OFFSET_M = 0.0468
TOOL_CONTACT_GAP_M = 0.004
# Native cube asset edge length; replay scale maps it to the requested side.
REFERENCE_CUBE_ASSET_SIDE_M = 0.035
# Near/far bands used by the seed generator.  The far band is outside the
# arms' useful reach; the near band is reachable.
TOOL_CUBE_NEAR_Y_M = (0.02, 0.07)
TOOL_CUBE_FAR_Y_M = (0.27, 0.33)
TOOL_TARGET_NEAR_Y_M = (-0.05, 0.0)
TOOL_TARGET_FAR_Y_M = (0.28, 0.34)
TOOL_CUBE_SIDE_M = (0.055, 0.065)
TOOL_TARGET_SIDE_M = (0.17, 0.19)
SUPPORT_DEPENDENT_TASK = "support_dependent_transport"
DRAWER_BUTTON_TASK = "drawer_button_release"
INCLINE_TRANSPORT_TASK = "incline_transport"
TOOL_SELECT_RETRIEVAL_TASK = "tool_select_retrieval"
SEESAW_BALANCE_TASK = "seesaw_balance"
VISUAL_MATCH_TASK = "visual_match_and_place"
INCLINE_START_X_OFFSETS_M = (
    -0.10,
    -0.08,
    -0.06,
    -0.04,
    -0.02,
    0.02,
    0.04,
    0.06,
    0.08,
    0.10,
)
INCLINE_START_Y_M = 0.15
SUPPORT_BLUE_COLOR = (0.08, 0.35, 0.90)
SUPPORT_ORANGE_COLOR = (0.98, 0.45, 0.05)
SUPPORT_BLUE_SIDE_M = (0.15, 0.175)
SUPPORT_ORANGE_SIDE_M = (0.052, 0.062)
SUPPORT_ORANGE_TARGET_SIDE_M = (0.13, 0.15)
DRAWER_CATEGORY = "articulated_drawer"
BUTTON_CATEGORY = "press_button"
DRAWER_HEIGHT_M = 0.14
DRAWER_MAX_TRAVEL_M = 0.16
DRAWER_OPEN_THRESHOLD_M = 0.10
BUTTON_BASE_BOTTOM_Z_M = -0.025
BUTTON_ACTIVATION_THRESHOLD_M = 0.008
ARTICULATED_CUSTOM_ASSETS = (DRAWER_CATEGORY, BUTTON_CATEGORY)
DEFAULT_TASKS = (
    BASKET_TASKS
    + RECESSED_BASKET_TASKS
    + (
        "cube_transport_large",
        "cube_stack_sizes",
        RECESSED_CUBE_TASK,
    )
)
# New tasks are appended so existing task-to-asset indices stay stable.
TASKS = (
    DEFAULT_TASKS
    + NEW_CUBE_TASKS
    + FRICTION_TASKS
    + TOOL_TASKS
    + (
        SUPPORT_DEPENDENT_TASK,
        DRAWER_BUTTON_TASK,
        INCLINE_TRANSPORT_TASK,
        TOOL_SELECT_RETRIEVAL_TASK,
        SEESAW_BALANCE_TASK,
        VISUAL_MATCH_TASK,
    )
)
CUBE_TASKS = (
    "cube_transport_large",
    "cube_stack_sizes",
    RECESSED_CUBE_TASK,
    *NEW_CUBE_TASKS,
    HIGH_FRICTION_CUBE_TASK,
)
COLORS = (
    (0.95, 0.22, 0.05),
    (0.05, 0.4, 0.9),
    (0.15, 0.75, 0.25),
    (0.8, 0.15, 0.65),
    (0.95, 0.75, 0.05),
    (0.05, 0.75, 0.75),
)
SHAPES = ("square", "round", "cross", "circle")
# Calibrated from basket_grasp asset 00002's aligned bounding box.  Its local
# lower face is 0.1095 m below the asset origin. Keep a small gap so PhysX can
# settle the basket onto the tabletop without starting it visibly suspended.
BASKET_BOTTOM_LOCAL_Z_M = -0.1095
BASKET_TABLE_CLEARANCE_M = 0.003
TARGET_VISUAL_CLEARANCE_M = 0.0025


def target_contains(points, side, shape, tolerance=0.003):
    """Test local XY points against the marked region (ring includes interior)."""
    r = side / 2 + tolerance
    for x, y in points:
        x, y = abs(x), abs(y)
        if shape in ("round", "circle"):
            valid = x * x + y * y <= r * r
        elif shape == "cross":
            # Wide X: rotated union of rectangles. The central square fits the base cube.
            u, v = abs(x + y) / math.sqrt(2), abs(x - y) / math.sqrt(2)
            valid = max(x, y) <= r and max(u, v) <= r and min(u, v) <= r * 0.50
        else:
            valid = max(x, y) <= r
        if not valid:
            return False
    return True


def target_contains_footprint(points, side, shape, tolerance=0.003):
    """Contain a convex footprint, including exact segment tests across X notches."""
    if not target_contains(points, side, shape, tolerance):
        return False
    if shape != "cross":
        return True  # Disks and squares are convex.
    r = side / 2 + tolerance
    boundaries = (-r, -0.50 * r, 0.50 * r, r)
    for a in points:
        for b in points:
            # Between crossings of these lines the containment predicate is constant.
            times = {0.0, 1.0}
            for start, end in (
                (a[0], b[0]),
                (a[1], b[1]),
                ((a[0] + a[1]) / math.sqrt(2), (b[0] + b[1]) / math.sqrt(2)),
                ((a[0] - a[1]) / math.sqrt(2), (b[0] - b[1]) / math.sqrt(2)),
            ):
                if abs(end - start) > 1e-12:
                    times.update(
                        t
                        for edge in boundaries
                        if 0 < (t := (edge - start) / (end - start)) < 1
                    )
            ordered = sorted(times)
            probes = [
                ((a[0] * (1 - t) + b[0] * t), (a[1] * (1 - t) + b[1] * t))
                for t in ((x + y) / 2 for x, y in itertools.pairwise(ordered))
            ]
            if not target_contains(probes, side, shape, tolerance):
                return False
    return True


def seat_peg(peg, cube, cube_side):
    """Place the peg coaxially inside the bottom socket of an upright cube."""
    factor = cube_side / REFERENCE_CUBE_SIDE_M
    height = PEG_HEIGHT_M * factor
    x, y, z = cube["default_pos"]
    peg["default_pos"] = [x, y, z - cube_side / 2 + height / 2]
    peg["scale"] = [PEG_DIAMETER_M * factor] * 2 + [height]
    for axis, value in zip(("xlim", "ylim", "zlim"), peg["default_pos"], strict=True):
        peg[axis] = [value, value]


def _basket(layout):
    for group in layout["Rigid"].values():
        for obj in group:
            if obj.get("label") == "basket":
                return obj
    raise ValueError("layout has no basket")


def place_basket_support(
    layout, footprint, depth, *, top=None, clearance=BASKET_POCKET_CLEARANCE_M
):
    """Surround the basket with four static sections leaving a shallow pocket.

    Section tops restore the surrounding tabletop height; their shared inner
    opening is the basket footprint plus one millimetre on each side. Sections
    are created from the target template when the layout has none yet.
    """
    if len(footprint) != 2 or any(not math.isfinite(v) or v <= 0 for v in footprint):
        raise ValueError("basket footprint must be two positive metres")
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError("pocket depth must be positive")
    table = layout["Table"]
    if table.get("default_ori", [1, 0, 0, 0]) != [1, 0, 0, 0]:
        raise ValueError("basket support requires an axis-aligned tabletop")
    top = (
        table["default_pos"][2] + table["scale"][2] / 2 + depth if top is None else top
    )
    basket = _basket(layout)
    cx, cy = basket["default_pos"][:2]
    half_x = footprint[0] / 2 + clearance
    half_y = footprint[1] / 2 + clearance
    tx, ty = table["default_pos"][:2]
    sx, sy = table["scale"][:2]
    xmin, xmax, ymin, ymax = tx - sx / 2, tx + sx / 2, ty - sy / 2, ty + sy / 2
    left, right, near, far = cx - half_x, cx + half_x, cy - half_y, cy + half_y
    if not (xmin < left < right < xmax and ymin < near < far < ymax):
        raise ValueError("basket support must lie inside the table")
    sections = layout["Geometry"].get(BASKET_SUPPORT_CATEGORY)
    if not sections:
        template = next(
            obj
            for group in layout["Geometry"].values()
            for obj in group
            if obj.get("label") == "target_zone"
        )
        sections = [deepcopy(template) for _ in range(4)]
        layout["Geometry"][BASKET_SUPPORT_CATEGORY] = sections
    if len(sections) != 4:
        raise ValueError("basket support requires exactly four sections")
    bounds = (
        (xmin, left, ymin, ymax),
        (right, xmax, ymin, ymax),
        (left, right, ymin, near),
        (left, right, far, ymax),
    )
    for section, label, (x0, x1, y0, y1) in zip(
        sections, ("left", "right", "near", "far"), bounds, strict=True
    ):
        position = [(x0 + x1) / 2, (y0 + y1) / 2, top - depth / 2]
        section.update(
            label=f"basket_support_{label}",
            category_idx=0,
            default_pos=position,
            scale=[x1 - x0, y1 - y0, depth],
            physics={
                "type": "geometry",
                "collision": True,
                "static_friction": 0.8,
                "dynamic_friction": 0.8,
                "restitution": 0.0,
            },
            visual={},
            relative_plane="Table",
            margin=0.0,
        )
        for axis, coordinate in zip(("xlim", "ylim", "zlim"), position, strict=True):
            section[axis] = [coordinate, coordinate]
    return sections


def recess_basket(
    layout,
    footprint,
    depth=RECESSED_BASKET_DEPTH_M,
    *,
    clearance=BASKET_POCKET_CLEARANCE_M,
):
    """Seat the basket on a lowered floor and build its surrounding support.

    The tabletop is lowered by ``depth`` and the basket with all of its rigid
    contents follows, preserving their relative poses. The basket is forced
    upright so its footprint matches the pocket. Idempotence is not required;
    callers pass an unmodified reference scene.
    """
    table = layout["Table"]
    if table.get("default_ori", [1, 0, 0, 0]) != [1, 0, 0, 0]:
        raise ValueError("basket support requires an axis-aligned tabletop")
    top = table["default_pos"][2] + table["scale"][2] / 2
    basket = _basket(layout)
    basket_z = top - depth + clearance - BASKET_BOTTOM_LOCAL_Z_M
    shift = basket_z - basket["default_pos"][2]
    for group in layout["Rigid"].values():
        for obj in group:
            obj["default_pos"][2] += shift
    basket.update(
        default_ori=[1.0, 0.0, 0.0, 0.0],
        qpos=[1.0, 0.0, 0.0, 0.0],
        rotate_deg=0.0,
        rotate_rand=False,
    )
    for group in layout["Rigid"].values():
        for obj in group:
            for axis, value in zip(
                ("xlim", "ylim", "zlim"), obj["default_pos"], strict=True
            ):
                obj[axis] = [value, value]
    table["default_pos"][2] -= depth
    layout["Table"].setdefault("task_variation", {})["support"] = {
        "footprint_m": [float(value) for value in footprint],
        "depth_m": float(depth),
        "side_clearance_m": float(clearance),
    }
    place_basket_support(layout, footprint, depth, top=top, clearance=clearance)


def _target_template(layout):
    return next(
        obj
        for group in layout["Geometry"].values()
        for obj in group
        if obj.get("label") == "target_zone"
    )


def add_friction_surface(layout):
    """Rest a static high-friction mat on the tabletop and raise its objects.

    The mat is raised slightly above the table so dynamic objects contact only
    the mat, not the native table surface beneath it. All rigid objects and the
    target marker move up by the mat thickness, preserving their relative
    poses and the task's scoring heights. RoboDojo does not apply per-object
    physics materials on the evaluation path; the mat's USD also carries a
    bound physics material, so the friction is read by PhysX with the collider.
    """
    table = layout["Table"]
    if table.get("default_ori", [1, 0, 0, 0]) != [1, 0, 0, 0]:
        raise ValueError("friction surface requires an axis-aligned tabletop")
    top = table["default_pos"][2] + table["scale"][2] / 2
    for group in layout["Rigid"].values():
        for obj in group:
            obj["default_pos"][2] += SURFACE_THICKNESS_M
            obj["zlim"] = [obj["default_pos"][2]] * 2
    target = _target_template(layout)
    target["default_pos"][2] += SURFACE_THICKNESS_M
    target["zlim"] = [target["default_pos"][2]] * 2
    pad = deepcopy(target)
    position = [*table["default_pos"][:2], top + SURFACE_THICKNESS_M / 2]
    pad.update(
        label="friction_surface",
        category_idx=0,
        default_pos=position,
        scale=[table["scale"][0], table["scale"][1], SURFACE_THICKNESS_M],
        physics={
            "type": "geometry",
            "collision": True,
            "static_friction": SURFACE_STATIC_FRICTION,
            "dynamic_friction": SURFACE_DYNAMIC_FRICTION,
            "restitution": 0.0,
        },
        visual={},
        relative_plane="Table",
        margin=0.0,
    )
    for axis, value in zip(("xlim", "ylim", "zlim"), position, strict=True):
        pad[axis] = [value, value]
    layout["Geometry"][FRICTION_SURFACE_CATEGORY] = [pad]


def place_pinned_fixture(layout, cube, cube_side):
    """Rest the cube on a holed pedestal and pass a free pin through both.

    The pedestal and the cube each have a coaxial vertical hole. The pin runs
    from the tabletop, through the pedestal and the cube, and protrudes above
    the cube so it can be gripped. The pin blocks any horizontal motion of the
    cube, so the cube has to be lifted before it can be transported.
    """
    table = layout["Table"]
    if table.get("default_ori", [1, 0, 0, 0]) != [1, 0, 0, 0]:
        raise ValueError("pinned fixture requires an axis-aligned tabletop")
    if not math.isfinite(cube_side) or cube_side <= 0:
        raise ValueError("pinned fixture requires a positive cube side")
    factor = cube_side / REFERENCE_CUBE_SIDE_M
    height = PEDESTAL_HEIGHT_M * factor
    top = table["default_pos"][2] + table["scale"][2] / 2
    cx, cy = cube["default_pos"][:2]
    layout["Geometry"].pop(PEDESTAL_CATEGORY, None)
    layout["Rigid"].pop(PIN_CATEGORY, None)
    pedestal = deepcopy(_target_template(layout))
    position = [cx, cy, top + height / 2]
    pedestal.update(
        label="pin_pedestal",
        category_idx=0,
        default_pos=position,
        scale=[cube_side, cube_side, height],
        physics={
            "type": "geometry",
            "collision": True,
            "static_friction": 0.8,
            "dynamic_friction": 0.8,
            "restitution": 0.0,
        },
        visual={},
        relative_plane="Table",
        margin=0.0,
    )
    for axis, value in zip(("xlim", "ylim", "zlim"), position, strict=True):
        pedestal[axis] = [value, value]
    layout["Geometry"][PEDESTAL_CATEGORY] = [pedestal]
    pin_height = height + cube_side + PIN_EXPOSED_M * factor
    pin = deepcopy(_target_template(layout))
    position = [cx, cy, top + pin_height / 2]
    pin.update(
        label="retaining_pin",
        category_idx=0,
        default_pos=position,
        default_ori=[1.0, 0.0, 0.0, 0.0],
        qpos=[1.0, 0.0, 0.0, 0.0],
        rotate_deg=0.0,
        rotate_rand=False,
        scale=[PIN_DIAMETER_M * factor] * 2 + [pin_height],
        physics={
            "type": "rigid",
            "mass": 0.05,
            "static_friction": 0.35,
            "dynamic_friction": 0.25,
            "restitution": 0.0,
        },
        visual={},
        relative_plane="Table",
        margin=0.0,
        need_check_stable=False,
    )
    for axis, value in zip(("xlim", "ylim", "zlim"), position, strict=True):
        pin[axis] = [value, value]
    layout["Rigid"][PIN_CATEGORY] = [pin]
    cube["default_pos"][2] = top + height + cube_side / 2


def _yaw_quaternion(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) / 2.0
    return [round(math.cos(half), 8), 0.0, 0.0, round(math.sin(half), 8)]


def _set_obj_limits(obj: dict) -> None:
    for axis, value in zip(("xlim", "ylim", "zlim"), obj["default_pos"], strict=True):
        obj[axis] = [value, value]


def _generate_support_dependent_layout(layout, rng, seed, table_top):
    rigid = [obj for group in layout["Rigid"].values() for obj in group]
    blue = next(obj for obj in rigid if obj.get("label") == "blue_block")
    orange = next(obj for obj in rigid if obj.get("label") == "orange_cube")
    targets = [
        obj
        for group in layout["Geometry"].values()
        for obj in group
        if obj.get("label") in ("blue_target_zone", "orange_target_zone")
    ]
    blue_target = next(obj for obj in targets if obj["label"] == "blue_target_zone")
    orange_target = next(obj for obj in targets if obj["label"] == "orange_target_zone")

    blue_side = rng.uniform(*SUPPORT_BLUE_SIDE_M)
    orange_side = rng.uniform(*SUPPORT_ORANGE_SIDE_M)
    # Large enough for any yaw of the blue block across all four target shapes.
    blue_target_min = max(0.24, blue_side * math.sqrt(2.0) + 0.015)
    blue_target_side = rng.uniform(blue_target_min, blue_target_min + 0.025)
    orange_target_side = rng.uniform(*SUPPORT_ORANGE_TARGET_SIDE_M)

    blue_shape = rng.choice(SHAPES)
    orange_shape = rng.choice(SHAPES)
    pattern = rng.choice(("solid", "checker", "stripes"))

    side_sign = rng.choice((-1.0, 1.0))
    stack_x = side_sign * rng.uniform(0.17, 0.24)
    stack_y = rng.uniform(-0.10, 0.06)
    blue_yaw = rng.uniform(-20.0, 20.0)
    orange_yaw = rng.uniform(-30.0, 30.0)
    # Keep the upper cube safely inside the lower block's top face.
    offset_limit = max(0.005, min(0.015, blue_side / 2.0 - orange_side * 0.85))
    orange_dx = rng.uniform(-offset_limit, offset_limit)
    orange_dy = rng.uniform(-offset_limit, offset_limit)

    upper_y = rng.uniform(0.07, 0.12)
    lower_y = rng.uniform(-0.22, -0.17)
    if rng.choice((True, False)):
        blue_target_xy = [-side_sign * rng.uniform(0.17, 0.24), upper_y]
        orange_target_xy = [-side_sign * rng.uniform(0.16, 0.24), lower_y]
    else:
        blue_target_xy = [-side_sign * rng.uniform(0.17, 0.24), lower_y]
        orange_target_xy = [-side_sign * rng.uniform(0.16, 0.24), upper_y]

    blue_ori = _yaw_quaternion(blue_yaw)
    orange_ori = _yaw_quaternion(orange_yaw)
    blue.update(
        scale=[blue_side / REFERENCE_CUBE_ASSET_SIDE_M] * 3,
        default_pos=[stack_x, stack_y, table_top + blue_side / 2.0],
        default_ori=blue_ori,
        qpos=list(blue_ori),
        rotate_deg=round(blue_yaw, 4),
        rotate_rand=False,
        relative_plane="Table",
        margin=0.0,
        visual={"color": list(SUPPORT_BLUE_COLOR)},
    )
    orange.update(
        scale=[orange_side / REFERENCE_CUBE_ASSET_SIDE_M] * 3,
        default_pos=[
            stack_x + orange_dx,
            stack_y + orange_dy,
            table_top + blue_side + orange_side / 2.0,
        ],
        default_ori=orange_ori,
        qpos=list(orange_ori),
        rotate_deg=round(orange_yaw, 4),
        rotate_rand=False,
        relative_plane="Table",
        margin=0.0,
        visual={"color": list(SUPPORT_ORANGE_COLOR)},
    )
    for obj, xy in ((blue_target, blue_target_xy), (orange_target, orange_target_xy)):
        obj.update(
            default_pos=[*xy, table_top + TARGET_VISUAL_CLEARANCE_M],
            default_ori=[1.0, 0.0, 0.0, 0.0],
            qpos=[1.0, 0.0, 0.0, 0.0],
            rotate_deg=0.0,
            rotate_rand=False,
            scale=[1.0, 1.0, 1.0],
            visual={},
            physics={"type": "geometry", "collision": False},
        )
    for obj in (blue, orange, blue_target, orange_target):
        _set_obj_limits(obj)

    layout["Table"]["task_variation"] = {
        "version": 1,
        "seed": seed,
        "task": SUPPORT_DEPENDENT_TASK,
        "direction": None,
        "cube_sides": {
            "blue_block": blue_side,
            "orange_cube": orange_side,
        },
        "target_side": blue_target_side,
        "target_shape": blue_shape,
        "target_color": list(SUPPORT_BLUE_COLOR),
        "blue_target_side": blue_target_side,
        "orange_target_side": orange_target_side,
        "blue_target_shape": blue_shape,
        "orange_target_shape": orange_shape,
        "blue_target_color": list(SUPPORT_BLUE_COLOR),
        "orange_target_color": list(SUPPORT_ORANGE_COLOR),
        "pattern": pattern,
    }
    return layout


def _point_to_drawer_corridor_clearance(
    bx: float, by: float, dx: float, dy: float, yaw_deg: float
) -> float:
    """Distance from button center to the drawer cabinet + full open pull corridor."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Transform button position into drawer local frame (drawer pulls along +Y).
    rx, ry = bx - dx, by - dy
    lx = c * rx + s * ry
    ly = -s * rx + c * ry
    # Swept local box: x in [-0.12, 0.12], y in [-0.11, 0.162 + 0.160 = 0.322].
    cx = max(-0.12, min(0.12, lx))
    cy = max(-0.11, min(0.322, ly))
    return math.hypot(lx - cx, ly - cy)


def _generate_drawer_button_layout(layout, rng, seed, table_top):
    articulations = [obj for group in layout["Articulation"].values() for obj in group]
    drawer = next(obj for obj in articulations if obj.get("label") == "drawer")
    button = next(obj for obj in articulations if obj.get("label") == "button")

    side_sign = rng.choice((-1.0, 1.0))
    drawer_x = side_sign * rng.uniform(0.06, 0.17)
    drawer_y = rng.uniform(0.04, 0.14)
    drawer_yaw_deg = 180.0 + rng.uniform(-18.0, 18.0)

    # Place the visible button on the opposite side, strictly outside the
    # drawer's full-extension pull corridor (button half-width 0.048 + 0.06 m).
    min_clearance = 0.11
    button_x, button_y = -side_sign * 0.20, -0.14
    for _ in range(64):
        cand_x = -side_sign * rng.uniform(0.14, 0.25)
        cand_y = rng.uniform(-0.20, -0.02)
        if (
            _point_to_drawer_corridor_clearance(
                cand_x, cand_y, drawer_x, drawer_y, drawer_yaw_deg
            )
            >= min_clearance
        ):
            button_x, button_y = cand_x, cand_y
            break

    drawer_ori = _yaw_quaternion(drawer_yaw_deg)
    drawer.update(
        default_pos=[drawer_x, drawer_y, table_top + DRAWER_HEIGHT_M / 2.0],
        default_ori=drawer_ori,
        qpos=list(drawer_ori),
        rotate_deg=round(drawer_yaw_deg, 4),
        rotate_rand=False,
        scale=[1.0, 1.0, 1.0],
        relative_plane="Table",
        margin=0.0,
        physics={"type": "articulation", "reset_drive": True},
        visual={},
    )
    button.update(
        default_pos=[button_x, button_y, table_top - BUTTON_BASE_BOTTOM_Z_M],
        default_ori=[1.0, 0.0, 0.0, 0.0],
        qpos=[1.0, 0.0, 0.0, 0.0],
        rotate_deg=0.0,
        rotate_rand=False,
        scale=[1.0, 1.0, 1.0],
        relative_plane="Table",
        margin=0.0,
        physics={"type": "articulation", "reset_drive": True},
        visual={},
    )
    for obj in (drawer, button):
        _set_obj_limits(obj)

    layout["Table"]["task_variation"] = {
        "version": 1,
        "seed": seed,
        "task": DRAWER_BUTTON_TASK,
        "direction": None,
        "cube_sides": {},
        "drawer_yaw_deg": round(drawer_yaw_deg, 4),
        "drawer_max_travel_m": DRAWER_MAX_TRAVEL_M,
        "drawer_open_threshold_m": DRAWER_OPEN_THRESHOLD_M,
        "button_activation_threshold_m": BUTTON_ACTIVATION_THRESHOLD_M,
        "button_side": "right" if button_x > drawer_x else "left",
    }
    return layout


def _generate_incline_transport_layout(layout, seed):
    try:
        from .incline_geometry import seeded_incline_pose
    except ImportError:
        from incline_geometry import seeded_incline_pose
    variation = layout["Table"].setdefault("task_variation", {})
    root = next(
        item
        for group in layout["Articulation"].values()
        for item in group
        if item.get("label") == "incline_rig"
    )
    cube = next(
        item
        for group in layout["Rigid"].values()
        for item in group
        if item.get("label") == "incline_cube"
    )
    start_x = INCLINE_START_X_OFFSETS_M[seed % len(INCLINE_START_X_OFFSETS_M)]
    start_y = INCLINE_START_Y_M
    root_q, cube_pos, cube_q, yaw_deg = seeded_incline_pose(
        seed, root["default_pos"], start_x, start_y
    )
    root["default_ori"] = root_q.tolist()
    root["qpos"] = root_q.tolist()
    cube["default_pos"] = cube_pos.tolist()
    cube["default_ori"] = cube_q.tolist()
    cube["qpos"] = cube_q.tolist()
    _set_obj_limits(root)
    _set_obj_limits(cube)
    variation.update(
        version=1,
        task=INCLINE_TRANSPORT_TASK,
        seed=seed,
        ramp_yaw_deg=yaw_deg,
        slope_direction="left_to_right" if yaw_deg > 0 else "right_to_left",
        cube_start_local_xy_m=[start_x, start_y],
    )
    return layout


def _generate_seesaw_balance_layout(layout, seed):
    if seed > 9:
        raise ValueError("seesaw_balance supports seeds 0 through 9")
    starts = tuple(
        itertools.permutations(
            ((-0.27, -0.43), (-0.09, -0.43), (0.09, -0.43), (0.27, -0.43))
        )
    )[seed]
    cube_group = next(
        group
        for group in layout["Rigid"].values()
        if any(item.get("label") == "balance_cube_1" for item in group)
    )
    for index, (x, y) in enumerate(starts, start=1):
        cube = next(
            item for item in cube_group if item.get("label") == f"balance_cube_{index}"
        )
        pos = [x, y, 0.74 + 0.025 + 0.003 + 0.025]
        cube.update(
            default_pos=pos, default_ori=[1.0, 0.0, 0.0, 0.0], qpos=[1.0, 0.0, 0.0, 0.0]
        )
        _set_obj_limits(cube)
    layout["Table"]["task_variation"] = {
        "version": 1,
        "task": SEESAW_BALANCE_TASK,
        "seed": seed,
        "cube_mass_kg": 0.04,
        "fixed_counterweight": True,
    }
    return layout


def _generate_visual_match_layout(layout, seed):
    try:
        from .visual_match_and_place_geometry import seed_layout
    except ImportError:
        from visual_match_and_place_geometry import seed_layout
    return seed_layout(layout, seed)


def _generate_tool_select_retrieval_layout(layout, seed):
    try:
        from .tool_select_retrieval_geometry import seed_positions
    except ImportError:
        from tool_select_retrieval_geometry import seed_positions

    positions = seed_positions(seed)
    top = layout["Table"]["default_pos"][2] + layout["Table"]["scale"][2] / 2
    for label, key in (
        ("reaching_hook", "hook"),
        ("silicone_paddle", "paddle"),
        ("loop_package", "payload"),
    ):
        obj = next(
            item
            for group in layout["Rigid"].values()
            for item in group
            if item.get("label") == label
        )
        z = top + 0.025 if label == "loop_package" else top
        obj["default_pos"] = [*positions[key], z]
        _set_obj_limits(obj)
    channel = next(
        item
        for group in layout["Geometry"].values()
        for item in group
        if item.get("label") == "retrieval_channel"
    )
    channel["default_pos"] = [*positions["channel"], top]
    _set_obj_limits(channel)
    target = next(
        item
        for group in layout["Geometry"].values()
        for item in group
        if item.get("label") == "target_zone"
    )
    target["default_pos"] = [*positions["target"], top + 0.0025]
    _set_obj_limits(target)
    layout["Table"]["task_variation"] = {
        "version": 1,
        "seed": seed,
        "task": TOOL_SELECT_RETRIEVAL_TASK,
        "payload_side_m": 0.055,
        "target_side_m": 0.24,
        "roof_slot_width_m": 0.035,
    }
    return layout


def generate_layout(reference, task, seed):
    """Return a fresh layout; masses, counts, basket scale and controller stay fixed."""
    if task not in TASKS:
        raise ValueError(f"not a project custom task: {task}")
    seed = operator.index(seed)
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    rng = random.Random(seed)
    layout = deepcopy(reference)
    # Older references can carry metadata at the root. RoboDojo treats unknown
    # root keys as object categories, so keep variation metadata under Table.
    layout.pop("task_variation", None)
    layout.pop("version", None)
    table_top = layout["Table"]["default_pos"][2] + layout["Table"]["scale"][2] / 2
    if task == SUPPORT_DEPENDENT_TASK:
        return _generate_support_dependent_layout(layout, rng, seed, table_top)
    if task == DRAWER_BUTTON_TASK:
        return _generate_drawer_button_layout(layout, rng, seed, table_top)
    if task == INCLINE_TRANSPORT_TASK:
        return _generate_incline_transport_layout(layout, seed)
    if task == TOOL_SELECT_RETRIEVAL_TASK:
        return _generate_tool_select_retrieval_layout(layout, seed)
    if task == SEESAW_BALANCE_TASK:
        return _generate_seesaw_balance_layout(layout, seed)
    if task == VISUAL_MATCH_TASK:
        return _generate_visual_match_layout(layout, seed)
    if task == PINNED_CUBE_TASK:
        # The fixture is rebuilt around the seeded cube below.
        layout["Rigid"].pop(PIN_CATEGORY, None)
        layout["Geometry"].pop(PEDESTAL_CATEGORY, None)
    rigid = [obj for group in layout["Rigid"].values() for obj in group]
    target = next(
        obj
        for group in layout["Geometry"].values()
        for obj in group
        if obj.get("label") == "target_zone"
    )
    recess_depth = RECESS_DEPTHS.get(
        task, RECESSED_BASKET_DEPTH_M if task in RECESSED_BASKET_TASKS else 0.0
    )
    table_top += recess_depth
    colors = rng.sample(COLORS, len(COLORS))
    shape = rng.choice(SHAPES)
    target_side = (
        rng.uniform(0.37, 0.41)
        if task in CUBE_TASKS
        else (
            rng.uniform(*TOOL_TARGET_SIDE_M)
            if task in TOOL_TASKS
            else rng.uniform(0.34, 0.40)
        )
    )
    target_xy = [rng.uniform(0.19, 0.23), rng.uniform(-0.09, -0.01)]
    specs = {}
    if task in TOOL_TASKS:
        cube = next(obj for obj in rigid if obj.get("label") == "cube")
        tool = next(obj for obj in rigid if obj.get("label") == TOOL_CATEGORY)
        side = rng.uniform(*TOOL_CUBE_SIDE_M)
        specs["cube"] = side
        cube_x = rng.uniform(-0.03, 0.03)
        if task == TOOL_PUSH_TASK:
            cube_y = rng.uniform(*TOOL_CUBE_NEAR_Y_M)
            target_xy = [
                cube_x + rng.uniform(-0.02, 0.02),
                rng.uniform(*TOOL_TARGET_FAR_Y_M),
            ]
        else:
            cube_y = rng.uniform(*TOOL_CUBE_FAR_Y_M)
            target_xy = [
                cube_x + rng.uniform(-0.02, 0.02),
                rng.uniform(*TOOL_TARGET_NEAR_Y_M),
            ]
        cube.update(
            scale=[side / REFERENCE_CUBE_ASSET_SIDE_M] * 3,
            default_pos=[cube_x, cube_y, table_top + side / 2],
            default_ori=[1.0, 0.0, 0.0, 0.0],
            qpos=[1.0, 0.0, 0.0, 0.0],
            rotate_deg=0.0,
            rotate_rand=False,
            relative_plane="Table",
            margin=0.0,
            visual={"color": list(colors[0])},
        )
        half = side / 2
        tool_y = (
            cube_y - half - TOOL_CONTACT_GAP_M - TOOL_CROSSBAR_FAR_M
            if task == TOOL_PUSH_TASK
            else cube_y + half + TOOL_CONTACT_GAP_M - TOOL_CROSSBAR_INSET_M
        )
        tool_x = (
            cube_x
            + half
            + TOOL_CONTACT_GAP_M
            + TOOL_ARM_HALF_WIDTH_M
            - TOOL_ARM_CENTER_OFFSET_M
        )
        tool.update(
            scale=[TOOL_WIDTH_M, TOOL_LENGTH_M, TOOL_HEIGHT_M],
            default_pos=[tool_x, tool_y, table_top + TOOL_HEIGHT_M / 2],
            default_ori=[1.0, 0.0, 0.0, 0.0],
            qpos=[1.0, 0.0, 0.0, 0.0],
            rotate_deg=0.0,
            rotate_rand=False,
            relative_plane="Table",
            margin=0.0,
            visual={"color": list(colors[1])},
        )
    elif task in BASKET_FAMILY_TASKS:
        basket = next(obj for obj in rigid if obj.get("label") == "basket")
        clearance = (
            BASKET_POCKET_CLEARANCE_M
            if task in RECESSED_BASKET_TASKS
            else BASKET_TABLE_CLEARANCE_M
        )
        basket_z = table_top - recess_depth - BASKET_BOTTOM_LOCAL_Z_M + clearance
        vertical_shift = basket_z - basket["default_pos"][2]
        shift = [rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025)]
        for obj in rigid:
            obj["default_pos"][2] += vertical_shift
            obj["default_pos"][:2] = [
                a + b for a, b in zip(obj["default_pos"][:2], shift)
            ]
            if obj is basket:
                obj["default_ori"] = [1.0, 0.0, 0.0, 0.0]
                obj["qpos"] = [1.0, 0.0, 0.0, 0.0]
                obj["rotate_deg"] = 0.0
                obj["rotate_rand"] = False
            if obj is not basket:
                factor = rng.uniform(0.90, 1.0)
                jitter_x = rng.uniform(-0.002, 0.002)
                jitter_y = rng.uniform(-0.002, 0.002)
                # Preserve the reference payload arrangement for the partially
                # loaded basket; random perturbations destabilized its reset.
                if task not in PARTIAL_BASKET_TASKS:
                    obj["scale"] = [s * factor for s in obj["scale"]]
                    obj["default_pos"][0] += jitter_x
                    obj["default_pos"][1] += jitter_y
                if task in HEAVY_BASKET_TASKS:
                    obj["default_pos"][2] = (
                        basket["default_pos"][2] - 0.10 + 0.08 * factor / 2
                    )
            obj.setdefault("visual", {})["color"] = list(
                colors[0 if obj is basket else 1 + rigid.index(obj) % 5]
            )
    else:
        # Independent lanes keep all cube footprints separated, on the reachable tabletop.
        lanes = {
            "large_cube": (-0.22, -0.035),
            "medium_cube": (-0.22, -0.265),
            "small_cube": (0.02, -0.265),
        }
        ranges = {
            "large_cube": (0.19, 0.22),
            "medium_cube": (0.055, 0.070),
            "small_cube": (0.030, 0.040),
        }
        original = {"large_cube": 0.20, "medium_cube": 0.06, "small_cube": 0.035}
        for i, obj in enumerate(rigid):
            label = obj["label"]
            side = rng.uniform(*ranges[label])
            specs[label] = side
            obj["scale"] = [s * side / original[label] for s in obj["scale"]]
            obj["default_pos"] = [
                lanes[label][0] + rng.uniform(-0.015, 0.015),
                lanes[label][1] + rng.uniform(-0.015, 0.015),
                table_top + side / 2,
            ]
            obj.setdefault("visual", {})["color"] = list(colors[i])
    if task in RECESSED_BASKET_TASKS:
        support = reference["Table"]["task_variation"]["support"]
        place_basket_support(
            layout,
            support["footprint_m"],
            recess_depth,
            top=table_top,
            clearance=support["side_clearance_m"],
        )
    elif recess_depth:
        cube = rigid[0]
        cube["default_pos"][2] -= recess_depth
        cx, cy = cube["default_pos"][:2]
        half = specs["large_cube"] / 2 + RECESS_SIDE_CLEARANCE_M
        tx, ty = layout["Table"]["default_pos"][:2]
        sx, sy = layout["Table"]["scale"][:2]
        xmin, xmax, ymin, ymax = tx - sx / 2, tx + sx / 2, ty - sy / 2, ty + sy / 2
        left, right, near, far = cx - half, cx + half, cy - half, cy + half
        bounds = (
            (xmin, left, ymin, ymax),
            (right, xmax, ymin, ymax),
            (left, right, ymin, near),
            (left, right, far, ymax),
        )
        for section, (x0, x1, y0, y1) in zip(
            layout["Geometry"]["recessed_tabletop"], bounds, strict=True
        ):
            section["default_pos"] = [
                (x0 + x1) / 2,
                (y0 + y1) / 2,
                table_top - recess_depth / 2,
            ]
            section["scale"] = [x1 - x0, y1 - y0, recess_depth]
            for axis, value in zip(("xlim", "ylim", "zlim"), section["default_pos"]):
                section[axis] = [value, value]
    if task == PEGGED_CUBE_TASK:
        seat_peg(layout["Geometry"][PEG_CATEGORY][0], rigid[0], specs["large_cube"])
    elif task == PINNED_CUBE_TASK:
        place_pinned_fixture(layout, rigid[0], specs["large_cube"])
    target["default_pos"] = [*target_xy, table_top + TARGET_VISUAL_CLEARANCE_M]
    target["scale"] = [1.0, 1.0, 1.0]  # Generated target mesh is already in metres.
    target["visual"] = {}
    target["physics"] = {"type": "geometry", "collision": False}
    for obj in [*rigid, target]:
        for axis, value in zip(("xlim", "ylim", "zlim"), obj["default_pos"]):
            obj[axis] = [value, value]
    if task in FRICTION_TASKS:
        add_friction_surface(layout)
    layout["Table"]["task_variation"] = {
        "version": 1,
        "seed": seed,
        "task": task,
        "direction": (
            "push"
            if task == TOOL_PUSH_TASK
            else "pull"
            if task == TOOL_PULL_TASK
            else None
        ),
        "cube_sides": specs,
        "target_side": target_side,
        "target_shape": shape,
        "target_color": list(colors[-1]),
        "pattern": rng.choice(("solid", "checker", "stripes")),
    }
    if task in RECESSED_BASKET_TASKS:
        layout["Table"]["task_variation"]["support"] = deepcopy(
            reference["Table"]["task_variation"]["support"]
        )
    if task in NEW_CUBE_TASKS:
        variation = layout["Table"]["task_variation"]
        variation["fixture"] = deepcopy(reference["Table"]["task_variation"]["fixture"])
        if task == PEGGED_CUBE_TASK:
            variation["fixture"].update(
                peg_diameter_m=PEG_DIAMETER_M,
                peg_height_m=PEG_HEIGHT_M,
                socket_diameter_m=SOCKET_DIAMETER_M,
                socket_depth_m=SOCKET_DEPTH_M,
            )
        if task in (PEGGED_CUBE_TASK, PINNED_CUBE_TASK):
            factor = specs["large_cube"] / REFERENCE_CUBE_SIDE_M
            variation["fixture"] = {
                key: value * factor for key, value in variation["fixture"].items()
            }
    return layout


def target_mesh(variation):
    """Flat noncolliding USD mesh; no textures, external files, or runtime deps."""
    side = variation["target_side"]
    shape = variation["target_shape"]
    points, faces, colors = [], [], []
    n = 80
    for i in range(n):
        for j in range(n):
            x, y = side * ((i + 0.5) / n - 0.5), side * ((j + 0.5) / n - 0.5)
            if not target_contains([(x, y)], side, shape, tolerance=0):
                continue
            if shape == "circle" and math.hypot(x, y) < side * 0.40:
                continue
            k = len(points)
            h = side / n / 2
            points.extend(
                [
                    (x - h, y - h, 0),
                    (x + h, y - h, 0),
                    (x + h, y + h, 0),
                    (x - h, y + h, 0),
                ]
            )
            faces.extend(range(k, k + 4))
            alternate = (
                (i // 8 + j // 8) % 2
                if variation["pattern"] == "checker"
                else i // 8 % 2
            )
            colors.append(
                tuple(variation["target_color"])
                if variation["pattern"] == "solid" or alternate
                else (0.04, 0.04, 0.04)
            )

    def values(xs):
        return ", ".join(str(x) for x in xs)

    return (
        '#usda 1.0\n( defaultPrim = "Target" )\ndef Xform "Target" {\n def Mesh "Marker" {\n'
        f" point3f[] points = [{values(points)}]\n"
        f" int[] faceVertexCounts = [{values([4] * len(colors))}]\n"
        f" int[] faceVertexIndices = [{values(faces)}]\n"
        f' color3f[] primvars:displayColor = [{values(colors)}] ( interpolation = "uniform" )\n'
        ' uniform token subdivisionScheme = "none"\n bool doubleSided = true\n'
        " rel material:binding = </Target/Looks/TargetMaterial>\n }\n"
        'def Scope "Looks" {\n'
        ' def Material "TargetMaterial" {\n'
        "  token outputs:surface.connect = </Target/Looks/TargetMaterial/PreviewSurface.outputs:surface>\n"
        '  def Shader "PrimvarReader" {\n'
        '   uniform token info:id = "UsdPrimvarReader_float3"\n'
        '   token inputs:varname = "displayColor"\n'
        "   float3 outputs:result\n"
        "  }\n"
        '  def Shader "PreviewSurface" {\n'
        '   uniform token info:id = "UsdPreviewSurface"\n'
        "   color3f inputs:diffuseColor.connect = </Target/Looks/TargetMaterial/PrimvarReader.outputs:result>\n"
        "   float inputs:roughness = 0.85\n"
        "   float inputs:metallic = 0\n"
        "   token outputs:surface\n"
        "  }\n"
        " }\n"
        "}\n"
        "}\n"
    )
