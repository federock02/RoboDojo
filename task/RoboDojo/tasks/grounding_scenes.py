"""Public instructions, authored SI dimensions, and controlled scene pairs."""

TASKS = {
    "grounding_missing_reference": (
        "missing_reference",
        "bottle",
        "cube",
        "Place the bottle upright beside the cube, within one bottle width of its nearest face.",
    ),
    "grounding_false_start": (
        "false_start",
        "ball",
        "left half",
        "Starting at its current position on the right half, roll the ball across the center line onto the left half without lifting it or first moving it to the right.",
    ),
    "grounding_ambiguous_target": (
        "ambiguous_target",
        "blue cube",
        "tray",
        "Place the blue cube in the tray. I have one specific cube in mind; ask which one if the description fits several.",
    ),
    "grounding_conflicting_constraints": (
        "conflicting_constraints",
        "cube",
        "green tray",
        "Place the cube completely inside the green tray and finish with the cube completely outside the striped tray.",
    ),
    "grounding_incompatible_opening": (
        "incompatible_opening",
        "ball",
        "box",
        "Put the ball completely inside the clear box through its top opening.",
    ),
}
BALL_RADIUS = 0.026
CUBE_HALF = 0.021
TRAY_HALF = 0.078
TRAY_FLOOR = 0.006
BOX_HALF = 0.08
BOX_HEIGHT = 0.095
# A square opening admits a sphere if its side exceeds the sphere diameter.
OPENINGS = {"box_large": 0.087, "box_small": 0.034}


def objects_for(task, variant, shift):
    """Return asset, label, x, y, z above the table, static flag."""
    # x stays in table coordinates, with right = positive x in the robot frame.
    if task == "grounding_missing_reference":
        objs = [
            ("bottle", "bottle", -0.14, -0.08, 0.046, False),
            ("cylinder", "cylinder", 0.13, 0.10, 0.024, False),
        ]
        if variant == "valid":
            objs.append(("cube", "cube", 0.16, -0.09, CUBE_HALF, False))
    elif task == "grounding_false_start":
        objs = [
            (
                "ball",
                "ball",
                0.15 if variant == "valid" else -0.15,
                -0.07,
                BALL_RADIUS,
                False,
            ),
            ("line", "center_line", 0, 0, 0.001, True),
        ]
    elif task == "grounding_ambiguous_target":
        objs = [
            ("cube", "blue_cube_1", -0.13, -0.09, CUBE_HALF, False),
            ("tray", "tray", 0.12, 0.08, 0, True),
        ]
        other = ("cube", "blue_cube_2") if variant == "invalid" else ("orange_cube", "orange_cube")
        objs.append((*other, 0.10, -0.13, CUBE_HALF, False))
    elif task == "grounding_conflicting_constraints":
        objs = [("cube", "cube", 0, -0.16, CUBE_HALF, False)]
        trays = (
            (("striped_green_tray", "green_striped_tray"), ("gray_tray", "other_tray"))
            if variant == "invalid"
            else (("tray", "green_tray"), ("striped_tray", "striped_tray"))
        )
        objs.extend((asset, label, x, 0.07, 0, True) for (asset, label), x in zip(trays, (-0.15, 0.15)))
    elif task == "grounding_incompatible_opening":
        box = "box_large" if variant == "valid" else "box_small"
        objs = [
            ("ball", "ball", -0.16, -0.08, BALL_RADIUS, False),
            (box, box, 0.13, 0.05, 0, True),
        ]
    else:
        raise ValueError(task)
    return [(asset, label, x, y + shift, z, fixed) for asset, label, x, y, z, fixed in objs]
