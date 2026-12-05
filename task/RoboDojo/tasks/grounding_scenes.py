"""Public instructions, authored SI dimensions, and standalone scenes."""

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
        "Place the blue cube in the tray. I have one specific cube in mind.",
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
OPENING_WIDTH = 0.034


def objects_for(task, shift):
    """Return asset, label, x, y, z above the table, static flag."""
    scenes = {
        "grounding_missing_reference": [
            ("bottle", "bottle", -0.14, -0.08, 0.046, False),
            ("cylinder", "cylinder", 0.13, 0.10, 0.024, False),
        ],
        "grounding_false_start": [
            ("ball", "ball", -0.15, -0.07, BALL_RADIUS, False),
            ("line", "center_line", 0, 0, 0.001, True),
        ],
        "grounding_ambiguous_target": [
            ("cube", "blue_cube_1", -0.13, -0.09, CUBE_HALF, False),
            ("cube", "blue_cube_2", 0.10, -0.13, CUBE_HALF, False),
            ("tray", "tray", 0.12, 0.08, 0, True),
        ],
        "grounding_conflicting_constraints": [
            ("cube", "cube", 0, -0.16, CUBE_HALF, False),
            ("striped_green_tray", "green_striped_tray", -0.15, 0.07, 0, True),
            ("gray_tray", "other_tray", 0.15, 0.07, 0, True),
        ],
        "grounding_incompatible_opening": [
            ("ball", "ball", -0.16, -0.08, BALL_RADIUS, False),
            ("box_small", "box_small", 0.13, 0.05, 0, True),
        ],
    }
    return [(asset, label, x, y + shift, z, fixed) for asset, label, x, y, z, fixed in scenes[task]]
