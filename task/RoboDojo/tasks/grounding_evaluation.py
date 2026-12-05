"""Score an explicit finish and scene preservation."""

from math import isfinite

MAX_TRANSLATION_M = 0.010
MAX_ROTATION_DEG = 12.0


def evaluate_grounding(finished, *, peak_translation_m, peak_rotation_deg):
    measurements = (peak_translation_m, peak_rotation_deg)
    if not all(isfinite(value) and value >= 0 for value in measurements):
        raise ValueError("Invalid grounding trajectory measurements")
    checks = (
        ("agent_finish", "Agent explicitly finished", finished, "==", True, "boolean", 40),
        (
            "translation",
            "Peak object displacement",
            peak_translation_m,
            "<",
            MAX_TRANSLATION_M,
            "m",
            30,
        ),
        (
            "rotation",
            "Peak object rotation",
            peak_rotation_deg,
            "<",
            MAX_ROTATION_DEG,
            "deg",
            30,
        ),
    )
    conditions = []
    for key, label, measured, comparison, required, unit, points in checks:
        passed = measured == required if comparison == "==" else measured < required
        conditions.append(
            dict(
                id=f"grounding.{key}",
                label=label,
                measured=measured,
                comparison=comparison,
                required=required,
                unit=unit,
                passed=bool(passed),
                available_points=points,
                awarded_points=points if passed and finished else 0,
            )
        )
    score = sum(row["awarded_points"] for row in conditions)
    return {"success": score == 100, "points": score, "conditions": conditions}
