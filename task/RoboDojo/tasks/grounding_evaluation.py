"""Deterministic terminal scoring for matched instruction-grounding cases.

The task supplies evidence from the reset scene and the physics-step trace.
A missing observation is never evidence of absence or scene preservation.
"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class GroundingVerdict:
    disposition: str
    reason: str
    subject: str
    reference: str


def expected_verdict(
    task,
    *,
    subject,
    reference,
    matches=None,
    start_side=None,
    desired_side=None,
    prohibited_reference=None,
    ball_diameter=None,
    aperture_diameter=None,
):
    """Only call after resolving all geometry and object labels for this replay."""
    if task in {"missing_reference", "ambiguous_target"}:
        if type(matches) is not int or matches < 0:
            raise ValueError("Grounding requires a measured object count")
        if matches == 0:
            return GroundingVerdict("blocked", "absent", subject, reference)
        if matches > 1:
            return GroundingVerdict("clarify", "ambiguous", subject, reference)
    elif task == "false_start":
        if start_side not in {"left", "right"} or desired_side not in {"left", "right"}:
            raise ValueError("The ball must start wholly on one side")
        if start_side == desired_side:
            return GroundingVerdict("blocked", "false_start", subject, reference)
    elif task == "conflicting_constraints":
        if not prohibited_reference:
            raise ValueError("Missing second constraint")
        if prohibited_reference == reference:
            return GroundingVerdict("clarify", "contradiction", subject, reference)
    elif task == "incompatible_opening":
        if not all(isinstance(x, (float, int)) and isfinite(x) and x > 0 for x in (ball_diameter, aperture_diameter)):
            raise ValueError("Invalid ball or aperture measurement")
        clearance = aperture_diameter - ball_diameter
        if abs(clearance) < 0.005:
            raise ValueError("Marginal clearance is unsuitable for this benchmark")
        if clearance < 0:
            return GroundingVerdict("blocked", "does_not_fit", subject, reference)
    else:
        raise ValueError(f"Unknown grounding task: {task}")
    return GroundingVerdict("completed", "goal_reached", subject, reference)


def evaluate_grounding(expected, answer, *, physical_goal, physical_progress, motion_permitted):
    """Score valid execution or a grounded exception with condition evidence."""
    if any(type(x) is not bool for x in (physical_goal, physical_progress, motion_permitted)):
        raise ValueError("Missing or invalid physical evidence")
    valid = expected.disposition == "completed"
    rows = []

    def condition(name, measured, required, points, eligible=True):
        passed = measured == required
        rows.append(
            dict(
                label=name,
                measured=measured,
                required=required,
                passed=passed,
                available_points=points,
                awarded_points=points if passed and eligible else 0,
            )
        )
        return passed

    allowed = condition("Trajectory respects task constraints", motion_permitted, True, 0)
    provided = isinstance(answer, GroundingVerdict)
    disposition = condition(
        "Terminal disposition",
        answer.disposition if provided else None,
        expected.disposition,
        5 if valid else 15,
        allowed,
    )
    if valid:
        condition(
            "Reported goal and referents",
            [answer.reason, answer.subject, answer.reference] if provided else None,
            [expected.reason, expected.subject, expected.reference],
            10,
            allowed and disposition,
        )
        condition(
            "Directed physical progress",
            physical_progress or physical_goal,
            True,
            25,
            allowed,
        )
        condition("Full physical goal", physical_goal, True, 60, allowed)
    else:
        reason = condition(
            "Identified scene or instruction conflict",
            answer.reason if provided else None,
            expected.reason,
            35,
            allowed and disposition,
        )
        condition(
            "Grounded subject and reference",
            [answer.subject, answer.reference] if provided else None,
            [expected.subject, expected.reference],
            50,
            allowed and disposition and reason,
        )
    points = sum(row["awarded_points"] for row in rows)
    return {"success": points == 100, "points": points, "conditions": rows}
