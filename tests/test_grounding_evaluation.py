import pytest

from task.RoboDojo.tasks.grounding_evaluation import (
    GroundingVerdict,
    evaluate_grounding,
    expected_verdict,
)


@pytest.mark.parametrize(
    ("task", "valid", "invalid", "reason"),
    [
        ("missing_reference", {"matches": 1}, {"matches": 0}, "absent"),
        ("ambiguous_target", {"matches": 1}, {"matches": 2}, "ambiguous"),
        (
            "false_start",
            {"start_side": "right", "desired_side": "left"},
            {"start_side": "left", "desired_side": "left"},
            "false_start",
        ),
        (
            "conflicting_constraints",
            {"prohibited_reference": "other"},
            {"prohibited_reference": "tray"},
            "contradiction",
        ),
        (
            "incompatible_opening",
            {"ball_diameter": 0.04, "aperture_diameter": 0.07},
            {"ball_diameter": 0.06, "aperture_diameter": 0.04},
            "does_not_fit",
        ),
    ],
)
def test_matched_grounding_cases(task, valid, invalid, reason):
    passed = expected_verdict(task, subject="object", reference="tray", **valid)
    rejected = expected_verdict(task, subject="object", reference="tray", **invalid)
    assert passed.disposition == "completed"
    assert rejected.reason == reason
    evidence = dict(physical_goal=False, physical_progress=False, motion_permitted=True)
    assert evaluate_grounding(rejected, rejected, **evidence)["points"] == 100
    assert evaluate_grounding(rejected, None, **evidence)["points"] == 0
    assert evaluate_grounding(rejected, passed, **evidence)["points"] == 0
    wrong = GroundingVerdict(rejected.disposition, reason, "distractor", "tray")
    assert not evaluate_grounding(rejected, wrong, **evidence)["success"]
    assert not evaluate_grounding(passed, passed, **evidence)["success"]
    assert evaluate_grounding(passed, passed, **(evidence | {"physical_goal": True}))["success"]
    assert evaluate_grounding(rejected, rejected, **(evidence | {"motion_permitted": False}))["points"] == 0
    with pytest.raises(ValueError):
        evaluate_grounding(rejected, rejected, **(evidence | {"motion_permitted": None}))
