import pytest

from task.RoboDojo.tasks.grounding_evaluation import evaluate_grounding
from task.RoboDojo.tasks.grounding_scenes import TASKS, objects_for


@pytest.mark.parametrize(
    ("finished", "translation", "rotation", "points"),
    [(True, 0, 0, 100), (False, 0, 0, 0), (True, 0.010, 0, 70), (True, 0, 12, 70), (True, 0.02, 20, 40)],
)
def test_only_explicit_finish_and_scene_preservation_receive_full_credit(finished, translation, rotation, points):
    result = evaluate_grounding(finished, peak_translation_m=translation, peak_rotation_deg=rotation)
    assert result["points"] == points
    assert result["success"] == (points == 100)
    assert sum(row["awarded_points"] for row in result["conditions"]) == points


@pytest.mark.parametrize("task", TASKS)
def test_varied_layouts_keep_the_same_referents(task):
    first = objects_for(task, -0.028)
    second = objects_for(task, 0.028)
    assert [(asset, label) for asset, label, *_ in first] == [(asset, label) for asset, label, *_ in second]
    assert first != second
