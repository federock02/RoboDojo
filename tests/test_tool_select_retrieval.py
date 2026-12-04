import json

import pytest

from scripts.custom_tasks import tool_select_retrieval as builder
from task.RoboDojo.tasks.seeded_task_variants import TASKS, generate_layout
from task.RoboDojo.tasks.tool_select_retrieval_geometry import payload_fits_target, seed_positions


def test_target_requires_the_package_footprint_to_fit():
    assert payload_fits_target((0.0, 0.0), (0.0, 0.0))
    assert not payload_fits_target((0.0, 0.0), (0.0, 0.10))


def test_all_ten_seed_layouts_keep_tool_selection_geometry_valid():
    template = json.loads(builder.TEMPLATE.read_text())
    reference = builder.build_reference(template)
    assert builder.TASK in TASKS
    layouts = [generate_layout(reference, builder.TASK, seed) for seed in range(10)]
    assert len({layout["Rigid"]["loop_payload"][0]["default_pos"][0] for layout in layouts}) == 10
    for seed, layout in enumerate(layouts):
        variation = layout["Table"]["task_variation"]
        assert variation["seed"] == seed
        assert "tool_choice" not in variation
        assert layout["Rigid"]["reaching_hook"][0]["default_pos"][:2] == pytest.approx(seed_positions(seed)["hook"])
        assert layout["Geometry"]["retrieval_channel"][0]["default_pos"][1] == pytest.approx(0.17)
        assert layout["Geometry"]["checkerboard"][0]["default_pos"][0] == pytest.approx(
            seed_positions(seed)["target"][0]
        )


def test_hook_and_paddle_assets_have_distinct_functional_geometry():
    hook = builder.rigid_usd("reaching_hook")
    paddle = builder.rigid_usd("silicone_paddle")
    channel = builder.channel_usd()
    assert "HookCurve" in hook and "SteelShaft" in hook
    assert "RoundedScraperBlade" in paddle and "SteelNeck" in paddle
    assert "RoofRail" in channel and "FrontStopLeft" in channel
    assert "PackageBody" in builder.rigid_usd("loop_payload") and "FrontLip" in channel
    assert 0.055 < builder.EXIT_WIDTH_M < builder.PADDLE_BLADE_WIDTH_M
    assert builder.ROOF_SLOT_WIDTH_M < builder.PADDLE_BLADE_WIDTH_M
