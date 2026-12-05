"""Produce disturbed/sham replays from identical RoboDojo source layouts."""

import argparse
import json
from pathlib import Path

BASES = {
    "recover_incline_slip": "incline_transport",
    "recover_insertion_shift": "plug_in_charger",
    "recover_payload_loss": "basket_transport_partial",
    "recover_tower_support_shift": "build_tower",
    "recover_route_blocked": "basket_transport_empty",
}


def build(root, task, seed, source):
    layout = json.loads(source.read_text())
    layout["Table"].setdefault("task_variation", {}).update(
        recovery_condition="disturbed" if seed % 2 else "sham",
        version=1,
        task=task,
        seed=seed,
        recovery_source=source.relative_to(root).as_posix(),
    )
    if task == "recover_route_blocked":
        top = layout["Table"]["default_pos"][2] + layout["Table"]["scale"][2] / 2
        # Stow the gate beyond the table until a route has been chosen.
        gate = {
            "relative_plane": "Table",
            "label": "route_gate",
            "category": "recovery_gate",
            "default_pos": [0, 1.1, top + 0.10],
            "default_ori": [1, 0, 0, 0],
            "category_idx": 0,
            "scale": [1.0, 1.0, 1.0],
            "physics": {"type": "geometry", "collision": True},
        }
        layout.setdefault("Geometry", {})["recovery_gate"] = [gate]
    paths = root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed)
    paths.mkdir(parents=True, exist_ok=True)
    (paths / f"{task}_0.json").write_text(json.dumps(layout, indent=2) + "\n")
    return layout


def prepare(root, task, seeds):
    if task == "recover_route_blocked":
        import sys

        sys.path.insert(0, str(root))
        from scripts.custom_tasks.build_grounding import (
            _bounds_metadata,
            _usd_end,
            _usd_start,
            shape,
        )

        path = root / "Assets/Object/RoboDojo/Geometry/recovery_gate/00000"
        path.mkdir(parents=True, exist_ok=True)
        size = (0.055, 0.26, 0.20)
        (path / "object.usd").write_text(
            _usd_start("RouteGate") + shape("Gate", "Cube", (0, 0, 0), size, (0.88, 0.15, 0.08)) + _usd_end()
        )
        (path / "metadata.json").write_text(json.dumps(_bounds_metadata(size, (0, 0, 0), 0), indent=2) + "\n")
    base = BASES[task]
    inputs = root / "Assets/Eval_Layout/RoboDojo/arx_x5"
    for seed in seeds:
        pair = seed // 2
        if base in ("plug_in_charger", "build_tower"):
            source = inputs / "0" / f"{base}_{pair}.json"
        else:
            source = inputs / str(pair) / f"{base}_0.json"
        if not source.is_file():
            raise FileNotFoundError(f"Prepare the exact base replay first: {source}")
        build(root, task, seed, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=BASES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = parser.parse_args()
    prepare(args.root, args.task, args.seeds)
