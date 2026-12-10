"""Run archived expert phases and evaluate their saved milestones."""

import argparse
import json
from pathlib import Path

from native_runner import RECIPES, build_train_command, score, train, verify_parent, with_runtime_paths, write
from run_recorded import check_gpu


def run(product, phases, *, requires_parent=False):
    parser = argparse.ArgumentParser(description=f"Run the September {product} PPO recipe.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=requires_parent)
    parser.add_argument("--dry-run", action="store_true", help="Print phase commands without starting Isaac.")
    if product == "barilla":
        parser.add_argument("--through-parent", action="store_true", help="Stop at the parent used for transfer.")
    args = parser.parse_args()
    output = args.output.resolve()
    parent = args.parent.resolve() if args.parent else None
    if product == "barilla":
        if parent:
            phases = phases[1:]
        if args.through_parent:
            recipe, start, _ = phases[-1]
            phases = (*phases[:-1], (recipe, start, 1000))

    if args.dry_run:
        plan = []
        for recipe, start, end in phases:
            stage = output / recipe
            command = build_train_command(RECIPES / recipe, stage, parent, start, end)
            plan.append({"recipe": recipe, "start_index": start, "export_index": end, "command": command})
            parent = stage / f"runtime/logs/scene437/<run>_{recipe}/model_{end}.pt"
        print(json.dumps(plan, indent=2))
        return

    if output.exists():
        parser.error("--output must be a new directory")
    if parent and not parent.is_file():
        parser.error("--parent must point to a readable checkpoint")
    check_gpu()
    if parent is not None:
        verify_parent(parent, phases[0][1])
    env = with_runtime_paths()
    output.mkdir(parents=True)
    status_path = output / "status.json"
    scores = {}
    evaluation_recipe = RECIPES / phases[-1][0]
    for recipe, start, end in phases:
        write(status_path, {"stage": recipe, "start_index": start, "export_index": end, "scores": scores})
        parent = train(RECIPES / recipe, output / recipe, env, parent, start, end)
        indices = sorted({end, *(index for index in range(500, end, 500) if index > start)})
        for index in indices:
            checkpoint = parent.with_name(f"model_{index}.pt")
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            scores[str(index)] = score(checkpoint, evaluation_recipe, output / f"eval_{index}", product, env)
            write(status_path, {"stage": f"evaluating_{recipe}", "checkpoint": str(parent), "scores": scores})
    write(status_path, {"stage": "complete", "checkpoint": str(parent), "scores": scores})
