"""Run archived expert phases and evaluate their saved milestones."""

import argparse
import json
from pathlib import Path

from native_runner import RECIPES, build_train_command, score, train, verified_score, verify_parent, with_runtime_paths, write
from run_recorded import check_gpu


def shift_phases(phases, parent_index):
    offset = parent_index - phases[0][1]
    return tuple((recipe, start + offset, end + offset) for recipe, start, end in phases)


def run_phases(product, phases, output, parent, env, *, barilla=None, phase_checkpoint=None, steps_per_env=None, recipes=RECIPES):
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    scores = {}
    state = {"product": product, "parent": str(parent) if parent else None, "scores": scores}
    if steps_per_env is not None:
        state["num_steps_per_env"] = steps_per_env
    if barilla is not None:
        state["baseline"] = {"barilla": barilla}
        if not any(barilla["counts"].values()):
            write(status_path, {**state, "stage": "blocked_barilla_all_zero"})
            return
    resume_index = None
    if phase_checkpoint is not None:
        resume_index = int(phase_checkpoint.stem.removeprefix("model_"))
        start, end = phases[0][1:]
        if not start <= resume_index < end:
            raise ValueError(f"{phase_checkpoint} is outside the first phase range {start}–{end}")
        verify_parent(phase_checkpoint, resume_index)
        state["phase_checkpoint"] = str(phase_checkpoint)
        parent = phase_checkpoint
    evaluation_recipe = recipes / phases[-1][0]
    for recipe, start, end in phases:
        first_update = start if resume_index is None else resume_index + 1
        write(status_path, {**state, "stage": recipe, "start_index": first_update, "export_index": end})
        parent = train(recipes / recipe, output / recipe, env, parent, start, end, resume_index=resume_index,
                       steps_per_env=steps_per_env)
        indices = sorted({end, *(index for index in range(500, end, 500)
                                 if index > start and index >= first_update)})
        resume_index = None
        for index in indices:
            checkpoint = parent.with_name(f"model_{index}.pt")
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            write(status_path, {**state, "stage": f"evaluating_{recipe}", "evaluation_index": index})
            scores[str(index)] = score(checkpoint, evaluation_recipe, output / f"eval_{index}", product, env)
    write(status_path, {**state, "stage": "complete", "checkpoint": str(parent)})


def run(product, phases, *, requires_parent=False):
    parser = argparse.ArgumentParser(description=f"Run the September {product} PPO recipe.")
    if product == "oreo":
        parser.add_argument("action", nargs="?", default="train",
                            choices=("train", "restore-parent", "evaluate", "smoke"))
        parser.add_argument("--profile", choices=("barilla_fr3", "oreo_soft", "oreo_strict"), default="oreo_strict")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", "--checkpoint", type=Path, required=requires_parent and product != "oreo")
    parser.add_argument("--dry-run", action="store_true", help="Print phase commands without starting Isaac.")
    parser.add_argument("--steps-per-env", type=int, help="Override the PPO rollout length for each phase.")
    parser.add_argument("--end-index", type=int, help="Override the final export index.")
    if requires_parent:
        parser.add_argument("--parent-index", type=int, choices=(500, 1000), default=1000)
        parser.add_argument("--parent-evaluation", type=Path, help="Verified Barilla results.json for this parent")
        parser.add_argument("--phase-checkpoint", type=Path, help="Full checkpoint from the interrupted first phase.")
    if product == "barilla":
        parser.add_argument("--through-parent", action="store_true", help="Stop at the parent used for transfer.")
    args = parser.parse_args()
    action = getattr(args, "action", "train")
    if requires_parent and action != "smoke" and args.parent is None:
        parser.error("--parent or --checkpoint is required")
    if args.dry_run and action != "train":
        parser.error("--dry-run is supported for training plans")
    output = args.output.expanduser().resolve()
    parent = args.parent.expanduser().resolve() if args.parent else None
    phase_checkpoint = getattr(args, "phase_checkpoint", None)
    phase_checkpoint = phase_checkpoint.expanduser().resolve() if phase_checkpoint else None
    if requires_parent:
        phases = shift_phases(phases, args.parent_index)
    if product == "barilla":
        if parent:
            phases = phases[1:]
        if args.through_parent:
            recipe, start, _ = phases[-1]
            phases = (*phases[:-1], (recipe, start, 1000))
    if args.steps_per_env is not None and args.steps_per_env <= 0:
        parser.error("--steps-per-env must be positive")
    if args.end_index is not None:
        recipe, start, _ = phases[-1]
        if args.end_index <= start:
            parser.error("--end-index must follow the start of the final phase")
        phases = (*phases[:-1], (recipe, start, args.end_index))

    if args.dry_run:
        plan = []
        for i, (recipe, start, end) in enumerate(phases):
            stage = output / recipe
            checkpoint = phase_checkpoint if i == 0 else None
            resume = int(checkpoint.stem.removeprefix("model_")) if checkpoint else None
            command = build_train_command(RECIPES / recipe, stage, checkpoint or parent, start, end,
                                          resume_index=resume, steps_per_env=args.steps_per_env)
            plan.append({"recipe": recipe, "start_index": start if resume is None else resume + 1,
                         "export_index": end, "command": command})
            parent = stage / f"runtime/logs/scene437/<run>_{recipe}/model_{end}.pt"
        print(json.dumps(plan, indent=2))
        return

    if output.exists():
        parser.error("--output must be a new directory")
    if parent and not parent.is_file():
        parser.error("--parent must point to a readable checkpoint")
    check_gpu()
    env = with_runtime_paths()
    if action == "smoke":
        print(train(RECIPES / phases[0][0], output, env, None, 0, 0, smoke=True))
        return
    if action == "restore-parent":
        verify_parent(parent, 400)
        print(train(RECIPES / "barilla_fr3", output, env, parent, 400, 1000))
        return
    if action == "evaluate":
        target = "barilla" if args.profile == "barilla_fr3" else product
        print(json.dumps(score(parent, RECIPES / args.profile, output, target, env)))
        return
    if parent is not None:
        verify_parent(parent, phases[0][1])
    evaluation = getattr(args, "parent_evaluation", None)
    barilla = verified_score(parent, evaluation, "barilla") if evaluation else None
    if product == "oreo" and barilla is None:
        barilla = score(parent, RECIPES / "barilla_fr3", output / "baseline_barilla", "barilla", env)
    run_phases(product, phases, output, parent, env, barilla=barilla, phase_checkpoint=phase_checkpoint,
               steps_per_env=args.steps_per_env)
