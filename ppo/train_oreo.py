"""Reproduce the two-phase Oreo PPO recipe with the corrected approach reward."""

import argparse
import json
from pathlib import Path

from native_runner import RECIPES, score, train, verified_score, verify_parent, with_runtime_paths
from run_native_expert import run_phases, shift_phases
from run_recorded import check_gpu


def main(args):
    check_gpu()
    env = with_runtime_paths()
    if args.action == "smoke":
        print(train(RECIPES / "oreo_soft", args.output, env, None, 0, 0, smoke=True))
        return
    if args.action == "evaluate":
        recipe = RECIPES / args.profile
        product = "barilla" if args.profile.startswith("barilla") else "oreo"
        print(json.dumps(score(args.checkpoint, recipe, args.output, product, env)))
        return
    if args.action == "restore-parent":
        verify_parent(args.checkpoint, 400)
        print(train(RECIPES / "barilla_fr3", args.output, env, args.checkpoint, 400, 1000))
        return

    verify_parent(args.checkpoint, args.parent_index)
    if args.parent_evaluation:
        barilla = verified_score(args.checkpoint, args.parent_evaluation, "barilla")
    else:
        barilla = score(args.checkpoint, RECIPES / "barilla_fr3", args.output / "baseline_barilla", "barilla", env)
    phases = shift_phases((("oreo_soft", 1000, 1800), ("oreo_strict", 1800, 2500)), args.parent_index)
    run_phases("oreo", phases, args.output, args.checkpoint, env, barilla=barilla,
               phase_checkpoint=args.phase_checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "restore-parent", "evaluate", "smoke"))
    parser.add_argument("--checkpoint", type=lambda value: Path(value).expanduser().resolve())
    parser.add_argument("--output", type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument("--profile", choices=("barilla_fr3", "oreo_soft", "oreo_strict"), default="oreo_strict")
    parser.add_argument("--parent-index", type=int, choices=(500, 1000), default=1000)
    parser.add_argument("--parent-evaluation", type=Path, help="Verified Barilla results.json for this parent")
    parser.add_argument("--phase-checkpoint", type=lambda value: Path(value).expanduser().resolve(),
                        help="Full checkpoint from the interrupted first phase.")
    args = parser.parse_args()
    if args.action != "smoke" and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("--checkpoint must point to a readable checkpoint")
    if args.output.exists():
        parser.error("--output must be a new directory")
    main(args)
