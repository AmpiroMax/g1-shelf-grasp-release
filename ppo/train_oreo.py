"""Reproduce the two-phase Oreo PPO recipe with the corrected approach reward."""

import argparse
import json
from pathlib import Path

from native_runner import RECIPES, score, train, verify_parent, with_runtime_paths, write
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

    verify_parent(args.checkpoint, 1000)
    barilla = score(args.checkpoint, RECIPES / "barilla_fr3", args.output / "baseline_barilla", "barilla", env)
    oreo = score(args.checkpoint, RECIPES / "oreo_soft", args.output / "baseline_oreo", "oreo", env)
    status = args.output / "status.json"
    baseline = {"barilla": barilla, "oreo": oreo}
    if not any(oreo["counts"].values()):
        write(status, {"stage": "blocked_all_zero", "baseline": baseline})
        return
    write(status, {"stage": "training_soft", "baseline": baseline})
    soft = train(RECIPES / "oreo_soft", args.output / "soft", env, args.checkpoint, 1000, 1800)
    strict_config = RECIPES / "oreo_strict"
    soft_checks = {}
    for index in (1500, 1800):
        soft_checks[str(index)] = score(
            soft.with_name(f"model_{index}.pt"), strict_config, args.output / f"oreo_{index}", "oreo", env
        )
    write(status, {"stage": "training_strict", "baseline": baseline, "soft": soft_checks})
    strict = train(strict_config, args.output / "strict", env, soft, 1800, 2500)
    strict_checks = {}
    for index in (2000, 2500):
        strict_checks[str(index)] = score(
            strict.with_name(f"model_{index}.pt"), strict_config, args.output / f"oreo_{index}", "oreo", env
        )
    write(status, {"stage": "complete", "baseline": baseline, "soft": soft_checks, "strict": strict_checks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "restore-parent", "evaluate", "smoke"))
    parser.add_argument("--checkpoint", type=lambda value: Path(value).expanduser().resolve())
    parser.add_argument("--output", type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument("--profile", choices=("barilla_fr3", "oreo_soft", "oreo_strict"), default="oreo_strict")
    args = parser.parse_args()
    if args.action != "smoke" and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("--checkpoint must point to a readable checkpoint")
    if args.output.exists():
        parser.error("--output must be a new directory")
    main(args)
