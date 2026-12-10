"""Reproduce the archived milk transfer from a specified Barilla checkpoint and check both training phases."""
import argparse
import hashlib
from pathlib import Path
import shutil

from native_runner import RECIPES, read, score, train, verified_score, verify_parent, with_runtime_paths, write
from run_native_expert import run_phases, shift_phases
from run_recorded import check_gpu


def prepare_recipes(archive, destination):
    for phase in ("milk_soft", "milk_strict"):
        src = RECIPES / phase
        receipt = read(src / "receipt.json")
        original = archive / receipt["run"] / "experiment.json"
        if hashlib.sha256(original.read_bytes()).hexdigest() != receipt["experiment_sha256"]:
            raise ValueError(f"Unexpected archived recipe: {original}")
        config = read(original)
        # Rebind file locations only. Retain the archived options, including their order.
        config.update(scene_manifest="scene.json", start_pose="pose.json")
        config["env_overrides"] = [
            "curr_anchor=anchor.json" if item.startswith("curr_anchor=") else item
            for item in config["env_overrides"]
        ]
        shutil.copytree(src, destination / phase)
        write(destination / phase / "experiment.json", config)


def main(args):
    check_gpu()
    env = with_runtime_paths()
    stage = args.output.resolve()
    stage.mkdir(parents=True, exist_ok=False)
    recipes = stage / "recipes"
    prepare_recipes(args.archive.resolve(), recipes)
    if args.resume_barilla:
        parent = args.resume_barilla.resolve()
        index = int(parent.stem.removeprefix("model_"))
        if not 400 <= index < 1000:
            raise ValueError("Expected a Barilla friction-3 checkpoint before index 1000")
        verify_parent(parent, index)
        write(stage / "parent_recovery.json", {"start_index": index, "sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
                                               "path": str(parent), "export_index": 1000})
        parent = train(RECIPES / "barilla_fr3", stage / "barilla_fr3", env, parent, 400, 1000, resume_index=index)
    else:
        parent = args.parent.resolve()
    parent_index = int(parent.stem.removeprefix("model_"))
    verify_parent(parent, parent_index)
    if args.parent_evaluation:
        baseline = verified_score(parent, args.parent_evaluation, "barilla")
    else:
        baseline = score(parent, RECIPES / "barilla_fr3", stage / "baseline_barilla", "barilla", env)
    phases = shift_phases((("milk_soft", 1000, 1500), ("milk_strict", 1500, 1900)), parent_index)
    run_phases("milk", phases,
               stage, parent, env, barilla=baseline, recipes=recipes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parent", type=Path, help="Full Barilla checkpoint; both phase budgets are relative to its index.")
    source.add_argument("--resume-barilla", type=Path, help="Checkpoint from the same Barilla friction-3 phase.")
    parser.add_argument("--parent-evaluation", type=Path, help="Existing 55-start evaluation of the selected parent.")
    parser.add_argument("--archive", type=Path, default=RECIPES.parent / "archive",
                        help="Directory with the archived milk configurations (bundled by default).")
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())
