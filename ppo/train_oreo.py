"""Reproduce the two-phase Oreo PPO recipe with the corrected approach reward."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_recorded import check_gpu


ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "native"
RECIPES = NATIVE / "recipes"
METRICS = ("R", "G", "L", "SRw")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def with_runtime_paths():
    env = dict(os.environ)
    if "RBM_ROOT" not in env:
        env["RBM_ROOT"] = str(ROOT.parent / "assets/local/robobench")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "runtime"), *filter(None, [env.get("PYTHONPATH")])]
    )
    return env


def materialize(recipe, output, asset_root):
    output.mkdir(parents=True, exist_ok=True)
    scene = read(recipe / "scene.json")
    for obj in [scene["target"], *scene["neighbors"]]:
        marker = "$" + "{RBM_ROOT}/"
        usd = obj["usd"]
        if not usd.startswith(marker):
            raise ValueError(f"Expected a relative RoboBenchMart asset: {usd}")
        file = asset_root / usd.removeprefix(marker)
        if not file.is_file():
            raise FileNotFoundError(file)
        obj["usd"] = str(file)
    write(output / "scene.json", scene)
    for name in ("pose.json", "anchor.json"):
        shutil.copyfile(recipe / name, output / name)


def run_logged(command, destination, env):
    with destination.open("x") as log:
        print(json.dumps(command), file=log, flush=True)
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def score(checkpoint, recipe, destination, product, env):
    materialize(recipe, destination, Path(env["RBM_ROOT"]).expanduser().resolve())
    task = read(recipe / "experiment.json")
    task["scene_manifest"] = str(destination / "scene.json")
    task["start_pose"] = str(destination / "pose.json")
    task["env_overrides"] = [
        term for term in task["env_overrides"]
        if term.split("=", 1)[0] not in {"curr_anchor", "approach_new_minimum"}
    ]
    write(destination / "experiment.json", task)
    local_checkpoint = destination / checkpoint.name
    local_checkpoint.symlink_to(checkpoint)
    run_logged(
        [sys.executable, "-Bu", str(NATIVE / "evaluation/score_grid.py"), "--headless", "--device", "cuda:0",
         "--object", product, "--checkpoint", str(local_checkpoint), "--out", str(destination)],
        destination / "eval.log", env,
    )
    result = read(destination / "results.json")
    with checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    rows = result["rows"]
    if result["checkpoint_sha256"] != checksum or len(rows) != 55:
        raise RuntimeError(f"Unverified native evaluation: {destination}")
    if not all(sum(row["pose"] == pose for row in rows) == 5 for pose in range(1, 12)):
        raise RuntimeError(f"Native evaluation has an incomplete 11-pose grid: {destination}")
    summary = {"checkpoint_sha256": checksum, "trials": 55,
               "counts": {key: sum(row[key] for row in rows) for key in METRICS}}
    write(destination / "summary.json", summary)
    return summary


def train(recipe, output, env, parent, start, end, *, smoke=False):
    runtime = output / "runtime"
    runtime.mkdir(parents=True)
    for path in (NATIVE / "training").glob("*.py"):
        shutil.copyfile(path, runtime / path.name)
    materialize(recipe, output / "inputs", Path(env["RBM_ROOT"]).expanduser().resolve())
    exp = read(recipe / "experiment.json")
    command = [
        sys.executable, "-Bu", str(runtime / "train_scene.py"), "--headless", "--device", "cuda:0",
        "--object", "boxmid" if recipe.name.startswith("barilla") else "boxnarrow",
        "--config", exp["config"], "--rnn", str(exp["rnn_hidden_dim"]), "--seed", str(exp["seed"]),
        "--num_envs", str(8 if smoke else exp["num_envs"]), "--run_name", recipe.name,
        "--max_iterations", str(end - start + 1), "--manifest", str(output / "inputs/scene.json"),
        "--pose", str(output / "inputs/pose.json"),
    ]
    for option in exp["env_overrides"]:
        key, value = option.split("=", 1)
        if key == "curr_anchor":
            value = str(output / "inputs" / value)
        command.extend(("--env", f"{key}={value}"))
    if parent is not None:
        command.extend(("--resume", str(parent)))
    if smoke:
        command.extend(("--ppo", "num_learning_epochs=1", "--ppo", "num_mini_batches=2"))
    run_logged(command, output / "train.log", env)
    checkpoints = list((runtime / "logs/scene437").glob(f"*_{recipe.name}/model_{end}.pt"))
    if len(checkpoints) != 1:
        raise RuntimeError(f"Expected checkpoint {end}; see {output / 'train.log'}")
    return checkpoints[0]


def verify_parent(checkpoint, index):
    import torch

    record = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if record["iter"] != index or not record["optimizer_state_dict"]["state"]:
        raise ValueError(f"Expected the full optimizer checkpoint saved at index {index}")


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
