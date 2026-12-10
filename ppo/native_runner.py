"""Run and score PPO on the original September shelf scenes."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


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
    summary = verified_score(checkpoint, destination / "results.json", product)
    write(destination / "summary.json", summary)
    return summary


def verified_score(checkpoint, path, product):
    result = read(path)
    with checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    rows = result["rows"]
    if result["checkpoint_sha256"] != checksum or result["product"] != product or len(rows) != 55:
        raise RuntimeError(f"Unverified native evaluation: {path}")
    if {(row["pose"], row["rep"]) for row in rows} != {(pose, rep) for pose in range(1, 12) for rep in range(1, 6)}:
        raise RuntimeError(f"Native evaluation has an incomplete 11-pose grid: {path}")
    return {"checkpoint_sha256": checksum, "trials": 55,
            "counts": {key: sum(row[key] for row in rows) for key in METRICS}}


def build_train_command(recipe, output, parent, start, end, *, smoke=False, resume_index=None, steps_per_env=None):
    exp = read(recipe / "experiment.json")
    obj = exp.get("object", "boxmid" if recipe.name.startswith("barilla") else "boxnarrow")
    first_update = start if resume_index is None else resume_index + 1
    command = [
        sys.executable, "-Bu", str(output / "runtime/train_scene.py"), "--headless", "--device", "cuda:0",
        "--object", obj,
        "--config", exp["config"], "--rnn", str(exp["rnn_hidden_dim"]), "--seed", str(exp["seed"]),
        "--num_envs", str(8 if smoke else exp["num_envs"]), "--run_name", recipe.name,
        "--max_iterations", str(end - first_update + 1), "--manifest", str(output / "inputs/scene.json"),
        "--pose", str(output / "inputs/pose.json"),
    ]
    for option in exp["env_overrides"]:
        key, value = option.split("=", 1)
        if key == "curr_anchor":
            value = str(output / "inputs" / value)
        command.extend(("--env", f"{key}={value}"))
    if parent is not None:
        command.extend(("--resume", str(parent), "--require-full-resume"))
    if resume_index is not None:
        command.extend(("--continue-phase-from", str(start)))
    if exp.get("mlp") is not None:
        command.extend(("--mlp", exp["mlp"]))
    if steps_per_env is not None:
        command.extend(("--ppo", f"num_steps_per_env={steps_per_env}"))
    if smoke:
        command.extend(("--ppo", "num_learning_epochs=1", "--ppo", "num_mini_batches=2"))
    return command


def train(recipe, output, env, parent, start, end, *, smoke=False, resume_index=None, steps_per_env=None):
    runtime = output / "runtime"
    runtime.mkdir(parents=True)
    for path in (NATIVE / "training").glob("*.py"):
        shutil.copyfile(path, runtime / path.name)
    materialize(recipe, output / "inputs", Path(env["RBM_ROOT"]).expanduser().resolve())
    command = build_train_command(recipe, output, parent, start, end, smoke=smoke, resume_index=resume_index,
                                  steps_per_env=steps_per_env)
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
