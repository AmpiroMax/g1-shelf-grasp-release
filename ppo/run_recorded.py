"""Reproduce the recorded Coca-Cola or Nutella PPO stage sequence."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
BOHR_GPU1 = "GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c"


def read(path):
    return json.loads(path.read_text())


def recorded_source(variant, module, expected_digest):
    sources = ROOT / "recorded/sources"
    name = f"{variant}_{module}.py"
    archived_digest = read(sources / "sha256.json")[name]
    base = (sources / f"capped_{module}.py").resolve(strict=True)
    if variant == "capped":
        content = base.read_bytes()
    else:
        delta = sources / f"{variant}_{module}.patch"
        content = subprocess.check_output(["patch", "-s", "-f", "-F", "0", "-o", "-", str(base), str(delta)])
    digest = hashlib.sha256(content).hexdigest()
    if digest != archived_digest or (expected_digest is not None and digest != expected_digest):
        raise ValueError(f"Recorded source checksum mismatch: {name}")
    return content, digest


def launch(sku, *, ablations=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--parent", type=lambda value: Path(value).resolve())
    parser.add_argument("--phase-from", type=int, default=1)
    parser.add_argument("--phase-through", type=int)
    parser.add_argument("--dry-run", action="store_true")
    if ablations:
        parser.add_argument("--ablation", choices=ablations, help="Run a recorded reward ablation from scratch")
    args = parser.parse_args()
    root = ROOT / "recorded"
    recipe = root / sku
    if ablation := getattr(args, "ablation", None):
        recipe = recipe / "ablations" / ablation
    phases = sorted(recipe.glob("phase_*"))
    stop = args.phase_through or len(phases)
    if not 1 <= args.phase_from <= stop <= len(phases):
        parser.error("Choose an existing, non-empty phase range")
    selected = phases[args.phase_from - 1:stop]
    parent = args.parent
    expected_start = read(selected[0] / "receipt.json")["resume_index"]
    if (expected_start is None) != (parent is None):
        parser.error(f"This phase expects parent index {expected_start}")
    if parent is not None and parent.name != f"model_{expected_start}.pt":
        parser.error(f"Expected model_{expected_start}.pt")
    if not args.dry_run:
        check_gpu()
    for phase in selected:
        exp, receipt = read(phase / "experiment.json"), read(phase / "receipt.json")
        runtime = args.output / phase.name / "runtime"
        variant = receipt.get("source_variant", "capped" if exp.get("reward_source_sha256") else "base")
        original, digest = recorded_source(variant, "scene_env", receipt.get(
            "reward_source_sha256", exp.get("reward_source_sha256")))
        trainer, trainer_digest = recorded_source(receipt.get("training_source_variant", variant),
                                                 "train_scene", receipt.get("training_source_sha256"))
        command = stage_command(sku, phase, runtime, exp, receipt, parent)
        if args.dry_run:
            print(json.dumps({"phase": phase.name, "command": command, "reward_source_sha256": digest,
                              "training_source_sha256": trainer_digest}))
            parent = runtime / f"model_{receipt['final_index']}.pt"
            continue
        if parent is not None and not parent.is_file():
            raise FileNotFoundError(parent)
        runtime.mkdir(parents=True)
        for path in (ROOT / "runtime").glob("*.py"):
            shutil.copyfile(path, runtime / path.name)
        (runtime / "scene_env.py").write_bytes(original)
        (runtime / "train_scene.py").write_bytes(trainer)
        env = dict(os.environ, PHYSICS_RECEIPT=str(runtime.parent / "physics.json"))
        with (runtime.parent / "train.log").open("x") as log:
            print(json.dumps(command), file=log, flush=True)
            subprocess.run(command, cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        paths = list(runtime.glob(f"logs/**/*_{phase.name}/model_{receipt['final_index']}.pt"))
        if len(paths) != 1:
            raise RuntimeError(f"Missing final checkpoint for {phase.name}; see {runtime.parent / 'train.log'}")
        parent = paths[0]
        print(parent, flush=True)


def check_gpu():
    device = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not device or "," in device:
        raise ValueError("Select exactly one physical GPU with CUDA_VISIBLE_DEVICES")
    if socket.gethostname().split(".")[0].lower() in {"bohr", "borh22"} and device != BOHR_GPU1:
        raise ValueError("Bohr requires the UUID of physical GPU 1")


def stage_command(sku, phase, runtime, exp, receipt, parent):
    start = receipt["resume_index"]
    end = receipt["final_index"]
    command = [
        sys.executable, "-Bu", str(runtime / "train_scene.py"), "--headless", "--device", "cuda:0",
        "--object", sku, "--config", exp["config"], "--rnn", str(exp["rnn_hidden_dim"]),
        "--arch", exp.get("policy_arch", "lstm"), "--num_envs", str(exp["num_envs"]),
        "--seed", str(exp["seed"]), "--manifest", str(phase / "scene.json"), "--pose", str(phase / "pose.json"),
        "--run_name", phase.name, "--max_iterations", str(end + 1 if start is None else end - start),
    ]
    if parent is not None:
        command.extend(("--resume", str(parent)))
    for flag, values in (("--env", exp["env_overrides"]), ("--ppo", exp["ppo_overrides"])):
        for term in values:
            key, value = term.split("=", 1)
            if flag == "--ppo" and key == "save_interval":
                continue
            if key in {"curr_anchor", "base_pose_grid"}:
                value = str(phase / value)
            command.extend((flag, f"{key}={value}"))
    return command
