"""Execute cached DexGraspNet 2.0, GraspTTA or ISAGrasp predictions in Isaac Lab."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
BOHR_GPU1 = "GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c"


def referenced_file(value, *roots):
    source = Path(os.path.expandvars(value)).expanduser()
    candidates = [source] if source.is_absolute() else [root / source for root in roots]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {value!r} relative to {roots!r}")


def portable_task(task, output, asset_root):
    experiment = json.loads(task.read_text())
    pose = referenced_file(experiment["start_pose"], task.parent)
    source = referenced_file(experiment["scene_manifest"], task.parent)
    scene = json.loads(source.read_text())
    if asset_root:
        for item in [scene["target"], *scene["neighbors"]]:
            usd = item["usd"]
            _, delimiter, relative = usd.partition("/assets_usd/")
            if delimiter:
                target = Path(asset_root) / "assets_usd" / relative
                if not target.is_file():
                    raise FileNotFoundError(target)
                item["usd"] = str(target)
    scene_path = output / "scene.json"
    scene_path.write_text(json.dumps(scene, indent=2))
    values = []
    for value in experiment.get("env_overrides", []):
        key, separator, raw = value.partition("=")
        if key == "curr_anchor" and separator and raw:
            value = f"{key}={referenced_file(raw, task.parent, pose.parent)}"
        values.append(value)
    experiment.update(scene_manifest=str(scene_path), start_pose=str(pose), env_overrides=values)
    task_path = output / "experiment.json"
    task_path.write_text(json.dumps(experiment, indent=2))
    return task_path


def main(args):
    env = dict(os.environ)
    if not env.get("CUDA_VISIBLE_DEVICES") or "," in env["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("Select exactly one physical GPU with CUDA_VISIBLE_DEVICES")
    if socket.gethostname().split(".")[0].lower() in {"bohr", "borh22"} and env["CUDA_VISIBLE_DEVICES"] != BOHR_GPU1:
        raise ValueError("Bohr requires the UUID of physical GPU 1")
    tasks = json.loads((args.inputs / "sources.json").read_text())
    if not tasks:
        raise ValueError("The controller requires at least one matched trial")
    for folder in ("proposals", "clouds"):
        for lane in range(len(tasks)):
            path = args.inputs / folder / f"{args.product}_{lane}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
    args.output.mkdir(parents=True)
    task = portable_task(args.task, args.output, env.get("RBM_ROOT"))
    for entry in args.inputs.iterdir():
        if entry.name in {"sources.json", "proposals", "clouds"} or (entry.suffix == ".npz" and entry.stem.isdigit()):
            (args.output / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    env.update(
        SHELF_POSE_METHOD=args.model, DEX_OUT=str(args.output), DEX_SCENE=args.product,
        SHELF_LAYOUT=args.layout, SEPTEMBER_RULE_SKU=args.product, CLOSURE_RULE=args.closure,
    )
    env.pop("DEX_SELECTION", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT.parent / "ppo/runtime"), *filter(None, [env.get("PYTHONPATH")])]
    )
    subprocess.run(
        [sys.executable, "-Bu", str(ROOT / "main.py"), "--checkpoint", str(args.checkpoint),
         "--task_exp", str(task), "--out", str(args.output), "--paired_eval",
         "--episodes", str(len(tasks)), "--num_envs", str(len(tasks)), "--headless", "--device", "cuda:0",
         "--keep", "all", "--preview", "0", "--seed", str(args.seed), "--soft", "0",
         "--instruction", args.instruction, "--render_hw", "240", "320", "--save_hw", "180", "240",
         "--render_every", "5", "--set", "nbr_spawn_radius=0", "--set", "nbr_shift_max=0.01",
         "--set", "nbr_tilt_max=0.17", "--set", "hand_effort=1.0",
         "--kit_args", "--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/renderer/activeGpus=0"],
        env=env, cwd=ROOT, check=True,
    )
    if not (args.output / "attempts.jsonl").is_file():
        raise RuntimeError(f"No physical rollouts were recorded: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("dex", "tta", "isa"), required=True)
    parser.add_argument("--product", choices=("barilla", "cola", "havregryn", "milk", "nutella", "oreo"), required=True)
    parser.add_argument("--layout", choices=("crowded", "loose", "single"), default="crowded")
    parser.add_argument("--closure", choices=("fixed", "near"), default="fixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instruction", required=True)
    for name in ("inputs", "checkpoint", "task", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    main(parser.parse_args())
