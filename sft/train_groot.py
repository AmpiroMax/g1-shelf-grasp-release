"""Run the GR00T release recipe from a prepared shelf view."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent / "finetune"


def main(args):
    receipt = json.loads((args.view / "queue_data.json").read_text())
    if receipt["camera"] != "right_wrist_ccw90_letterbox_v1":
        raise ValueError("The training view uses a different wrist camera transform")
    launch = [
        "--dataset-path", str(args.view), "--embodiment-tag", "NEW_EMBODIMENT",
        "--modality-config-path", str(ROOT / "groot/g1_ft_modality.py"),
    ]
    env = dict(os.environ, GROOT_ROOT=str(args.source), G1_FT_MAP=str(ROOT / "maps/g1_right_7f.json"),
               GROOT_LOAD_BF16="1", GROOT_OPTIM="adafactor", WANDB_MODE="disabled")
    if args.qwen is not None:
        env["GROOT_QWEN_PATH"] = str(args.qwen)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(args.source), str(ROOT), *filter(None, [env.get("PYTHONPATH")])]
    )
    subprocess.run(
        [sys.executable, "-Bu", "gr00t/data/stats.py", *launch],
        cwd=args.source, env={**env, "CUDA_VISIBLE_DEVICES": ""}, check=True,
    )
    command = [
        sys.executable, "-Bu", str(ROOT / "groot/launch_finetune_local.py"), *launch,
        "--base-model-path", str(args.base), "--output-dir", str(args.output), "--max-steps", "12000",
        "--save-steps", "2000", "--save-total-limit", "2", "--global-batch-size", "16",
        "--gradient-accumulation-steps", "2", "--learning-rate", "1e-4", "--dataloader-num-workers", "4",
        "--color-jitter-params", "brightness", "0.3", "contrast", "0.4",
        "saturation", "0.5", "hue", "0.08",
    ]
    if args.resume:
        command.append("--resume-from-checkpoint")
    subprocess.run(command, cwd=args.source, env=env, check=True)
    checkpoint = args.output / "checkpoint-12000"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != 12000:
        raise RuntimeError(f"Incomplete GR00T checkpoint: {checkpoint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base", "view", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--qwen", type=lambda value: Path(value).resolve())
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args())
