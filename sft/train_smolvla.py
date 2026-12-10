"""Reproduce the SmolVLA release fine-tuning recipe."""

import argparse
from pathlib import Path
import subprocess
import sys

from device import check_training_device
from release_view import LAYOUT_SIZES


ROOT = Path(__file__).resolve().parent
RELEASE = ROOT.parent / "dataset"
LAYOUTS = tuple(LAYOUT_SIZES)
PRODUCTS = ("cola", "nutella", "barilla", "havregryn", "milk", "oreo")


def main(args):
    check_training_device()
    command = [
        sys.executable, "-Bu", str(ROOT / "components/train_sft.py"),
        "--matched-layout", args.layout, "--matched-manifest", str(args.release / "manifest.jsonl"),
        "--dataset-root", str(args.release / "data"), "--products", *PRODUCTS, "--frozen-release",
        "--initialization", str(args.initialization), "--processor", str(args.processor),
        "--output-root", str(args.output), "--steps", str(args.steps), "--batch", "32",
        "--workers", "2", "--resume-every", "250", "--bf16",
    ]
    if args.smoke:
        command.append("--smoke")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--release", type=lambda value: Path(value).resolve(), default=RELEASE)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
