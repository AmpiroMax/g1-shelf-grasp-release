"""Build the camera-corrected LeRobot view shared by GR00T and Octo."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "components"))


def main(args):
    from long_experiment_queue import PRODUCTS, digest, prepare_data
    from sft_selection import read_release

    manifest = args.release / "manifest.jsonl"
    data = args.release / "data"
    selection = read_release(data, PRODUCTS, args.layout, manifest)
    if args.smoke:
        selection = dict(list(selection.items())[:2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    corpus = {"root": str(data), "sha256": digest(manifest)}
    paths = {"finetune": ROOT / "finetune", "ffmpeg": args.ffmpeg}
    prepare_data("groot", args.output, corpus, args.layout, selection, paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("crowded", "loose", "single", "crowded_single", "mix"), required=True)
    parser.add_argument("--release", type=lambda value: Path(value).resolve(), default=ROOT.parent / "dataset")
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--ffmpeg", type=Path, default=Path("ffmpeg"))
    parser.add_argument("--smoke", action="store_true", help="Convert only two episodes to test the input pipeline")
    main(parser.parse_args())
