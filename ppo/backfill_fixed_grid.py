"""Batch-evaluate saved expert stages on one fixed physical shelf and pose grid."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from evaluate_milestones import checkpoint_index, evaluate, gpu_ready, read, write


def main(args):
    results = args.output
    results.mkdir(parents=True, exist_ok=True)
    with args.experiment.open("rb") as stream:
        protocol_digest = hashlib.file_digest(stream, "sha256").hexdigest()

    for spec in args.checkpoint:
        index, separator, source = spec.partition("=")
        if not separator:
            raise ValueError(f"Expected UPDATE=CHECKPOINT, got {spec}")
        requested = int(index)
        checkpoint = Path(source).expanduser().resolve(strict=True)
        if checkpoint_index(checkpoint) - args.parent_index < requested:
            raise ValueError(f"{checkpoint} predates requested expert update {requested}")

        inputs = results / "checkpoints" / f"requested_{requested:04d}"
        inputs.mkdir(parents=True, exist_ok=True)
        weights = inputs / checkpoint.name
        if weights.is_symlink() and weights.resolve(strict=True) != checkpoint:
            raise ValueError(f"Different weights already assigned to {inputs}")
        if not weights.is_symlink():
            weights.symlink_to(checkpoint)
        experiment = inputs / "experiment.json"
        if not experiment.exists():
            experiment.symlink_to(args.experiment)
        elif experiment.resolve(strict=True) != args.experiment:
            raise ValueError(f"Different scene and evaluator options already assigned to {inputs}")

        # Other queued evaluations are allowed to finish before admitting this job.
        while not gpu_ready(args.minimum_free_mib):
            time.sleep(20)
        entry = evaluate(args.runtime, results, args.product, requested, weights,
                         parent_index=args.parent_index)
        entry["experiment_sha256"] = protocol_digest
        write(results / args.product / f"requested_{requested:04d}" / "result.json", entry)
        print(json.dumps(entry), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("runtime", "output", "experiment"):
        parser.add_argument(f"--{field}", type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument("--product", choices=("cola", "nutella"), required=True)
    parser.add_argument("--parent-index", type=int, default=-1)
    parser.add_argument("--minimum-free-mib", type=int, default=14_000)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="UPDATE=CHECKPOINT")
    main(parser.parse_args())
