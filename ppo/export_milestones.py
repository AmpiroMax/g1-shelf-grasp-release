"""Verify completed three-neighbor evaluations and export their per-pose counts."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from evaluate_milestones import checkpoint_index, counts, read


METRICS = ("R", "G", "L", "hold10", "clean_hold10", "neighbor_violation")
PRODUCTS = {"cola", "nutella", "barilla", "milk", "havregryn", "oreo"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_physics(path, width):
    physics = read(path)
    movable = {"target", "neighbor_0", "neighbor_1", "neighbor_2"}
    if set(physics) != movable | {"robot", "shelf"}:
        raise ValueError(f"Expected a target and three neighbors in {path}")
    for entity, state in physics.items():
        if state["count"] != width or any(state[f"friction_{end}"] != 3.0 for end in ("min", "max")):
            raise ValueError(f"Unexpected friction or environment count for {entity} in {path}")
        if entity in movable and any(
            not math.isclose(state[f"mass_{end}"], 0.2, rel_tol=1e-6) for end in ("min", "max")
        ):
            raise ValueError(f"Unexpected mass for {entity} in {path}")


def export(product, result_path, *, final=False):
    result = read(result_path)
    evaluation = result_path.parent / "evaluation" if final else Path(result["evaluation"])
    protocol = read(evaluation / "protocol.json")
    if final:
        checkpoint = Path(protocol["checkpoint"])
        digest = protocol["weights_sha256"]
        parent = -1
        requested = actual = checkpoint_index(checkpoint) - parent
        trials = result["n"]
        if protocol != result["protocol"]:
            raise ValueError(f"Final summary protocol differs from its evaluation in {result_path}")
    else:
        if result["product"] != product:
            raise ValueError(f"Unexpected product in {result_path}")
        checkpoint = Path(result["checkpoint"])
        digest = result["checkpoint_sha256"]
        parent = result.get("parent_index", -1)
        requested, actual, trials = (result[key] for key in ("requested_updates", "actual_updates", "trials"))
    index = checkpoint_index(checkpoint)
    if actual != index - parent or actual < requested:
        raise ValueError(f"Unexpected checkpoint index in {result_path}")
    if digest != protocol["weights_sha256"] or digest != sha256(checkpoint):
        raise ValueError(f"Checkpoint checksum mismatch in {result_path}")
    width = protocol["width"]
    poses = protocol["poses"]
    if width != 5 or len(poses) != 11 or trials != width * len(poses) or protocol["max_steps"] != 400:
        raise ValueError(f"Unexpected evaluation grid in {result_path}")
    verify_physics(evaluation / "physics.json", width)

    rows = []
    per_pose = []
    for i, pose in enumerate(poses, 1):
        record = read(evaluation / f"pose{i:02}.json")
        if [record[key] for key in ("pose_i", "yaw", "dx", "dy")] != pose or pose[0] != i:
            raise ValueError(f"Unexpected pose {i} in {evaluation}")
        if record["layout"] != protocol["settled_sha256"] or record["checkpoint_sha256"] != digest:
            raise ValueError(f"Inconsistent layout or weights at pose {i} in {evaluation}")
        if record["trace_sha256"] != sha256(evaluation / record["trace"]):
            raise ValueError(f"Corrupt trace at pose {i} in {evaluation}")
        attempts = record["rows"]
        if [row["rep"] for row in attempts] != list(range(1, width + 1)):
            raise ValueError(f"Incomplete pose {i} in {evaluation}")
        for row in attempts:
            if any(row[key] not in (0, 1) for key in METRICS) or not (
                0 <= row["longest"] <= row["steps"] <= protocol["max_steps"]
                and row["hold10"] == (row["longest"] >= 10)
                and row["clean_hold10"] == (row["hold10"] and not row["neighbor_violation"])
            ):
                raise ValueError(f"Inconsistent metrics at pose {i} in {evaluation}")
        rows.extend(attempts)
        per_pose.append(dict(pose=i, counts=counts(attempts), trace_sha256=record["trace_sha256"]))
    totals = counts(rows)
    if totals != result["counts"]:
        raise ValueError(f"Counts in {result_path} differ from per-pose records")
    return {
        "product": product,
        "requested_updates": requested,
        "actual_updates": actual,
        "checkpoint_index": index,
        "parent_index": parent,
        "checkpoint_sha256": digest,
        "trials": trials,
        "counts": totals,
        "protocol": {key: value for key, value in protocol.items() if key not in {"checkpoint", "weights_sha256"}},
        "per_pose": per_pose,
    }


def main(args):
    entries = []
    for product, directory in args.milestones:
        directory = Path(directory)
        paths = sorted(directory.glob("requested_*/result.json"))
        if product not in PRODUCTS or not paths:
            raise ValueError(f"Expected completed milestones for {product} in {directory}")
        entries.extend(export(product, path) for path in paths)
    for product, path in args.final:
        if product not in PRODUCTS:
            raise ValueError(f"Unknown product {product}")
        entries.append(export(product, Path(path), final=True))
    if not entries:
        raise ValueError("Pass at least one milestone directory or final summary")
    entries.sort(key=lambda entry: (entry["product"], entry["actual_updates"]))
    print(json.dumps(entries, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--milestones", nargs=2, action="append", default=[], metavar=("PRODUCT", "DIRECTORY"))
    parser.add_argument("--final", nargs=2, action="append", default=[], metavar=("PRODUCT", "RESULT"))
    main(parser.parse_args())
