"""Rescore a native reward audit at a different lift height on the recorded physics ticks."""

import argparse
import json
from pathlib import Path

import numpy as np


def score(trace, fields, height_m):
    def column(name):
        return trace[:, :, fields.index(name)]

    lift = (column("active").astype(bool) & column("valid_grasp").astype(bool)
            & column("in_air").astype(bool) & (column("height") >= height_m))
    streak = np.zeros(lift.shape[1], dtype=int)
    longest = np.zeros_like(streak)
    for lifted in lift:
        streak = np.where(lifted, streak + 1, 0)
        longest = np.maximum(longest, streak)
    return longest


def rescore(directory, height_m):
    if not np.isfinite(height_m) or height_m <= 0:
        raise ValueError("Lift height must be finite and positive")
    result = json.loads((directory / "results.json").read_text())
    source = directory / "hold_trace.npz"
    if not source.exists():
        source = directory / "reward_trace.npz"
    with np.load(source) as tape:
        for key in ("checkpoint_sha256", "initial_sha256"):
            if key in tape and tape[key].item() != result[key]:
                raise ValueError(f"{source}: {key} differs from results.json")
        original_height = float(tape["original_height_m"]) if "original_height_m" in tape else 0.04
        trace = tape["trace"]
        fields = tape["fields"].tolist()
    rows = result["rows"]
    # Reconstruct even sub-threshold streaks before using a trace for a new score.
    original = score(trace, fields, original_height)
    np.testing.assert_array_equal(original, [row["best_lift_ticks"] for row in rows])
    np.testing.assert_array_equal(original >= 10, [row["SRw"] for row in rows])
    np.testing.assert_array_equal(original > 0, [row["L"] for row in rows])
    best = score(trace, fields, height_m)
    return {"product": result["product"], "checkpoint_sha256": result["checkpoint_sha256"],
            "initial_sha256": result["initial_sha256"], "trials": len(rows),
            "height_m": height_m, "hold_ticks": 10, "L": int((best > 0).sum()),
            "SR": int((best >= 10).sum())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, nargs="+")
    parser.add_argument("--height-m", type=float, default=0.02)
    args = parser.parse_args()
    print(json.dumps({folder.name: rescore(folder, args.height_m) for folder in args.audit}, indent=2))
