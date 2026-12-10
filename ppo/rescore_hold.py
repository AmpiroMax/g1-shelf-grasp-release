"""Rescore a native reward audit at a different lift height on the recorded physics ticks."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def score(trace, fields, height_m):
    def column(name):
        return trace[:, :, fields.index(name)]

    lift = (column("active").astype(bool) & column("valid_grasp").astype(bool)
            & column("in_air").astype(bool) & (column("height") >= height_m))
    return longest_streak(lift)


def longest_streak(mask):
    """Longest continuous interval per rollout column."""
    streak = np.zeros(mask.shape[1], dtype=int)
    longest = np.zeros_like(streak)
    for present in mask:
        streak = np.where(present, streak + 1, 0)
        longest = np.maximum(longest, streak)
    return longest


def contact_diagnostics(trace, fields, height_m):
    """Compare clearance, contact count and confirmed grip on the same recorded ticks."""
    v = dict(zip(fields, trace.transpose(2, 0, 1), strict=True))
    clear = v["active"].astype(bool) & v["in_air"].astype(bool) & (v["height"] >= height_m)
    three = clear & v["thumb_touch"].astype(bool) & (v["n_contacts"] >= 3)
    confirmed = clear & v["valid_grasp"].astype(bool)
    result = {}
    for name, mask in (("clear", clear), ("clear_thumb_plus_two", three), ("clear_valid_grasp", confirmed)):
        ticks = longest_streak(mask)
        result[name] = {"ticks": int(mask.sum()), "attempts": int((ticks > 0).sum()),
                        "attempts_10_consecutive": int((ticks >= 10).sum())}
    return result


def rescore(directory, height_m, *, per_attempt=False, rewards=False):
    if not np.isfinite(height_m) or height_m <= 0:
        raise ValueError("Lift height must be finite and positive")
    result = json.loads((directory / "results.json").read_text())
    source = directory / "hold_trace.npz"
    if rewards or not source.exists():
        source = directory / "reward_trace.npz"
    with np.load(source) as tape:
        for key in ("checkpoint_sha256", "initial_sha256"):
            if key in tape and tape[key].item() != result[key]:
                raise ValueError(f"{source}: {key} differs from results.json")
        original_height = float(tape["original_height_m"]) if "original_height_m" in tape else 0.04
        trace = tape["trace"]
        fields = tape["fields"].tolist()
        if rewards:
            approach_new_minimum = bool(tape["approach_new_minimum"])
    rows = result["rows"]
    active = trace[:, :, fields.index("active")]
    np.testing.assert_array_equal(active.sum(axis=0), [row["steps"] for row in rows])
    if not np.all((active == 0) | (active == 1)) or np.any(np.diff(active, axis=0) > 0):
        raise ValueError(f"{source}: trial becomes active again after termination")
    # Reconstruct even sub-threshold streaks before using a trace for a new score.
    original = score(trace, fields, original_height)
    np.testing.assert_array_equal(original, [row["best_lift_ticks"] for row in rows])
    np.testing.assert_array_equal(original >= 10, [row["SRw"] for row in rows])
    np.testing.assert_array_equal(original > 0, [row["L"] for row in rows])
    best = score(trace, fields, height_m)
    summary = {"product": result["product"], "checkpoint_sha256": result["checkpoint_sha256"],
               "initial_sha256": result["initial_sha256"], "trials": len(rows),
               "height_m": height_m, "hold_ticks": 10, "L": int((best > 0).sum()),
               "SR": int((best >= 10).sum())}
    if rewards:
        summary["rewards"] = audit_rewards(trace, fields, best, height_m, approach_new_minimum)
        summary["grasp_contacts"] = contact_diagnostics(trace, fields, height_m)
    if per_attempt:
        summary["attempts"] = [
            {"pose": row["pose"], "rep": row["rep"], "tag": row["tag"], "R": row["R"], "G": row["G"],
             "L": int(ticks > 0), "SR": int(ticks >= 10), "best_lift_ticks": int(ticks)}
            for row, ticks in zip(rows, best, strict=True)
        ]
    return summary


def audit_rewards(trace, fields, best, height_m, approach_new_minimum):
    """Verify the physical reward sum and compare high-return episodes with held lifts."""
    v = dict(zip(fields, trace.transpose(2, 0, 1), strict=True))
    active = v["active"].astype(bool)
    terms = ("approach first contact wrap grasp lift stable settle careful freehold success "
             "drop push action time tip neighbor early thumb armshelf five horizontal lost").split()
    # Isaac zeros the main sum on invalid physics, then applies the grip penalty.
    expected = np.where(v["bad"].astype(bool), 0.0, sum(v[name] for name in terms)) + v["grip_penalty"]
    np.testing.assert_allclose(v["actual"][active], expected[active], rtol=1e-5, atol=1e-5,
                               equal_nan=False, err_msg="Recorded reward differs from the component sum")
    returns = np.where(active, v["actual"], 0).sum(axis=0, dtype=np.float64)
    if not np.isfinite(returns).all():
        raise ValueError("Nonfinite episode return in reward trace")
    top = np.argsort(-returns, kind="stable")[:10]

    # Rebuild the smallest fingertip-to-surface mean seen before each tick.
    distance = v["surface"]
    valid = active & np.isfinite(distance) & (distance >= 0)
    minimum = np.minimum.accumulate(np.where(valid, distance, np.inf), axis=0)
    revisits = valid[1:] & (distance[1:] >= minimum[:-1])
    revisit_rewards = v["approach"][1:][revisits]
    five = np.where(active, v["five"], 0.0)
    off_shelf = v["in_air"].astype(bool) & (v["height"] >= height_m)
    return {
        "approach_new_minimum": approach_new_minimum,
        "positive_approach_ticks_without_new_minimum": int((revisit_rewards > 0).sum()),
        "approach_reward_from_revisits": float(revisit_rewards.clip(min=0).sum(dtype=np.float64)),
        "median_approach_return": float(np.median(np.where(active, v["approach"], 0).sum(axis=0))),
        "top_by_total_reward": {"n": len(top), "held_10": int((best[top] >= 10).sum()),
                                "no_qualified_lift": int((best[top] == 0).sum())},
        "five_finger_reward": {"sum": float(five.sum(dtype=np.float64)),
                               "sum_without_shelf_clearance_or_height": float(five[~off_shelf].sum(dtype=np.float64))},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, nargs="+")
    parser.add_argument("--height-m", type=float, default=0.02)
    parser.add_argument("--per-attempt", action="store_true", help="Include the score and longest hold for each start.")
    parser.add_argument("--rewards", action="store_true", help="Audit reward components, repeat approaches and top-return trials.")
    args = parser.parse_args()
    names = Counter(folder.name for folder in args.audit)
    results = {}
    for folder in args.audit:
        key = folder.name if names[folder.name] == 1 else str(folder.resolve())
        results[key] = rescore(folder, args.height_m, per_attempt=args.per_attempt, rewards=args.rewards)
    print(json.dumps(results, indent=2))
