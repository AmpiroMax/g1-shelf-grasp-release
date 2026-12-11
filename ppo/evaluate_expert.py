"""Evaluate one published expert on its recorded scene and eleven-pose grid."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

from native_runner import ROOT, read, run_logged, verified_score, with_runtime_paths, write
from run_recorded import check_gpu

PROFILES = ROOT / "evaluation_profiles"


def main(args):
    record = read(PROFILES / "weights.json")[args.product]
    checkpoint = args.checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != record["sha256"]:
        raise ValueError("The checkpoint differs from the selected expert in weights.json")
    env = with_runtime_paths()
    profile = PROFILES / args.product
    assets = Path(env["RBM_ROOT"]).expanduser().resolve()
    scene = read(profile / "scene.json")
    for item in [scene["target"], *scene["neighbors"]]:
        relative = item["usd"].removeprefix("${RBM_ROOT}/")
        if relative == item["usd"]:
            raise ValueError("Expected a relative asset path")
        item["usd"] = str((assets / relative).resolve(strict=True))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "scene.json", scene)
    shutil.copyfile(profile / "pose.json", out / "pose.json")
    exp = read(profile / "experiment.json")
    exp.update(scene_manifest=str(out / "scene.json"), start_pose=str(out / "pose.json"))
    write(out / "experiment.json", exp)
    local_weights = out / checkpoint.name
    local_weights.symlink_to(checkpoint)
    native = record["protocol"] == "native"
    evaluator = ROOT / ("native/evaluation/score_grid.py" if native else "runtime/evaluate_final_no_grad.py")
    command = [sys.executable, "-Bu", str(evaluator), "--headless", "--device", "cuda:0",
               "--object", args.product, "--checkpoint", str(local_weights), "--out", str(out)]
    env["PHYSICS_RECEIPT"] = str(out / "physics.json")
    write(out / "launch.json", dict(command=command, checkpoint_sha256=checksum, protocol=record["protocol"]))
    if args.prepare_only:
        print(json.dumps(dict(output=str(out), command=command), indent=2))
        return
    check_gpu()
    run_logged(command, out / "eval.log", env)
    if native:
        from rescore_hold import rescore
        verified_score(checkpoint, out / "results.json", args.product)
        result = rescore(out, 0.02, per_attempt=True)
        counts = {k: sum(row[k] for row in result["attempts"]) for k in ("R", "G", "L", "SR")}
        rows = result["attempts"]
        write(out / "summary_2cm.json", result)
    else:
        rows = []
        for i in range(1, 12):
            data = read(out / f"pose{i:02}.json")
            if data["checkpoint_sha256"] != checksum or data["pose_i"] != i or len(data["rows"]) != 5:
                raise ValueError(f"Incomplete or mismatched pose {i}")
            rows.extend(dict(r, pose=i) for r in data["rows"])
        counts = {k: sum(row[k] for row in rows) for k in ("R", "G", "L")}
        counts["SR"] = sum(row["hold10"] for row in rows)
    if len(rows) != 55:
        raise ValueError("Expected 55 evaluated attempts")
    summary = dict(product=args.product, checkpoint_sha256=checksum, protocol=record["protocol"],
                   height_m=0.02, hold_ticks=10, trials=55, counts=counts)
    write(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", required=True, choices=read(PROFILES / "weights.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results")
    parser.add_argument("--prepare-only", action="store_true", help="Check inputs and write the command without Isaac or CUDA")
    main(parser.parse_args())
