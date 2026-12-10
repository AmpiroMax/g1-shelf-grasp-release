"""Evaluate saved PPO checkpoints against the historical fixed 55-start protocol."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


BOHR_GPU1 = "GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2)
        name = Path(stream.name)
    name.replace(path)


def counts(values):
    return {
        key: sum(int(row[key]) for row in values)
        for key in ("R", "G", "L", "hold10", "clean_hold10", "neighbor_violation")
    }


def gpu_ready(minimum_mib):
    device = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not device or "," in device:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one physical GPU")
    if socket.gethostname().split(".")[0].lower() in {"bohr", "borh22"} and device != BOHR_GPU1:
        raise RuntimeError("Expected the UUID of physical GPU 1 on Bohr")
    query = subprocess.run(
        ["nvidia-smi", "-i", device, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, timeout=15,
    )
    return query.returncode == 0 and int(query.stdout.strip()) >= minimum_mib


def checkpoint_index(path):
    return int(path.stem.removeprefix("model_"))


def evaluate(runtime, root, sku, requested, checkpoint, *, parent_index=-1):
    out = root / sku / f"requested_{requested:04d}"
    result = out / "result.json"
    if result.is_file():
        return read(result)
    out.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="eval_", dir=out))
    env = dict(os.environ, PHYSICS_RECEIPT=str(attempt / "physics.json"))
    command = [
        sys.executable, "-Bu", str(runtime / "evaluate_final_no_grad.py"), "--headless",
        "--device", "cuda:0", "--object", sku, "--checkpoint", str(checkpoint),
        "--out", str(attempt),
    ]
    with (attempt / "eval.log").open("w") as log:
        subprocess.run(command, cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    protocol = read(attempt / "protocol.json")
    poses = sorted(attempt.glob("pose*.json"))
    if protocol["weights_sha256"] != digest or len(poses) != 11:
        raise RuntimeError(f"Incomplete or mismatched evaluation: {attempt}")
    rows = []
    for pose, path in enumerate(poses, 1):
        value = read(path)
        if value["pose_i"] != pose or value["checkpoint_sha256"] != digest or len(value["rows"]) != 5:
            raise RuntimeError(f"Incomplete or mismatched pose: {path}")
        rows.extend(value["rows"])
    entry = {
        "product": sku,
        "requested_updates": requested,
        "actual_updates": checkpoint_index(checkpoint) - parent_index,
        "checkpoint_index": checkpoint_index(checkpoint),
        "parent_index": parent_index,
        "checkpoint_sha256": digest,
        "checkpoint": str(checkpoint),
        "evaluation": str(attempt),
        "counts": counts(rows),
        "trials": len(rows),
    }
    write(result, entry)
    return entry


def main(args):
    root = args.runtime.resolve().parent
    work = root / "milestone_evaluations"
    work.mkdir(exist_ok=True)
    waiting = {(sku, requested) for sku in args.products for requested in args.updates}
    while waiting:
        for sku, requested in sorted(waiting):
            cached = work / sku / f"requested_{requested:04d}" / "result.json"
            if cached.exists():
                waiting.remove((sku, requested))
                continue
            runs = sorted((args.runtime / "logs").glob(f"*_C1_{sku}_full_reward_2000"))
            if len(runs) > 1:
                raise RuntimeError(f"Multiple full runs for {sku}: {runs}")
            status_path = root / "results" / sku / "status.json"
            status = read(status_path) if status_path.exists() else {}
            if args.defer_while_training and status.get("stage") in {"training", "evaluating"}:
                continue
            existing = sorted(runs[0].glob("model_*.pt"), key=checkpoint_index) if runs else []
            if not existing:
                continue
            candidates = [ckpt for ckpt in existing if checkpoint_index(ckpt) + 1 >= requested]
            if not candidates or not gpu_ready(args.minimum_free_mib):
                continue
            checkpoint = candidates[0]
            # The runner writes checkpoints directly. Wait for a stable file before loading.
            size = checkpoint.stat().st_size
            time.sleep(2)
            if size == 0 or checkpoint.stat().st_size != size:
                continue
            print(json.dumps(evaluate(args.runtime, work, sku, requested, checkpoint)), flush=True)
            waiting.remove((sku, requested))
        if waiting:
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--products", nargs="+", required=True)
    parser.add_argument("--updates", nargs="+", type=int, default=[500, 1000, 1500])
    parser.add_argument("--minimum-free-mib", type=int, default=12000)
    parser.add_argument("--defer-while-training", action="store_true")
    main(parser.parse_args())
