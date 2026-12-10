"""Use the live two-phase Oreo queue to score saved indices 1500 and 2000."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time


def load_queue(root):
    spec = importlib.util.spec_from_file_location("live_oreo_queue", root / "run_oreo_approach_fix.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    return queue


def main(root, pid):
    queue = load_queue(root)
    checkpoints = {1500: "soft", 2000: "strict"}
    while checkpoints:
        for index, phase in list(checkpoints.items()):
            label = f"oreo_milestone_{index}"
            result = root / label / "results.json"
            if result.is_file():
                del checkpoints[index]
                continue
            matches = list(
                (root / "runtime/logs/scene437").glob(f"*_oreo_approach_fix_{phase}/model_{index}.pt")
            )
            if not matches:
                continue
            (checkpoint,) = matches
            size = checkpoint.stat().st_size
            time.sleep(2)
            if not size or checkpoint.stat().st_size != size:
                continue
            scores = queue.evaluate(label, checkpoint, queue.OREO_STRICT_RUN, "oreo")
            print(json.dumps({"checkpoint_index": index, "counts": scores, "trials": 55}), flush=True)
            del checkpoints[index]
        if not checkpoints:
            return
        process = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True)
        if not process.stdout.strip() or process.stdout.strip().startswith("Z"):
            status = json.loads((root / "status.json").read_text())
            print(json.dumps({"queue_stopped": status["stage"], "missing_indices": list(checkpoints)}), flush=True)
            return
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pid", type=int)
    args = parser.parse_args()
    main(args.root.resolve(), args.pid)
