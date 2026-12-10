"""Score checkpoints from the live Oreo queue or its Barilla parent recovery."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile


def load_queue(root):
    spec = importlib.util.spec_from_file_location("live_oreo_queue", root / "run_oreo_approach_fix.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    return queue


def main(root, pid, *, parent_only=False):
    queue = load_queue(root)
    if parent_only:
        checkpoints = {500: ("barilla_recovery_500", "logs/scene437/*_barilla_rebuilt_to_1000",
                             queue.BARILLA_RUN, "barilla")}
    else:
        checkpoints = {
            index: (f"oreo_milestone_{index}", f"runtime/logs/scene437/*_oreo_approach_fix_{phase}",
                    queue.OREO_STRICT_RUN, "oreo")
            for index, phase in ((1500, "soft"), (2000, "strict"))
        }
    while checkpoints:
        for index, (label, run_glob, recipe, product) in list(checkpoints.items()):
            result = root / label / "results.json"
            if result.is_file():
                del checkpoints[index]
                continue
            matches = list(root.glob(f"{run_glob}/model_{index}.pt"))
            if not matches:
                continue
            (checkpoint,) = matches
            size = checkpoint.stat().st_size
            time.sleep(2)
            if not size or checkpoint.stat().st_size != size or not zipfile.is_zipfile(checkpoint):
                continue
            scores = queue.evaluate(label, checkpoint, recipe, product)
            receipt = json.loads(result.read_text())
            print(json.dumps({"product": product, "checkpoint_index": index,
                              "checkpoint_sha256": receipt["checkpoint_sha256"],
                              "counts": scores, "trials": 55}), flush=True)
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
    parser.add_argument("--parent-only", action="store_true", help="Score recovery index 500 on Barilla.")
    args = parser.parse_args()
    unitree = Path(os.environ.get("UNITREE_SIM_ROOT", Path.home() / "unitree_sim_isaaclab")).expanduser()
    if not (unitree / "tasks/common_config/__init__.py").is_file():
        parser.error("Set UNITREE_SIM_ROOT to the Unitree checkout used by the archive evaluator")
    main(args.root.resolve(), args.pid, parent_only=args.parent_only)
