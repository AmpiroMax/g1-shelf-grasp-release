"""Reproduce the 12,000-update Octo fine-tuning recipe."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "components"))


def main(args):
    from octo_statistics import snapshot

    view = args.view
    work = args.output
    receipt = json.loads((view / "queue_data.json").read_text())
    if receipt["camera"] != "right_wrist_ccw90_letterbox_v1":
        raise ValueError("The training view uses a different wrist camera transform")
    expected = {"crowded": 3000, "loose": 3000, "single": 3000, "crowded_single": 6000, "mix": 9000}
    if not args.smoke and not args.probe and receipt["episodes"] != expected[receipt["layout"]]:
        raise ValueError("The chosen training view is incomplete")
    work.mkdir(parents=True, exist_ok=True)
    runtime = work / "runtime"
    runtime.mkdir(exist_ok=True)
    for name in ("g1_init_params.npz", "g1_reference_batch.npz", "g1_readout_cpu.npy"):
        source = args.initialization / name
        if not source.is_file():
            raise FileNotFoundError(source)
        link = runtime / name
        if link.is_symlink() and link.resolve() != source:
            raise ValueError(f"Different initialization from existing runtime: {link}")
        if not link.exists():
            link.symlink_to(source)
    code = ROOT / "octo"
    for path in code.glob("*.py"):
        shutil.copyfile(path, runtime / path.name)
    references = ("g1_model_config.json", "g1_accelerator_cpu.json")
    supplied = [name for name in references if (args.initialization / name).is_file()]
    if supplied and tuple(supplied) != references:
        raise ValueError("Supply both matching Octo reference JSON files")
    reference_dir = args.initialization if supplied else code
    for name in references:
        shutil.copyfile(reference_dir / name, runtime / name)
    shutil.copyfile(ROOT / "components/octo_input.py", runtime / "octo_matched_input.py")
    normalizer = snapshot(work, view)
    (work / "normalizer_receipt.json").write_text(json.dumps(normalizer))
    (work / "data_view.json").write_text(json.dumps({"root": str(view), "data": receipt}))
    matching = {"branches": {"dense": list(range(receipt["episodes"]))}, "frames": {"dense": receipt["frames"]}}
    (work / "matching.json").write_text(json.dumps(matching))
    subprocess.run(
        [str(args.input_python), str(runtime / "octo_matched_input.py"), str(work), "dense", str(runtime), "--probe"],
        check=True,
    )
    if args.probe:
        return
    env = dict(os.environ, OCTO_INPUT_PYTHON=str(args.input_python), JAX_PLATFORMS="cuda",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", TOKENIZERS_PARALLELISM="false")
    subprocess.run([sys.executable, "-Bu", str(runtime / "octo_accelerator_check.py"), "gpu"], env=env, check=True)
    budget = 1 if args.smoke else 12_000
    subprocess.run(
        [sys.executable, "-Bu", str(runtime / "octo_matched_train.py"), str(work), "dense", "--steps", str(budget)],
        env=env, check=True,
    )
    final = work / "octo_weights/dense"
    if json.loads((final / "complete.json").read_text())["steps"] != budget:
        raise RuntimeError(f"Incomplete Octo checkpoint: {final}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("view", "output", "initialization", "input-python"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
