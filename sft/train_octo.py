"""Reproduce the 12,000-update Octo fine-tuning recipe."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from device import check_training_device
from release_view import read_view


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "components"))


def main(args):
    if not args.probe:
        check_training_device()
    from octo_statistics import record_completion, snapshot

    view = args.view
    work = args.output
    receipt = read_view(view, allow_partial=args.smoke or args.probe)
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
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True,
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
    record_completion(work, receipt, normalizer, budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("view", "output", "initialization"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    # A venv interpreter can be a symlink to a Python without the decoder packages.
    parser.add_argument("--input-python", type=lambda value: Path(value).expanduser().absolute(), required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
