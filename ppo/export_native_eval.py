"""Export a native PPO transfer evaluation at the training and paper height thresholds."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from native_runner import RECIPES, read, verified_score
from native.training.train_cfg import make_train_cfg
from rescore_hold import rescore


def optimizer_step(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if path.stem != f"model_{checkpoint['iter']}":
        raise ValueError(f"Checkpoint filename and saved iteration differ: {path}")
    steps = {int(state["step"]) for state in checkpoint["optimizer_state_dict"]["state"].values()}
    if len(steps) != 1:
        raise ValueError(f"Expected one common optimizer step in {path}")
    return steps.pop()


def overrides(config):
    return dict(term.split("=", 1) for term in config["env_overrides"])


def export(run, evaluation):
    status = read(run / "status.json")
    product = status["product"]
    result = read(evaluation / "results.json")
    checkpoint = (evaluation / Path(result["checkpoint"]).name).resolve(strict=True)
    phase_dir = checkpoint.relative_to(run).parts[0]
    if phase_dir not in (product + "_soft", product + "_strict"):
        raise ValueError(f"{checkpoint} does not belong to a phase of {product}")
    scores = verified_score(checkpoint, evaluation / "results.json", product)
    if [(r["pose"], r["rep"]) for r in result["rows"]] != [
        (pose, rep) for pose in range(1, 12) for rep in range(1, 6)
    ]:
        raise ValueError(f"Trial order differs from trace columns: {evaluation}")
    with (evaluation / "initial.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != result["initial_sha256"]:
            raise ValueError(f"Initial states differ from the evaluation record: {evaluation}")

    source = read(checkpoint.parent / "experiment.json")
    experiment = read(evaluation / "experiment.json")
    settings = overrides(experiment)
    profile = product + ("_strict" if int(settings.get("require_opposition", 0)) else "_soft")
    reference = read(RECIPES / profile / "experiment.json")
    ignore = {"approach_new_minimum", "curr_anchor"}
    if (experiment["preset"] != reference["preset"] or
            {k: v for k, v in settings.items() if k not in ignore} !=
            {k: v for k, v in overrides(reference).items() if k not in ignore}):
        raise ValueError(f"Evaluation settings differ from {profile}")

    parent = Path(status["parent"])
    with parent.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != status["baseline"]["barilla"]["checkpoint_sha256"]:
        raise ValueError(f"Parent differs from its evaluated weights: {parent}")
    algorithm = make_train_cfg(SimpleNamespace(object=product))["algorithm"]
    for phase in {product + "_soft", phase_dir}:
        with (run / phase / "train.log").open() as stream:
            command = json.loads(stream.readline())
        for option, value in zip(command, command[1:]):
            if option == "--ppo":
                key, raw = value.split("=", 1)
                if key in ("num_learning_epochs", "num_mini_batches") and int(raw) != algorithm[key]:
                    raise ValueError(f"Changed PPO budget in {phase}; check the optimizer history")
    step = optimizer_step(checkpoint)
    updates, remainder = divmod(step - optimizer_step(parent),
                                algorithm["num_learning_epochs"] * algorithm["num_mini_batches"])
    if updates < 1 or remainder:
        raise ValueError(f"Optimizer steps are inconsistent with the parent: {checkpoint}")
    alternate = rescore(evaluation, 0.02, per_attempt=True)
    return dict(product=product, phase=phase_dir.removeprefix(product + "_"), evaluation_profile=profile,
                approach_mode="record" if int(overrides(source).get("approach_new_minimum", 0)) else "step_delta",
                parent_checkpoint_sha256=digest, checkpoint_index=int(checkpoint.stem.removeprefix("model_")),
                optimizer_step=step, own_updates=updates, **scores, layout_sha256=result["layout_sha256"],
                initial_sha256=result["initial_sha256"], attempts=result["rows"],
                counts_2cm={"L": alternate["L"], "SR": alternate["SR"]}, attempts_2cm=alternate["attempts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.run.resolve(), args.evaluation.resolve()), ensure_ascii=False))
