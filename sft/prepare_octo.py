"""Adapt a local Octo checkpoint to G1 and record an accelerator parity reference."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import numpy as np
    from flax.traverse_util import flatten_dict
    from PIL import Image

    from octo.model.components.tokenizers import LowdimObsTokenizer
    from octo.model.octo_model import OctoModel
    from octo.utils.spec import ModuleSpec
    from octo.utils.train_utils import merge_params

    model = OctoModel.load_pretrained(str(args.base))
    config = deepcopy(model.config)
    tokenizers = config["model"]["observation_tokenizers"]
    tokenizers["left"] = deepcopy(tokenizers["wrist"])
    tokenizers["left"]["kwargs"].update(obs_stack_keys=["image_left"], task_stack_keys=["image_left"])
    tokenizers["proprio"] = ModuleSpec.create(LowdimObsTokenizer, n_bins=256, bin_type="normal",
                                             low=-2.0, high=2.0, obs_keys=["proprio"])
    config["model"]["heads"]["action"]["kwargs"]["action_dim"] = 13

    cameras = (("image_primary", "img_head", 256), ("image_wrist", "img_wrist_right", 128),
               ("image_left", "img_wrist_left", 128))
    if args.episode is None:
        # A fixed fixture exercises the initialized model across JAX environments.
        instruction = "Pick up the cola can from the shelf."
        observations = {key: np.zeros((1, 2, size, size, 3), dtype=np.uint8) for key, _, size in cameras}
        observations["proprio"] = np.zeros((1, 2, 22), dtype=np.float32)
        actions = np.zeros((1, 2, 4, 13), dtype=np.float32)
    else:
        stats = json.loads(args.stats.read_text())

        def normalize(values, key):
            mean = np.array(stats[key]["mean"])
            std = np.maximum(np.array(stats[key]["std"]), 1e-6)
            return ((values - mean) / std).astype("float32")

        observations = {}
        with np.load(args.episode) as episode:
            instruction = json.loads(str(episode["meta"]))["instruction"]
            state, action = episode["state"], episode["action"]
            if state.shape[1:] != (22,) or action.shape[1:] != (13,):
                raise ValueError("The reference needs 22 state channels and 13 action channels")
            if len(state) < 2 or len(action) < 5 or any(len(episode[raw]) < 2 for _, raw, _ in cameras):
                raise ValueError("The reference needs two observations and five actions")
            for key, raw, size in cameras:
                observations[key] = np.stack([
                    np.asarray(Image.fromarray(frame).resize((size, size), Image.Resampling.BILINEAR))
                    for frame in episode[raw][:2]
                ])[None]
            observations["proprio"] = normalize(state[:2], "observation.state")[None]
            actions = normalize(np.stack([action[i:i + 4] for i in range(2)])[None], "action")

    task = model.create_tasks(texts=[instruction])
    task["image_left"] = np.zeros((1, 128, 128, 3), dtype=np.uint8)
    task["pad_mask_dict"]["image_left"] = np.zeros((1,), dtype=bool)
    observations["pad_mask_dict"] = {key: np.ones((1, 2), bool) for key in observations}
    observations["timestep_pad_mask"] = np.ones((1, 2), bool)
    reference = {"observation": observations, "task": task}

    key = jax.random.PRNGKey(42)
    adapted = OctoModel.from_config(config, reference, model.text_processor, rng=key)
    target, old = map(flatten_dict, (adapted.params, model.params))
    copied = sum(parameter.size for path, parameter in target.items() if path in old and old[path].shape == parameter.shape)
    adapted = adapted.replace(params=merge_params(adapted.params, model.params))
    predicted = np.asarray(adapted.sample_actions(observations, task, rng=key))
    if predicted.shape != (1, 4, 13) or not np.isfinite(predicted).all():
        raise RuntimeError("Unexpected adaptation output")

    def pack(tree):
        return {"/".join(keys): np.asarray(value) for keys, value in flatten_dict(tree).items()}

    summary = {"reference": "recorded" if args.episode else "synthetic", "instruction": instruction,
               "state_shape": list(observations["proprio"].shape),
               "output_shape": list(predicted.shape), "pretrained_values": copied,
               "total_values": sum(parameter.size for parameter in target.values())}
    parity = Path(__file__).resolve().parent / "octo/octo_accelerator_check.py"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".octo-", dir=args.output.parent) as stage:
        prepared = Path(stage) / "weights"
        prepared.mkdir()
        np.savez(prepared / "g1_init_params.npz", **pack(adapted.params))
        np.savez(prepared / "g1_reference_batch.npz", **pack(dict(reference, action=actions)))
        (prepared / "g1_model_config.json").write_text(json.dumps(config))
        subprocess.run([sys.executable, "-Bu", str(parity), "cpu", "--root", str(prepared)], check=True)
        (prepared / "interface.json").write_text(json.dumps(summary, indent=2) + "\n")
        prepared.rename(args.output)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "episode", "stats", "output"):
        parser.add_argument(f"--{arg}", type=lambda value: Path(value).expanduser().resolve(),
                            required=arg in {"base", "output"})
    args = parser.parse_args()
    if (args.episode is None) != (args.stats is None):
        parser.error("Pass --episode and --stats together")
    main(args)
