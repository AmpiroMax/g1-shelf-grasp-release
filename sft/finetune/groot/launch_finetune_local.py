#!/usr/bin/env python3
"""gr00t/experiment/launch_finetune.py с локальным бэкбоном (без изменений репозитория Isaac-GR00T).

Штатный launch_finetune.py жёстко ставит model_name = "nvidia/Cosmos-Reason2-2B" (закрытая модель). Как и в
vla/groot_server.py (~/vla/models/GR00T-N1.7-3B-qwencfg), архитектура и токенизатор берутся из локального
Qwen3-VL-2B-Instruct (GROOT_QWEN_PATH), веса бэкбона -- из чекпоинта GR00T. Остальное -- 1:1 со штатным скриптом,
аргументы те же (FinetuneConfig, tyro):

    G1_FT_MAP=vla/finetune/maps/g1_right_7f.json HF_HUB_OFFLINE=1 \\
    LD_LIBRARY_PATH=~/miniconda3/envs/ffmpeg_libs/lib CUDA_VISIBLE_DEVICES=0 \\
    ~/vla/Isaac-GR00T/.venv/bin/python vla/finetune/groot/launch_finetune_local.py \\
        --base-model-path ~/vla/models/GR00T-N1.7-3B-qwencfg --dataset-path ~/vla_data/groot/g1_cola_pick_7f \\
        --embodiment-tag NEW_EMBODIMENT --modality-config-path vla/finetune/groot/g1_ft_modality.py \\
        --output-dir ~/vla_runs/groot_g1_cola_7f/run --max-steps 200 --save-steps 200 --global-batch-size 32
Экономия памяти (общий GPU, обучение <= 25 ГБ), переменные окружения:
  GROOT_LOAD_BF16=1   замороженный бэкбон Qwen3-VL в bf16 (как на инференсе), а не fp32: -4 ГБ;
  GROOT_OPTIM=adafactor   оптимизатор HF Adafactor вместо AdamW: без моментов Adam (-10 ГБ на 1.3 млрд
                      обучаемых параметров DiT + self-attention + проекторов);
  GROOT_GRAD_CKPT=1   gradient checkpointing.
"""
import json
import os
import sys
from pathlib import Path

import tyro

GROOT_ROOT = Path(os.environ.get("GROOT_ROOT", Path.home() / "vla/Isaac-GR00T"))
sys.path.insert(0, str(GROOT_ROOT))

from gr00t.configs.base_config import get_default_config  # noqa: E402
from gr00t.configs.finetune_config import FinetuneConfig  # noqa: E402
from gr00t.experiment.experiment import run  # noqa: E402

QWEN = os.environ.get("GROOT_QWEN_PATH", str(Path.home() / "vla/models/Qwen/Qwen3-VL-2B-Instruct"))


def load_modality_config(path: str):
    import importlib
    p = Path(path)
    if not (p.exists() and p.suffix == ".py"):
        raise FileNotFoundError(path)
    sys.path.append(str(p.parent))
    importlib.import_module(p.stem)
    print(f"Loaded modality config: {p}")


if __name__ == "__main__":
    os.environ.setdefault("LOGURU_LEVEL", "INFO")
    ft = tyro.cli(FinetuneConfig, description=__doc__)
    from gr00t.data.embodiment_tags import EmbodimentTag

    ft.embodiment_tag = EmbodimentTag.resolve(ft.embodiment_tag)
    if ft.modality_config_path is not None:
        load_modality_config(ft.modality_config_path)
    dataset_paths = [p for p in ft.dataset_path.split(os.pathsep) if p]
    config = get_default_config().load_dict({"data": {"download_cache": False, "datasets": [
        {"dataset_paths": dataset_paths, "mix_ratio": 1.0, "embodiment_tag": ft.embodiment_tag.value}]}})
    config.load_config_path = None

    m = config.model
    m.tune_llm, m.tune_visual = ft.tune_llm, ft.tune_visual
    m.tune_projector, m.tune_diffusion_model = ft.tune_projector, ft.tune_diffusion_model
    m.state_dropout_prob = ft.state_dropout_prob
    m.random_rotation_angle = ft.random_rotation_angle
    m.color_jitter_params = ft.color_jitter_params
    m.use_percentiles = ft.use_percentiles
    if (ft.shortest_image_edge is None) != (ft.crop_fraction is None):
        raise ValueError("shortest_image_edge and crop_fraction must be set together")
    if ft.shortest_image_edge is not None:
        m.shortest_image_edge, m.crop_fraction = ft.shortest_image_edge, ft.crop_fraction
        m.image_crop_size = m.image_target_size = None
    m.extra_augmentation_config = json.loads(ft.extra_augmentation_config) if ft.extra_augmentation_config else None
    m.load_bf16 = os.environ.get("GROOT_LOAD_BF16") == "1"
    m.reproject_vision = False
    m.model_name = QWEN                      # <-- единственное отличие от штатного launch_finetune.py
    m.backbone_trainable_params_fp32 = True
    m.use_relative_action = True

    t = config.training
    t.experiment_name = ft.experiment_name
    t.start_from_checkpoint = ft.base_model_path
    t.optim = os.environ.get("GROOT_OPTIM", "adamw_torch")
    t.global_batch_size = ft.global_batch_size
    t.dataloader_num_workers = ft.dataloader_num_workers
    t.learning_rate = ft.learning_rate
    t.gradient_accumulation_steps = ft.gradient_accumulation_steps
    t.output_dir = ft.output_dir
    t.save_steps = ft.save_steps
    t.save_total_limit = ft.save_total_limit
    t.num_gpus = ft.num_gpus
    t.use_wandb = ft.use_wandb
    t.max_steps = ft.max_steps
    t.weight_decay = ft.weight_decay
    t.warmup_ratio = ft.warmup_ratio
    t.wandb_project = ft.wandb_project
    t.save_only_model = ft.save_only_model
    t.resume_from_checkpoint = ft.resume_from_checkpoint
    t.skip_weight_loading = ft.skip_weight_loading
    if os.environ.get("GROOT_GRAD_CKPT") == "1":
        t.gradient_checkpointing = True

    d = config.data
    d.shard_size = ft.shard_size
    d.episode_sampling_rate = ft.episode_sampling_rate
    d.num_shards_per_epoch = ft.num_shards_per_epoch
    d.ds_weights_alpha = ft.ds_weights_alpha
    run(config)
