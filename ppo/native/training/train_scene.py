"""Обучение на фикс-сцене: 5 конфигов ревардов C1-C5 (гриль Q18).

    python train_scene.py --config C1 --headless --num_envs 1024 \
        --manifest scene_seed437.json --pose start_pose_seed437.json

Конфиги:
  C1  база: чистые термы, умеренные веса
  C2  «смелый»: lift x2, success 150, штрафы соседей x0.5
  C3  «аккуратный»: штрафы соседей x2, careful_hold x2
  C4  «минималист»: только approach/contact/valid_grasp/lift/success/time/drop/tip
  C5  «плотный хват»: wrap x2, contact x1.5 (акцент на многопальцевость)
"""

import argparse
import json
import shutil
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="C1",
                    choices=["C1", "C2", "C3", "C4", "C5"])
parser.add_argument("--manifest", type=str, default="scene_seed437.json")
parser.add_argument("--pose", type=str, default="start_pose_seed437.json")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--max_iterations", type=int, default=3000)
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--require-full-resume", action="store_true")
parser.add_argument("--continue-phase-from", type=int, help="First index of an interrupted training phase.")
parser.add_argument("--logger", type=str, default="tensorboard")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--object", type=str, default="cola_can")   # для train_cfg
parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
parser.add_argument("--wb", action="store_true", help="хват всем телом (wb_env.WBGraspEnv): плавающая база, ноги+поясница в действиях")
parser.add_argument("--ppo", action="append", default=[], metavar="KEY=VALUE")
parser.add_argument("--rnn", type=int, default=256,
                    help="hidden LSTM (A/B по ёмкости: 256 контроль / 384 / 512)")
parser.add_argument("--mlp", type=str, default=None,
                    help="слои актора/критика через запятую, напр. 512,256")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True if args_cli.headless is None else args_cli.headless

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

try:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
except ModuleNotFoundError:
    import sys

    import isaaclab
    for parent in Path(isaaclab.__file__).resolve().parents:
        cand = parent / "source" / "isaaclab_rl"
        if cand.exists():
            sys.path.insert(0, str(cand))
            break
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from grasp_policy import GraspActorCriticRecurrent, GraspPPO, GraspRunner  # noqa: E402
from scene_env import SceneGraspEnv, SceneGraspEnvCfg  # noqa: E402
from train_cfg import make_train_cfg  # noqa: E402

import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402
_opr.GraspActorCriticRecurrent = GraspActorCriticRecurrent
_opr.GraspPPO = GraspPPO

# --- пресеты C1-C5 (утверждены грилем) ---
CONFIGS = {
    "C1": {},
    "C2": {"rew_lift_progress": 16.0, "rew_success": 150.0,
           "pen_nbr_fail": -3.0},
    "C3": {"pen_nbr_fail": -12.0, "rew_careful_hold": 4.0},
    "C4": {"rew_first_contact": 0.0, "rew_wrap": 0.0,
           "rew_stable_hold": 0.0, "rew_settle": 0.0,
           "rew_careful_hold": 0.0, "pen_push": 0.0,
           "pen_action_rate": 0.0, "pen_nbr_fail": -6.0},
    "C5": {"rew_wrap": 0.6, "rew_contact": 0.15},
}


def _parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def main():
    if args_cli.wb:
        from wb_env import WBGraspEnv as _Env, WBGraspEnvCfg as _Cfg
    else:
        _Env, _Cfg = SceneGraspEnv, SceneGraspEnvCfg
    cfg = _Cfg()
    cfg.scene_manifest = args_cli.manifest
    cfg.start_pose = args_cli.pose
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    for k, v in CONFIGS[args_cli.config].items():
        setattr(cfg, k, v)
        print(f"[train] {args_cli.config} preset: {k} = {v}")
    for kv in args_cli.env:
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            raise ValueError(f"cfg has no field '{k}'")
        setattr(cfg, k, _parse_value(v))
        print(f"[train] env override: {k} = {v}")
    cfg.__post_init__()   # пересобрать сцену после пресетов/оверрайдов

    env = _Env(cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_{args_cli.config}"
    if args_cli.run_name:
        name += f"_{args_cli.run_name}"
    log_dir = Path(__file__).parent / "logs" / "scene437" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    # манифест эксперимента: всё, что нужно для валидации 1в1
    exp = {
        "config": args_cli.config,
        "preset": CONFIGS[args_cli.config],
        "env_overrides": args_cli.env,
        "scene_manifest": str(Path(args_cli.manifest).resolve()),
        "start_pose": str(Path(args_cli.pose).resolve()),
        "num_envs": args_cli.num_envs,
        "seed": args_cli.seed,
        "obs": "scene-v1 (146)",
        "success": "v4 (lift>=4cm, 30 ticks, free of shelf+neighbors)",
        "rnn_hidden_dim": args_cli.rnn,
        "mlp": args_cli.mlp,
    }
    (log_dir / "experiment.json").write_text(json.dumps(exp, indent=1))
    for f in (args_cli.manifest, args_cli.pose):
        shutil.copy(f, log_dir / Path(f).name)
    print(f"[train] logging to {log_dir}")

    train_cfg = make_train_cfg(args_cli)
    train_cfg["algorithm"]["aux_sysid_coef"] = 0.0   # физика фикс — нечего угадывать
    train_cfg["policy"]["rnn_hidden_dim"] = args_cli.rnn
    if args_cli.mlp:
        dims = [int(x) for x in args_cli.mlp.split(",")]
        train_cfg["policy"]["actor_hidden_dims"] = dims
        train_cfg["policy"]["critic_hidden_dims"] = dims
    print(f"[train] сеть: LSTM 2x{args_cli.rnn}, "
          f"MLP {train_cfg['policy']['actor_hidden_dims']}")
    for kv in args_cli.ppo:
        k, v = kv.split("=", 1)
        if k in {"num_steps_per_env", "save_interval"}:
            train_cfg[k] = _parse_value(v)
        else:
            train_cfg["algorithm"][k] = _parse_value(v)
        print(f"[train] ppo override: {k} = {v}")

    runner = GraspRunner(env, train_cfg, log_dir=str(log_dir),
                         device=args_cli.device)
    if args_cli.resume:
        print(f"[train] resuming from {args_cli.resume}")
        try:
            runner.load(args_cli.resume)
        except (RuntimeError, KeyError):
            if args_cli.require_full_resume:
                raise
            # BC-претрейн содержит только актора (memory_a + actor); критик,
            # нормализаторы и aux-головы остаются в начальной инициализации
            import torch as _t
            _d = _t.load(args_cli.resume, map_location="cpu", weights_only=False)
            _sd = _d["model_state_dict"]
            runner.alg.policy.load_state_dict(_sd, strict=False)
            print("[train] частичная загрузка BC: перенесено", len(_sd), "тензоров")

    if args_cli.continue_phase_from is not None:
        if not (args_cli.resume and args_cli.require_full_resume):
            raise ValueError("Continuing a phase requires a full checkpoint")
        runner.current_learning_iteration += 1
        step = runner.current_learning_iteration
        env.unwrapped.common_step_counter = (step - args_cli.continue_phase_from) * train_cfg["num_steps_per_env"]
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        print(f"[resume] next update {step}, optimizer lr {runner.alg.learning_rate}", flush=True)

    runner.learn(num_learning_iterations=args_cli.max_iterations,
                 init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
