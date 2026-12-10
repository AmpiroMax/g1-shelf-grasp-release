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

import grasp_paths as _GP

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
parser.add_argument("--logger", type=str, default="tensorboard")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--object", type=str, default="cola_can")   # для train_cfg
parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
parser.add_argument("--wb", action="store_true", help="хват всем телом (wb_env.WBGraspEnv): плавающая база, ноги+поясница в действиях")
parser.add_argument("--place", action="store_true", help="place_shelf (core/place_env.py): старт из банка поз переноски, --env carry_bank=...")
parser.add_argument("--ppo", action="append", default=[], metavar="KEY=VALUE")
parser.add_argument("--rnn", type=int, default=256,
                    help="hidden LSTM (A/B по ёмкости: 256 контроль / 384 / 512)")
parser.add_argument("--arch", type=str, default="lstm", choices=["lstm", "transformer"],
                    help="актор: LSTM (наш) или трансформер по окну истории (рецепт UniGraspTransformer)")
parser.add_argument("--tf_window", type=int, default=32)
parser.add_argument("--tf_layers", type=int, default=4)
parser.add_argument("--tf_heads", type=int, default=4)
parser.add_argument("--tf_ff", type=int, default=1024)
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
from transformer_policy import GraspActorCriticTransformer  # noqa: E402
_opr.GraspActorCriticTransformer = GraspActorCriticTransformer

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
    elif args_cli.place:
        from place_env import PlaceShelfEnv as _Env, PlaceShelfEnvCfg as _Cfg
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
    log_dir = Path(__file__).resolve().parent / "logs" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    # манифест эксперимента: всё, что нужно для валидации 1в1
    exp = {
        "config": args_cli.config,
        "preset": CONFIGS[args_cli.config],
        "env_overrides": args_cli.env,
        "scene_manifest": str(_GP.resolve_data(args_cli.manifest).resolve()),
        "start_pose": str(_GP.resolve_data(args_cli.pose).resolve()),
        "num_envs": args_cli.num_envs,
        "seed": args_cli.seed,
        "obs": "scene-v1 (146)",
        "success": "v4 (lift>=4cm, 30 ticks, free of shelf+neighbors)",
        "rnn_hidden_dim": args_cli.rnn,
        "mlp": args_cli.mlp,
        "ppo_overrides": args_cli.ppo,
        "policy_arch": args_cli.arch,
        "tf": {"window": args_cli.tf_window, "layers": args_cli.tf_layers, "heads": args_cli.tf_heads, "ff": args_cli.tf_ff},
    }
    import inspect, hashlib
    actual = Path(inspect.getsourcefile(type(env.unwrapped))).resolve()
    assert actual == Path(__file__).with_name("scene_env.py").resolve()
    assert env.unwrapped.cfg.grasp_reward_budget == 80
    exp["reward_source_sha256"] = hashlib.sha256(actual.read_bytes()).hexdigest()
    exp["grasp_reward_budget"] = env.unwrapped.cfg.grasp_reward_budget
    (log_dir / "experiment.json").write_text(json.dumps(exp, indent=1))
    for f in (args_cli.manifest, args_cli.pose):
        shutil.copy(_GP.resolve_data(f), log_dir / Path(f).name)
    print(f"[train] logging to {log_dir}")

    train_cfg = make_train_cfg(args_cli)
    train_cfg["algorithm"]["aux_sysid_coef"] = 0.0   # физика фикс — нечего угадывать
    train_cfg["policy"]["rnn_hidden_dim"] = args_cli.rnn
    if args_cli.arch == "transformer":
        train_cfg["policy"]["class_name"] = "GraspActorCriticTransformer"
        train_cfg["policy"].update(tf_window=args_cli.tf_window, tf_layers=args_cli.tf_layers,
                                   tf_heads=args_cli.tf_heads, tf_ff=args_cli.tf_ff)
    if args_cli.mlp:
        dims = [int(x) for x in args_cli.mlp.split(",")]
        train_cfg["policy"]["actor_hidden_dims"] = dims
        train_cfg["policy"]["critic_hidden_dims"] = dims
    print(f"[train] сеть: LSTM 2x{args_cli.rnn}, "
          f"MLP {train_cfg['policy']['actor_hidden_dims']}")
    for kv in args_cli.ppo:
        k, v = kv.split("=", 1)
        # ключи верхнего уровня (num_steps_per_env, save_interval) -- туда, остальное -- в algorithm
        (train_cfg if k in train_cfg and not isinstance(train_cfg[k], dict) else train_cfg["algorithm"])[k] = _parse_value(v)
        print(f"[train] ppo override: {k} = {v}")
    if train_cfg["num_steps_per_env"] != cfg.steps_per_iter:
        # расписания среды (crit_*, five_*) считают итерации как шаги среды / steps_per_iter
        env.unwrapped.cfg.steps_per_iter = train_cfg["num_steps_per_env"]
        print(f"[train] steps_per_iter = {train_cfg['num_steps_per_env']} (длина развёртки)")

    runner = GraspRunner(env, train_cfg, log_dir=str(log_dir),
                         device=args_cli.device)
    from start_audit import model_audit
    model_audit(runner.alg.policy)
    if args_cli.resume:
        print(f"[train] resuming from {args_cli.resume}")
        runner.load(args_cli.resume)
        assert runner.current_learning_iteration == int(Path(args_cli.resume).stem.split("_")[-1])
        runner.current_learning_iteration += 1
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        env.unwrapped.common_step_counter = runner.current_learning_iteration * train_cfg["num_steps_per_env"]
        print(f"[resume] {runner.current_learning_iteration} completed updates, optimizer lr {runner.alg.learning_rate}", flush=True)
        if train_cfg["algorithm"].get("anchor_coef", 0.0) > 0.0:
            import copy
            runner.alg.set_anchor(copy.deepcopy(runner.alg.policy).eval())
            print(f"[train] якорь к загруженной политике: coef {train_cfg['algorithm']['anchor_coef']}, "
                  f"затухание {train_cfg['algorithm'].get('anchor_decay_iters', 0)} ит., "
                  f"прогрев критика {train_cfg['algorithm'].get('actor_freeze_iters', 0)} ит.", flush=True)

    runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)
    counts = env.unwrapped._base_pose_counts.tolist()
    from start_audit import store
    store('training_pose_mix.json', dict(grid=counts[:-2], uniform=counts[-2], anchor=counts[-1]))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
