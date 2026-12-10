"""11 поз робота x N повторов: видео каждого прогона + разбор ворот успеха.

Для каждого эпизода пишет, какие условия критерия успеха выполнялись и как
долго, чтобы отличать «не поднял» от «поднял, но не сдал гейт».
"""
import argparse
import json
import hashlib
import os
import sys
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--grid_size", type=int, default=64)
parser.add_argument("--max_steps", type=int, default=400)
parser.add_argument("--object", type=str, default="obj")
parser.add_argument("--logger", type=str, default="tensorboard")
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--config", type=str, default="C1")
parser.add_argument("--rnn", type=int, default=384)
parser.add_argument("--reward-trace", action="store_true", help="Record native training reward terms on every evaluation tick.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = False
args_cli.headless = True
app = AppLauncher(args_cli).app

import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab.utils.math import quat_mul as _qm  # noqa: E402

if args_cli.reward_trace:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from grasp_policy import GraspActorCriticRecurrent, GraspPPO, GraspRunner  # noqa: E402
from scene_env import SceneGraspEnv, SceneGraspEnvCfg  # noqa: E402
from train_cfg import make_train_cfg  # noqa: E402
import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402
_opr.GraspActorCriticRecurrent = GraspActorCriticRecurrent
_opr.GraspPPO = GraspPPO


class GridStartEnv(SceneGraspEnv):
    record_reward_trace = args_cli.reward_trace

    def _settle_scene(self):
        super()._settle_scene()
        # One canonical post-settle layout per product and manifest, shared by all reward variants.
        item = self._canon_item[:1].clone()
        neighbors = self._canon_nbr[:1].clone()
        self._canon_item.copy_(item.expand_as(self._canon_item))
        self._canon_nbr.copy_(neighbors.expand_as(self._canon_nbr))
        self._settle_z.copy_(self._canon_item[:, 2])
        self.layout_hash = hashlib.sha256(item.cpu().numpy().tobytes() + neighbors.cpu().numpy().tobytes()).hexdigest()

    def _reset_idx(self, env_ids):
        if not hasattr(self, "_noise_grid"):
            g = torch.Generator(device="cpu").manual_seed(20260817)
            k = self.cfg.eval_grid_size
            sh = (torch.rand(k, 3, generator=g) * 2 - 1) * self.cfg.shoulder_noise
            ar = (torch.rand(k, 4, generator=g) * 2 - 1) * self.cfg.arm_noise
            fi = (torch.rand(k, 12, generator=g) * 2 - 1) * self.cfg.finger_noise
            self._noise_grid = torch.cat([sh, ar, fi], dim=-1).to(self.device)
            self._grid_cursor = 0
        keep = (self.cfg.shoulder_noise, self.cfg.arm_noise, self.cfg.finger_noise)
        self.cfg.shoulder_noise = self.cfg.arm_noise = self.cfg.finger_noise = 0.0
        super()._reset_idx(env_ids)
        self.cfg.shoulder_noise, self.cfg.arm_noise, self.cfg.finger_noise = keep
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = len(env_ids)
        rows = env_ids % args_cli.repeats
        self._grid_cursor = int((self._grid_cursor + n) % self._noise_grid.shape[0])
        nz = self._noise_grid[rows.to(self.device)]
        jp = self.robot.data.joint_pos[env_ids].clone()
        jp[:, self._shoulder_ids] += nz[:, :3]
        jp[:, self._ctrl_arm_ids] += nz[:, 3:7]
        jp[:, self._hand_ids] += nz[:, 7:]
        self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=env_ids)
        self.robot.set_joint_position_target(jp, env_ids=env_ids)
        self._joint_targets[env_ids] = torch.cat(
            [jp[:, self._shoulder_ids], jp[:, self._ctrl_arm_ids],
             jp[:, self._hand_ids]], dim=-1)


SWEEP = [
    (0.00, 0.00, 0.00, "прямо"),
    (-0.52, 0.00, 0.00, "угол-30"),
    (-0.26, 0.00, 0.00, "угол-15"),
    (0.26, 0.00, 0.00, "угол+15"),
    (0.52, 0.00, 0.00, "угол+30"),
    (0.00, -0.05, 0.00, "ближе5см"),
    (0.00, 0.05, 0.00, "дальше5см"),
    (0.00, 0.00, -0.05, "вбок-5см"),
    (0.00, 0.00, 0.05, "вбок+5см"),
    (-0.35, 0.04, 0.04, "угол-20+сдвиг"),
    (0.35, -0.04, -0.04, "угол+20+сдвиг"),
]
CAMS = [
    ("front_left", (-0.35, -0.40, 1.40), (0.42, 0.28, 0.93)),
    ("over_shoulder", (-0.80, 0.70, 1.60), (0.40, 0.25, 0.95)),
    ("side_low", (0.25, -0.80, 1.05), (0.38, 0.28, 0.98)),
    ("close_up", (-0.12, -0.22, 1.22), (0.38, 0.27, 0.97)),
    ("wide", (-1.30, -0.90, 1.60), (0.40, 0.30, 0.90)),
]
GATES = ["valid_grasp", "in_air", "nbr_not_failed", "free_of_nbrs", "thumb_ok",
         "arm_free", "lift_above_lo", "lift_below_hi", "lin_vel_ok",
         "ang_vel_ok", "tilt_ok"]


def main():
    ckpt = Path(args_cli.checkpoint).expanduser()
    exp = json.loads((ckpt.parent / "experiment.json").read_text())
    out = Path(args_cli.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    cfg = SceneGraspEnvCfg()
    cfg.scene_manifest = exp["scene_manifest"]
    cfg.start_pose = exp["start_pose"]
    cfg.scene.num_envs = len(SWEEP) * args_cli.repeats
    cfg.sim.device = args_cli.device
    for k, v in exp.get("preset", {}).items():
        setattr(cfg, k, v)
    for kv in exp.get("env_overrides", []):
        k, v = kv.split("=", 1)
        try:
            v = float(v) if "." in v else int(v)
        except ValueError:
            pass
        setattr(cfg, k, v)
    cfg.seed = 42
    cfg.curr_frac = 0.0
    cfg.lift_curr_frac = 0.0
    if cfg.curr_anchor:
        cfg.curr_anchor = str(Path(cfg.start_pose).parent / Path(cfg.curr_anchor).name)
    cfg.robot_yaw_range = 0.0
    cfg.robot_pos_range = 0.0
    cfg.eval_grid_size = args_cli.grid_size
    cfg.__post_init__()

    _REF_T = (0.362, 0.249, 0.981)
    _tp = cfg._manifest["target"]["pos"]
    _d = tuple(float(a) - b for a, b in zip(_tp, _REF_T))
    cams = [(nm, tuple(e + dd for e, dd in zip(eye, _d)),
             tuple(lk + dd for lk, dd in zip(look, _d)))
            for nm, eye, look in CAMS]
    cfg.viewer.eye = cams[0][1]
    cfg.viewer.lookat = cams[0][2]

    env = GridStartEnv(cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    tcfg = make_train_cfg(args_cli)
    if exp.get("rnn_hidden_dim"):
        tcfg["policy"]["rnn_hidden_dim"] = int(exp["rnn_hidden_dim"])
    runner = GraspRunner(wrapped, tcfg, log_dir=None, device=args_cli.device)
    runner.load(str(ckpt), load_optimizer=False)
    policy = runner.get_inference_policy(device=args_cli.device)
    print(f"[sweep] {args_cli.object}: {ckpt}", flush=True)
    print(f"[sweep] коридор {cfg.success_lift_lo:.3f}..{cfg.success_lift_hi:.3f} м, "
          f"{cfg.success_ready_ticks} тиков", flush=True)


    env.reset()
    from read_physics import scene_physics
    (out / "physics.json").write_text(json.dumps(scene_physics(env), indent=2) + "\n")
    repeats = args_cli.repeats
    n = len(SWEEP) * repeats
    angles = torch.tensor([z[0] for z in SWEEP],device=env.device).repeat_interleave(repeats)
    shifts = torch.tensor([z[1:3] for z in SWEEP],device=env.device).repeat_interleave(repeats,dim=0)
    base = env.robot.data.default_root_state.clone()
    zeros = torch.zeros_like(angles)
    qz = torch.stack([torch.cos(angles/2), zeros, zeros, torch.sin(angles/2)],dim=-1)
    base[:,3:7] = _qm(qz, base[:,3:7])
    base[:,:2] += shifts
    base[:,:3] += env.scene.env_origins
    env.robot.write_root_pose_to_sim(base[:,:7])
    env.robot.write_root_velocity_to_sim(torch.zeros_like(base[:,7:]))
    env.sim.forward()
    env.scene.update(0.)
    obs = wrapped.get_observations()
    joints = env.robot.data.joint_pos.cpu().numpy().copy()
    for i in range(len(SWEEP)):
        np.testing.assert_allclose(joints[:repeats],joints[i*repeats:(i+1)*repeats],rtol=0,atol=1.e-5)
    assert np.unique(joints[:repeats],axis=0).shape[0]==repeats
    root_pose = env.robot.data.root_state_w[:,:7].clone()
    root_pose[:,:3] -= env.scene.env_origins
    item = env.item.data.root_state_w[:,:7].clone()
    item[:,:3] -= env.scene.env_origins
    np.savez_compressed(out/'initial.npz', joints=joints, robot=root_pose.cpu().numpy(), target=item.cpu().numpy(),
                        neighbors=env._canon_nbr[0].cpu().numpy(), noise=env._noise_grid[:repeats].cpu().numpy())
    total = torch.zeros((n,4),device=env.device,dtype=torch.bool)
    active = torch.ones(n,device=env.device,dtype=torch.bool)
    steps = torch.zeros(n,device=env.device,dtype=torch.long)
    hold = torch.zeros_like(steps)
    best = torch.zeros_like(steps)
    trace = []
    hold_fields = ("active", "valid_grasp", "in_air", "height")
    with torch.inference_mode():
        for _ in range(args_cli.max_steps):
            obs, _, dones, _ = wrapped.step(policy(obs.to(args_cli.device)))
            g=env._gate_bool
            lift=g['valid_grasp'] & g['in_air'] & g['lift_above_lo']
            hold=torch.where(lift & active, hold+1, 0)
            best=torch.maximum(best,hold)
            if args_cli.reward_trace:
                audit = env.reward_audit
                trace.append(torch.stack([active.float(), *(item.float() for item in audit.values())], dim=1))
                reach = audit["surface_min"] <= 0.02
            else:
                reach = env._aps_reach
                trace.append(torch.stack((active, g["valid_grasp"], g["in_air"], env._gate_num["lift_eff"]), dim=1))
            total |= active[:,None] & torch.stack([reach,g['valid_grasp'],lift,hold>=10],dim=-1)
            steps+=active
            active &= ~dones.flatten().bool()
            if not active.any():break
    checkpoint_hash = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    initial_hash = hashlib.sha256((out / "initial.npz").read_bytes()).hexdigest()
    tape = dict(trace=torch.stack(trace).cpu().numpy(), original_height_m=float(cfg.success_lift_lo),
                checkpoint_sha256=checkpoint_hash, initial_sha256=initial_hash)
    if args_cli.reward_trace:
        np.savez_compressed(out / "reward_trace.npz", fields=["active", *audit], **tape,
                            approach_coeff=float(cfg.rew_approach), approach_new_minimum=bool(cfg.approach_new_minimum))
    else:
        np.savez_compressed(out / "hold_trace.npz", fields=hold_fields, **tape)
    rows=[]
    for i,values in enumerate(total.cpu().tolist()):
        pose=i//repeats
        rows.append(dict(pose=pose+1,rep=i%repeats+1,tag=SWEEP[pose][3],
                         steps=int(steps[i]),best_lift_ticks=int(best[i]),**dict(zip(('R','G','L','SRw'),map(int,values)))))
    result=dict(product=args_cli.object,checkpoint=str(ckpt),
                checkpoint_sha256=checkpoint_hash, layout_sha256=env.layout_hash,initial_sha256=initial_hash,
                rows=rows)
    tmp=out/'results.partial';tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2));tmp.replace(out/'results.json')
    print('SCORED',args_cli.object,total.sum(dim=0).tolist(),flush=True)
    env.close()

main()
app.close()
