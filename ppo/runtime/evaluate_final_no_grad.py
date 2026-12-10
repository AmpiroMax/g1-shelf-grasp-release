"""11 поз робота x N повторов: видео каждого прогона + разбор ворот успеха.

Для каждого эпизода пишет, какие условия критерия успеха выполнялись и как
долго, чтобы отличать «не поднял» от «поднял, но не сдал гейт».
"""
import argparse
import json
import hashlib
import os
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--archive-metrics", action="store_true")
parser.add_argument("--september-grid", action="store_true",
                    help="Evaluate all eleven base poses, including the ten-trial pilot.")
parser.add_argument("--grid_size", type=int, default=64)
parser.add_argument("--max_steps", type=int, default=400)
parser.add_argument("--object", type=str, default="obj")
parser.add_argument("--logger", type=str, default="tensorboard")
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--config", type=str, default="C1")
parser.add_argument("--rnn", type=int, default=384)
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

from grasp_policy import GraspActorCriticRecurrent, GraspPPO, GraspRunner  # noqa: E402
from scene_env import SceneGraspEnv, SceneGraspEnvCfg  # noqa: E402
from train_cfg import make_train_cfg  # noqa: E402
import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402
_opr.GraspActorCriticRecurrent = GraspActorCriticRecurrent
_opr.GraspPPO = GraspPPO


class GridStartEnv(SceneGraspEnv):
    def _get_rewards(self):
        rewards = super()._get_rewards()
        from september_gates import gates
        self.batch_gates = gates(self, args_cli.object)
        self.batch_reach = self._aps_reach.clone()
        return rewards

    def _settle_scene(self):
        super()._settle_scene()
        # Reuse one physical settle across lanes and across the eleven poses.
        self._canon_item.copy_(self._canon_item[:1].clone().expand_as(self._canon_item))
        self._canon_nbr.copy_(self._canon_nbr[:1].clone().expand_as(self._canon_nbr))
        self._settle_z.copy_(self._canon_item[:, 2])
        target = self._canon_item[:1].cpu().numpy()
        neighbors = self._canon_nbr[:1].cpu().numpy()
        self.layout_hash = hashlib.sha256(target.tobytes() + neighbors.tobytes()).hexdigest()
        np.savez(Path(args_cli.out) / "settled.npz", target=target, neighbors=neighbors)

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
        rows = (self._grid_cursor + torch.arange(n)) % self._noise_grid.shape[0]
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


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def simulation(env, wrapped, actor, policy, args, ckpt, out, names, apply_pose):
    import numpy as np
    import torch

    gate=[names.index(k) for k in ("valid_grasp","in_air","lift_above_lo")]
    neighbor=names.index("nbr_not_failed")
    width=env.num_envs
    poses=[[i, *row[:3]] for i,row in enumerate(SWEEP, 1)]
    reference_joints=None
    protocol=dict(checkpoint=str(ckpt),weights_sha256=sha(ckpt),width=width,poses=poses,
                  layout_sha256=sha(Path(env.cfg.scene_manifest)), settled_sha256=env.layout_hash,
                  start_pose_sha256=sha(Path(env.cfg.start_pose)), max_steps=args.max_steps,
                  evaluator_sha256=sha(Path(__file__)),
                  scorer_sha256=sha(Path(__file__).with_name("september_gates.py")))
    assert width == 5
    save(out/"protocol.json", protocol)
    for pose_i,yaw,dx,dy in poses:
        path=out/f"pose{pose_i:02}.json"
        assert not path.exists(), path
        env._grid_cursor=0
        env.reset()
        if hasattr(env,"_september_neighbor_failed"):
            env._september_neighbor_failed.zero_()
        actor.reset()
        apply_pose(yaw,dx,dy)
        env.sim.forward()
        env.scene.update(0.)
        obs=wrapped.get_observations()
        feature=obs["policy"]
        # Until the first physics tick the new episode has no force sample.
        # SceneGraspEnv packs 5 contact bits, 5 force magnitudes and 15 force components here.
        assert feature.shape==(width,146)
        raw=feature[:,74:99].clone()
        feature[:,74:99]=0
        joints=env._joint_targets.cpu().numpy()
        if reference_joints is None:
            reference_joints = joints.copy()
            assert np.unique(joints, axis=0).shape[0] == 5
        np.testing.assert_array_equal(joints, reference_joints)
        origin=env.scene.env_origins
        states=[]
        for body in [env.robot,env.item,*env._neighbors]:
            state=body.data.root_state_w.clone()
            state[:,:3]-=origin
            states.append(state)
        measured=torch.cat([*states,env.robot.data.joint_pos,env.robot.data.joint_vel],dim=-1)
        assert torch.isfinite(measured).all()
        shape=(width,)
        active=torch.ones(shape,device=env.device,dtype=torch.bool)
        steps=torch.zeros_like(active,dtype=torch.long)
        outcomes=torch.zeros((width,3),device=env.device,dtype=torch.bool)
        best=torch.zeros_like(steps)
        streak=torch.zeros_like(steps)
        violation=torch.zeros_like(active)
        gate_trace=[]
        with torch.no_grad():
            for tick in range(1,args.max_steps+1):
                act=policy(obs.to(env.device))
                if tick==1:
                    first_action=act.cpu().numpy().copy()
                obs,_,dones,_=wrapped.step(act)
                flags=env.batch_gates
                lifted=flags[:,gate].all(dim=1)
                gate_trace.append(torch.cat([active[:,None],env.batch_reach[:,None],flags],dim=1).clone())
                streak=torch.where(active & lifted,streak+1,0)
                best=torch.maximum(best,streak)
                steps+=active
                violation |= active & ~flags[:,neighbor]
                outcomes |= active[:,None] & torch.stack((env.batch_reach,flags[:,gate[0]],lifted),dim=1)
                active &= ~dones.flatten().bool()
                if not active.any(): break
        archive=out/f"pose{pose_i:02}.npz"
        partial=archive.with_suffix(".partial.npz")
        np.savez_compressed(partial,initial=measured.cpu().numpy(),joint_targets=joints,
                            contact_at_reset=raw.cpu().numpy(),first_action=first_action,
                            gates=torch.stack(gate_trace).cpu().numpy(),names=["active","reach",*names])
        partial.replace(archive)
        rows=[dict(rep=i+1,R=r,G=g,L=l,hold10=int(h>=10),longest=h,steps=n,neighbor_violation=int(v),
                   clean_hold10=int(h>=10 and not v))
              for i,((r,g,l),h,n,v) in enumerate(zip(outcomes.cpu().int().tolist(),best.tolist(),steps.tolist(),violation.tolist(),strict=True))]
        save(path,dict(pose_i=pose_i,yaw=yaw,dx=dx,dy=dy,layout=env.layout_hash,checkpoint_sha256=sha(ckpt),
                       trace=archive.name,trace_sha256=sha(archive),rows=rows))
        print(f"pose {pose_i:02d}/{len(poses)}: hold10={sum(r['hold10'] for r in rows)}/{width}, clean={sum(r['clean_hold10'] for r in rows)}/{width}", flush=True)

def main():
    ckpt = Path(args_cli.checkpoint).expanduser()
    exp = json.loads((ckpt.parent / "experiment.json").read_text())
    out = Path(args_cli.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    cfg = SceneGraspEnvCfg()
    cfg.scene_manifest = exp["scene_manifest"]
    cfg.start_pose = exp["start_pose"]
    cfg.scene.num_envs = 5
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
    manifest = json.loads(Path(cfg.scene_manifest).read_text())
    assert len(manifest["neighbors"]) == 3, manifest["neighbors"]
    assert cfg.shoulder_noise == 0.02 and cfg.arm_noise == 0.08 and cfg.finger_noise == 0.05
    cfg.seed = 42
    cfg.lift_curr_frac = 0.0
    cfg.crit_it0 = cfg.crit_it1 = 0
    cfg.curr_frac = 0.0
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
    # Snapshot exploration scale once per physical evaluation.
    from grasp_env import ACT_JOINT_NAMES
    pol = runner.alg.policy
    scale = pol.log_std.exp() if pol.noise_std_type == "log" else pol.std
    action_sigma = scale.detach().cpu().numpy().copy()
    print(f"[sweep] {args_cli.object}: {ckpt}", flush=True)
    print(f"[sweep] коридор {cfg.success_lift_lo:.3f}..{cfg.success_lift_hi:.3f} м, "
          f"{cfg.success_ready_ticks} тиков", flush=True)

    def apply_pose(yaw, dx, dy):
        base = env.robot.data.default_root_state.clone()
        half = torch.full((env.num_envs,), yaw * 0.5, device=env.device)
        qz = torch.stack([torch.cos(half), torch.zeros_like(half),
                          torch.zeros_like(half), torch.sin(half)], dim=-1)
        q = _qm(qz, base[:, 3:7])
        pos = base[:, :3].clone()
        pos[:, 0] += dx
        pos[:, 1] += dy
        env.robot.write_root_pose_to_sim(
            torch.cat([pos + env.scene.env_origins, q], dim=-1))
        env.robot.write_root_velocity_to_sim(
            torch.zeros(env.num_envs, 6, device=env.device))

    simulation(env, wrapped, runner.alg.policy, policy, args_cli, ckpt, out, GATES, apply_pose)
    env.close()


main()
app.close()
