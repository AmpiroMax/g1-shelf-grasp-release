"""Read-only evidence for model size and the first randomized batch."""
import json
import os
from pathlib import Path
import torch

def store(name, record):
    path = Path(os.environ["PHYSICS_RECEIPT"]).with_name(name)
    path.write_text(json.dumps(record, indent=2))

def extrema(t):
    return [float(t.min()), float(t.max())]

def first_reset(env, base, org, yaw, pos, q_arm, q_sh, q_ctrl, open_pose, q_hand):
    delta = pos[:,:2] - env.robot.data.default_root_state[:,:2]
    applied = env.robot.data.root_pos_w[:,:2] - org[:,:2] - env.robot.data.default_root_state[:,:2]
    assert torch.allclose(delta, applied, atol=1e-4)
    rz = env.robot.data.root_quat_w
    initial = env.robot.data.default_root_state[:,3:7]
    observed_yaw = 2*torch.atan2(rz[:,3],rz[:,0]) - 2*torch.atan2(initial[:,3],initial[:,0])
    diff = observed_yaw-yaw
    assert torch.atan2(torch.sin(diff),torch.cos(diff)).abs().max() < 1e-4
    for series, limit in [(yaw,env.cfg.robot_yaw_range),(delta[:,0],env.cfg.robot_pos_range),(delta[:,1],env.cfg.robot_pos_range)]:
        assert series.min()<0 and series.max()>0 and series.abs().max()<=limit+1e-5
    noise = [q_sh-q_arm[:,env._grid_shoulder_cols],q_ctrl-q_arm[:,env._grid_ctrl_cols],q_hand-open_pose]
    store('first_reset.json',dict(envs=len(yaw), yaw_rad=extrema(yaw), dx_m=extrema(applied[:,0]),dy_m=extrema(applied[:,1]),
          distinct_poses=int(torch.unique(torch.cat((yaw[:,None],delta),dim=1),dim=0).shape[0]),
          joint_noise_bound_rad=[env.cfg.shoulder_noise,env.cfg.arm_noise,env.cfg.finger_noise],
          joint_noise_observed_rad=[extrema(x) for x in noise]))
    env._start_audited=True

def model_audit(policy):
    named={k:v.numel() for k,v in policy.named_parameters()}
    actor=sum(v for k,v in named.items() if k.startswith(('actor.','memory_a.')))
    critic=sum(v for k,v in named.items() if k.startswith(('critic.','memory_c.')))
    aux=sum(v for k,v in named.items() if k.startswith(('fwd_head.','sysid_head.')))
    store('parameters.json',dict(total=sum(named.values()),actor=actor,critic=critic,auxiliary=aux,
         distribution=sum(named.values())-actor-critic-aux,named=named))
