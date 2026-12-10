"""Run recorded 50 Hz commands on another shelf with a fresh simulator and cameras."""
from sim_runner import simulate as simulate_process
import argparse
import ast
import hashlib
import fcntl
import time
import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np

DENSE = Path(__file__).resolve().parent
ROOT = DENSE.parent

def fixed_material(draw):
    # Early dense recordings omit per-start material fields. Recover only explicitly
    # fixed material settings from their archived source, task and command.
    wanted={'dr_mass_hi','dr_fric_hi','friction_override'}
    cfg={}
    for cls in ast.parse((draw/'scene_env.py').read_text()).body:
        if isinstance(cls,ast.ClassDef) and cls.name=='SceneGraspEnvCfg':
            for entry in cls.body:
                if isinstance(entry,ast.AnnAssign) and isinstance(entry.target,ast.Name) and entry.target.id in wanted:
                    cfg[entry.target.id]=ast.literal_eval(entry.value)
    exp=json.loads((draw/'task.json').read_text())
    cfg.update({k:float(v) for k,v in exp.get('preset',{}).items() if k in wanted})
    args=json.loads((draw/'record_meta.json').read_text())['args']
    for kv in exp['env_overrides']+args['set']:
        key,value=kv.split('=',1)
        if key in wanted:cfg[key]=float(value)
    if cfg.keys()!=wanted or max(cfg['dr_mass_hi'],cfg['dr_fric_hi'])>0:
        raise ValueError(f'Unrecorded randomized physics at {draw}')
    scene=json.loads((draw/'crowded.json').read_text())['physics']
    fr=cfg['friction_override'] if cfg['friction_override']>0 else scene['target_friction']
    return {'init_mass':np.float32(scene['target_mass']),'init_friction':np.float32(fr)}

def pack(rows, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for i,row in enumerate(rows):
        path=DENSE/row['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(path)
        with np.load(path) as data:
            keys=['init_root','init_object','init_q','init_dq','init_targets','init_mass','init_friction','actions50']
            values={k:data[k] for k in keys if k in data}
            missing=set(keys)-values.keys()
            if missing:
                if not missing<={'init_mass','init_friction'}:raise ValueError((path,missing))
                fixed=fixed_material(path.parents[1])
                values.update({k:fixed[k] for k in missing})
            np.savez_compressed(dest/f'{i}.npz',**values)
    (dest/'sources.json').write_text(json.dumps(rows))

class Replay:
    def __init__(self, inputs):
        self.rows=json.loads((inputs/'sources.json').read_text())
        self.inputs=[]
        for i in range(len(self.rows)):
            with np.load(inputs/f'{i}.npz') as z:
                self.inputs.append({k:z[k] for k in z})

    def reset(self, env, ids):
        import torch
        ids=torch.arange(env.num_envs,device=env.device) if ids is None else ids
        def values(key):
            return torch.as_tensor(np.stack([self.inputs[i][key] for i in ids.tolist()]),device=env.device)
        root=values('init_root');obj=values('init_object')
        env._canon_item[ids]=obj[:,:7];env._settle_z[ids]=obj[:,2]
        env._prev_obj_z[ids]=obj[:,2];env._prev_obj_x[ids]=env._spawn_x[ids]=obj[:,0]
        env._spawn_y[ids]=obj[:,1]
        for actor, state in ((env.robot,root),(env.item,obj)):
            state[:,:3]+=env.scene.env_origins[ids]
            actor.write_root_pose_to_sim(state[:,:7].contiguous(),env_ids=ids)
            actor.write_root_velocity_to_sim(state[:,7:].contiguous(),env_ids=ids)
        q=values('init_q'); targets=q.clone()
        cmd=values('init_targets')
        targets[:,env._act_ids]=cmd
        env.robot.write_joint_state_to_sim(q,values('init_dq'),env_ids=ids)
        env.robot.set_joint_position_target(targets,env_ids=ids)
        env._joint_targets[ids]=cmd
        view=env.item.root_physx_view
        cpu=ids.cpu()
        mass=values('init_mass').reshape(-1);friction=values('init_friction').reshape(-1)
        masses=view.get_masses(); mats=view.get_material_properties()
        masses[cpu]=mass.to(masses.device)[:,None]/masses.shape[-1]
        mats[cpu,:,0]=mats[cpu,:,1]=friction.to(mats.device)[:,None]
        view.set_masses(masses,cpu);view.set_material_properties(mats,cpu)
        env._obj_mass[ids]=mass;env._obj_friction[ids]=friction

    def verify_start(self, env):
        origin = env.scene.env_origins
        def root(actor):
            result = actor.data.root_state_w.clone()
            result[:,:3] -= origin
            return result
        observed = dict(init_root=root(env.robot), init_object=root(env.item),
                        init_q=env.robot.data.joint_pos, init_dq=env.robot.data.joint_vel,
                        init_targets=env._joint_targets, init_mass=env._obj_mass,
                        init_friction=env._obj_friction)
        for key, actual in observed.items():
            expected = np.stack([row[key] for row in self.inputs])
            np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=0, atol=1.e-5,
                                       err_msg=key)

    def actions(self, ticks, serial, device):
        import torch
        return torch.as_tensor(np.stack([x['actions50'][t] if ep==0 and t<len(x['actions50'])
                    else np.zeros(19,np.float32) for x,t,ep in zip(self.inputs,ticks,serial)]),device=device)

def recorder_active(work):
    """Recognize a surviving Isaac child by its exact recording script and output."""
    own_uid = os.getuid()
    for process in Path('/proc').glob('[0-9]*'):
        try:
            if process.stat().st_uid != own_uid:
                continue
            args = process.joinpath('cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if os.fsencode(work/'record.py') in args and b'--out' in args:
            i = args.index(b'--out') + 1
            if i < len(args) and args[i] == os.fsencode(work):
                return True
    return False


def recording_complete(directory):
    try:
        summary = json.loads((directory/'record_summary.json').read_bytes())
        return (summary['episodes'] > 0
                and len((directory/'attempts.jsonl').read_bytes().splitlines()) == summary['episodes']
                and len((directory/'episodes.jsonl').read_bytes().splitlines()) == summary['kept'])
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def run(inputs,layout,output=None,diagnostic=False):
    dest=output if output is not None else inputs/layout
    with dest.with_name('.'+dest.name+'.simulation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        work=dest
        # The paired recorder is a transfer buffer. Its initial states and commands
        # already exist on both hosts. Stage new replay RGB on user-owned tmpfs
        # while the shared disk is nearly full; the receiver verifies and persists it.
        transient = Path('/run/user')/str(os.getuid())/'shelf_grasp_replay'
        if output is None and inputs.parent == ROOT/'matched' and (
                dest.is_symlink() or not dest.exists() and transient.parent.is_dir()
                and shutil.disk_usage(ROOT).free < (3<<30)
                and shutil.disk_usage(transient.parent).free > (1<<30)):
            work=transient/inputs.name/layout
            if dest.is_symlink() and dest.readlink()!=work:
                raise ValueError(f'Unexpected replay destination: {dest}')
            work.parent.mkdir(parents=True,exist_ok=True)
        for attempt in range(4):
            log=work/'worker.log'
            if work.exists() and not recording_complete(work):
                while recorder_active(work):
                    time.sleep(8)
                if recording_complete(work):
                    if work != dest and not dest.is_symlink():
                        dest.symlink_to(work, target_is_directory=True)
                    return
                # Preserve the interrupted recording and its provenance. Retrying
                # starts a fresh simulator from the original physics inputs.
                previous=work.with_name('.'+work.name+'.interrupted-'+str(time.time_ns()))
                work.rename(previous)
                time.sleep(8+5*attempt)
            try:
                record(inputs,layout,work,diagnostic)
                if work!=dest and not dest.is_symlink():
                    dest.symlink_to(work,target_is_directory=True)
                return
            except subprocess.CalledProcessError:
                tail=log.read_text(errors='replace')[-16384:] if log.is_file() else ''
                retry_shm=attempt<3 and 'Failed to create shared memory named carb-' in tail
                retry_vulkan=attempt==0 and 'GPU crash is detected.' in tail
                if not (retry_shm or retry_vulkan):
                    raise


def record(inputs,layout,output=None,diagnostic=False):
    rows=json.loads((inputs/'sources.json').read_text())
    scene,={row.get('replay_scene',row['scene']) for row in rows}
    draw=(DENSE/scene).parent
    dest=output if output is not None else inputs/layout
    if recording_complete(dest):return
    dest.mkdir(exist_ok=False)
    shutil.copy(ROOT/'ppo/scene_env.py',dest/'scene_env.py')
    exp=json.loads((draw/'task.json').read_text())
    exp['scene_manifest']=str(draw/(layout+'.json'))
    (dest/'task.json').write_text(json.dumps(exp))
    script=(ROOT/'sample_video_recorder.py').read_text()
    def change(old,new):
        nonlocal script
        if script.count(old)!=1:raise ValueError(old)
        script=script.replace(old,new)
    change('class RecEnv(RecMixin, SceneGraspEnv):',
           f'from replay_matched import Replay\nplay=Replay(Path({str(inputs)!r}))\nclass RecEnv(RecMixin, SceneGraspEnv):')
    change("        if hasattr(self,'_window_history'):", "        play.reset(self,env_ids)\n        if hasattr(self,'_window_history'):")
    change('    def _get_rewards(self):\n        rewards=super()._get_rewards()', """    def _get_dones(self):
        # A successful intermediate hold need not end an open-loop replay.
        # Preserve all failure terminations; close the trial on its last actual command.
        success = self._success
        self._success = torch.zeros_like(success)
        try:
            terminated, truncated = super()._get_dones()
        finally:
            self._success = success
        return terminated, truncated | self._matched_end

    def _get_rewards(self):
        rewards=super()._get_rewards()""")
    change('        super()._pre_physics_step(actions)', '        self._played_action=actions.detach().clone()\n        super()._pre_physics_step(actions)')
    change('    quality=[[] for _ in range(N)]', '    played=[[] for _ in range(N)]\n    quality=[[] for _ in range(N)]')
    change('            obs, _, dones, _ = wrapped.step(exe)', """            env._matched_end=torch.as_tensor([t+1>=len(x['actions50']) for t,x in zip(ep_t,play.inputs)],device=dev)
            obs, _, dones, _ = wrapped.step(exe)
            received=env._played_action.cpu().numpy()
            for i in range(N):
                if serial[i]==0:
                    played[i].append(received[i].copy())""")
    change('    obs = wrapped.get_observations()', '    play.verify_start(env)\n    obs = wrapped.get_observations()')
    change('policy, pol_module = load_teacher(wrapped, t_exp, ckpt)','policy = pol_module = None')
    i=script.index('                sampled = int(Path(args.out)')
    j=script.index('                if squat is not None:',i)
    script=script[:i]+'                exe=play.actions(ep_t,serial,dev)\n'+script[j:]
    change('counted = (not vla) or ep_cnt[i] < k_per_env','counted = serial[i]==0')
    change('                    clean = succ and not','                    within = bool(ep_t[i]==len(play.inputs[i]["actions50"]))\n                    succ = bool(succ and within and quality[i][-1][-1] >= 30)\n                    clean = succ and not')
    change('"strict": bool(ef["strict"][i])', '"strict": bool(ef["strict"][i]) and within')
    change('                        outcome.update(initial_robot=',"                        outcome.update(source_sha256=play.rows[i]['sha256'],within_recorded_commands=bool(within),last_ready_run=int(quality[i][-1][-1]))\n                        outcome.update(initial_robot=")
    change("bool(int(Path(args.out).parent.name.split('_')[-1])>=4)",'False')
    change('if not vla and args.target_eps and stats["kept"] >= args.target_eps:', 'if stats["episodes"] >= N:')
    change('    def submit(self, frames, outcome, physics=None):','    def submit(self, frames, outcome, physics=None, executed=None):')
    change('sink.submit(frames[i], outcome, quality[i])','sink.submit(frames[i], outcome, quality[i], np.stack(played[i]))')
    change('        if physics is not None:', '''        r=outcome['env']
        assert np.array_equal(executed, play.inputs[r]['actions50'])
        arr['actions50']=executed
        arr.update({k:v for k,v in play.inputs[r].items() if k.startswith('init_')})
        if physics is not None:''')
    if diagnostic:
        change("assert np.array_equal(executed, play.inputs[r]['actions50'])",
               "assert np.array_equal(executed, play.inputs[r]['actions50'][:len(executed)])")
    (dest/'record.py').write_text(script)
    cmd=json.loads((draw/'command.json').read_text())
    cmd[2]=str(dest/'record.py')
    if diagnostic:cmd[cmd.index('--keep')+1]='all'
    for key,value in [('--task_exp',dest/'task.json'),('--out',dest),('--num_envs',len(rows)),('--steps',355)]:
        cmd[cmd.index(key)+1]=str(value)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(dest),str(DENSE),str(ROOT),str(ROOT/'validation'),os.environ.get('PYTHONPATH','')]))
    (dest/'command.json').write_text(json.dumps(cmd))
    with (dest/'worker.log').open('w') as log:
        simulate_process(cmd,env,log,'record')
    recorded=list(map(json.loads,(dest/'attempts.jsonl').read_text().splitlines()))
    assert len(recorded)==len(rows) and all(r['env_episode']==0 for r in recorded)
    print(layout, sum(r['clean'] for r in recorded),'/',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pack','crowded','loose','single']);p.add_argument('group',type=Path)
    p.add_argument('--scene')
    a=p.parse_args()
    if a.mode=='pack':
        rows=[r for r in map(json.loads,(DENSE/'sft_candidates.jsonl').read_text().splitlines()) if r['scene']==a.scene]
        if not rows:raise ValueError(a.scene)
        pack(rows[:16],a.group)
    else:run(a.group.resolve(),a.mode)
