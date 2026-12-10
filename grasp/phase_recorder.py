"""Install only in a staged training recorder, after grouped RPC and handoff telemetry."""
import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np


class PhaseRecorder:
    def __init__(self, env, names, ids):
        import torch
        if ids != env._act_ids.detach().cpu().tolist() or len(set(names)) != 19:
            raise ValueError('Actuator order differs from targets19_names')
        self.ids = ids
        self.names = names
        self.wrist = env.robot.body_names.index('right_wrist_yaw_link')
        self.lower = env._ctrl_lo.detach().cpu().numpy().copy()
        self.upper = env._ctrl_hi.detach().cpu().numpy().copy()
        limits = env.robot.root_physx_view.get_dof_limits()
        hard = torch.as_tensor(limits)[:,ids].detach().cpu().numpy()
        self.hard_lower = hard[:,:,0].copy()
        self.hard_upper = hard[:,:,1].copy()
        for lo,hi in ((self.lower,self.upper),(self.hard_lower,self.hard_upper)):
            if (lo.shape!=(env.num_envs,19) or hi.shape!=lo.shape or
                    not np.isfinite([lo,hi]).all() or not (lo < hi).all()):
                raise ValueError('Invalid per-replica joint limits')
        self.frames = []
        self.contact_frames = []
        self.commands = [[] for _ in range(env.num_envs)]

    def pose(self,env):
        import torch
        data = env.robot.data
        return torch.cat((data.joint_pos[:,self.ids],
                          data.body_pos_w[:,self.wrist]-env.scene.env_origins,
                          data.body_quat_w[:,self.wrist]),dim=1)

    def before(self,env,exe):
        import torch
        self.pre = torch.cat((self.pose(env),exe),dim=1)

    def after(self,env):
        import torch
        # Same _get_rewards invocation as phase[t], before any environment reset.
        packed = torch.cat((self.pre,self.pose(env),env._rec_targets),dim=1)
        self.frames.append(packed.detach().cpu().numpy())
        matrix = env._item_contact_sensor.data.force_matrix_w
        assert matrix is not None and matrix.shape[1] == 1 and matrix.shape[2] >= 6
        fingers = matrix[:,0,1:6]
        self.threshold = float(env.cfg.contact_force_threshold)
        tips = env._finger_positions()
        center = env._obj_center()
        gates = env._gate_bool
        clean = gates['nbr_not_failed'] & gates['arm_free'] & ~env._tipped & ~env._dropped
        free = gates['in_air'] & gates['free_of_nbrs']
        packet = torch.cat((fingers.flatten(1), tips.flatten(1), center, clean[:,None], free[:,None]),1)
        self.contact_frames.append(packet.detach().cpu().numpy())

    def command(self,i,tick,chunk,repeats):
        command=np.concatenate((chunk['right_arm_q'][:4],chunk['fig6d_right'][:4]),axis=1)
        if repeats != 2 or command.shape!=(4,13) or not np.isfinite(command).all():
            raise ValueError('Unexpected six-SKU actor interface')
        self.commands[i].append((int(tick),np.repeat(command.astype(np.float32),2,axis=0)))

    def save(self,out,i,row,source,reset_seed,policy_seed):
        steps,cut=row['steps'],source['cut']
        if (row['env']!=i or row['env_episode']!=0 or row['source']!=source['start_id']
                or row['cut']!=cut or steps!=len(self.frames)):
            raise ValueError('Physical trace identity or length mismatch')
        values = np.stack([batch[i] for batch in self.frames])
        if values.shape!=(steps,90) or not np.isfinite(values).all():
            raise ValueError('Invalid physical sensor values')
        if not np.allclose(values[1:,:26],values[:-1,45:71],rtol=0,atol=2e-5):
            raise ValueError('Discontinuous pre/post pose')
        policy = np.full((steps,13),np.nan,dtype=np.float32)
        if [t for t,_ in self.commands[i]]!=list(range(cut,steps,8)):
            raise ValueError('Executed decision tick mismatch')
        for tick,commands in self.commands[i]:
            length=min(8,steps-tick)
            policy[tick:tick+length]=commands[:length]
        signals = np.stack([batch[i] for batch in self.contact_frames])
        assert signals.shape == (steps,35) and np.isfinite(signals).all()
        np.savez_compressed(out/f'contact_{i:02d}.npz', force=signals[:,:15].reshape(-1,5,3),
            tips=signals[:,15:30].reshape(-1,5,3), center=signals[:,30:33], allowed=signals[:,33].astype(bool),
            free=signals[:,34].astype(bool), threshold=self.threshold, start=row['source'])
        path = out/f'phase_{i:02d}.npz'
        with tempfile.NamedTemporaryFile(dir=out,suffix='.npz') as temp:
            np.savez(temp,version=1,tick=np.arange(steps),step_hz=50,sku=source['product'],
                     replica=int(i),source_id=row['source'],cut=int(cut),reset_seed=int(reset_seed),
                     policy_seed=int(policy_seed+i*1000000),joint_names=self.names,
                     wrist_body='right_wrist_yaw_link',wrist_frame='env-local xyz, world axes, wxyz',
                     q_before=values[:,:19],wrist_xyz_before=values[:,19:22],wrist_quat_before=values[:,22:26],
                     action19=values[:,26:45],q_after=values[:,45:64],wrist_xyz_after=values[:,64:67],
                     wrist_quat_after=values[:,67:71],applied_target=values[:,71:],
                     policy13=policy,policy_mask=np.arange(steps)>=cut,
                     joint_lower=self.lower[i],joint_upper=self.upper[i],
                     joint_hard_lower=self.hard_lower[i],joint_hard_upper=self.hard_upper[i])
            temp.flush()
            # Hard link publishes a fully written file, and rejects duplicate episodes.
            import os
            os.link(temp.name,path)


class OptionalRecorder:
    """On a diagnostic failure continue the unmodified training control loop."""
    def __init__(self,out,env,names,ids):
        self.recorder=None
        self.out=out
        try:
            if shutil.disk_usage(out).free < 2<<30:
                raise OSError('Less than 2 GiB free for training')
            self.recorder=PhaseRecorder(env,names,ids)
        except Exception as exc:
            self.disable(exc)

    def disable(self,exc):
        self.recorder=None
        raise RuntimeError(f'Required PPO telemetry unavailable in {self.out}: {exc}')

    def call(self,method,*args):
        if self.recorder is not None:
            try:
                getattr(self.recorder,method)(*args)
            except Exception as exc:
                self.disable(exc)


def install(folder):
    script = folder/'eval_octo_recorder.py'
    source = script.read_text()
    helper = folder/'phase_recorder.py'
    if 'env._phase_recorder = OptionalRecorder' in source:
        if helper.read_bytes()!=Path(__file__).read_bytes():
            raise ValueError('Installed phase recorder version differs')
        return
    anchors = [
        ('        phase_trace = [[] for _ in range(N)]',
         '''        from phase_recorder import OptionalRecorder
        env._phase_recorder = OptionalRecorder(out,env,handoff_names,handoff_ids)
        phase_trace = [[] for _ in range(N)]'''),
        ('                            if rows is not None:\n                                queues[i].extend(rows)',
         '''                            if args.paired_eval:
                                if rows is None or len(rows)!=8 or args.label_port:
                                    env._phase_recorder.disable('Unexpected actor command')
                                env._phase_recorder.call('command',i,req['physics_tick'],ch,rep_steps)
                            if rows is not None:
                                queues[i].extend(rows)'''),
        ('            obs, _, dones, _ = wrapped.step(exe)',
         '''            if args.paired_eval:
                env._phase_recorder.call('before',env,exe)
            obs, _, dones, _ = wrapped.step(exe)'''),
        ('        return rewards\n\n    @staticmethod',
         '''        if hasattr(self,'_phase_recorder'):
            self._phase_recorder.call('after',self)
        return rewards

    @staticmethod'''),
        ("                            trace=np.stack(quality[i])",
         """                            env._phase_recorder.call('save',out,int(i),outcome,play.rows[i],args.seed,args.policy_seed)
                            trace=np.stack(quality[i])""")]
    for old,new in anchors:
        if source.count(old)!=1:
            raise ValueError(f'Unrecognized prepared recorder at {old!r}')
        source=source.replace(old,new)
    compile(source,str(script),'exec')
    shutil.copyfile(__file__,helper)
    with tempfile.NamedTemporaryFile('w',dir=folder,delete=False) as temp:
        temp.write(source)
    Path(temp.name).chmod(script.stat().st_mode & 0o777)
    Path(temp.name).replace(script)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staged_recorder',type=Path)
    install(parser.parse_args().staged_recorder)
