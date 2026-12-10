"""Fixed-stance IK executor for a single model-proposed wrist pose and retargeted finger pose."""
from pathlib import Path
import os,sys,json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from isaaclab.controllers import DifferentialIKController,DifferentialIKControllerCfg
from isaaclab.utils.math import matrix_from_quat,subtract_frame_transforms
sys.path.insert(0,str(Path(os.environ['GRASP_ROOT'])/'legacy'))
from dexgraspnet2_policy import grasp_to_inspire_wrist,leap_joints_to_inspire

class DexArm:
    def __init__(self,env):
        self.env=env;self.tick=0;robot=env.robot;self.wrist_trace=[];self.trace_wrist_id=robot.find_bodies(['right_wrist_yaw_link'])[0][0]
        self.body=env._hand_body_id
        self.arm=[*map(int,env._shoulder_ids),*map(int,env._ctrl_arm_ids)]
        self.cols=self.arm if robot.is_fixed_base else [j+6 for j in self.arm]
        self.jbody=self.body-1 if robot.is_fixed_base else self.body
        self.p0=robot.data.body_pos_w[:,self.body].clone()
        self.q0=robot.data.body_quat_w[:,self.body].clone()
        self.f0=env._joint_targets[:,7:].clone()
        assert self.f0.shape==(env.num_envs,12)
        ps=[];qs=[];fs=[];chosen=[]
        data=Path(os.environ['DEX_OUT'])
        for i in range(env.num_envs):
            name=os.environ['DEX_SCENE']+f'_{i}.npz'
            with np.load(data/'proposals'/name) as z,np.load(data/'clouds'/name) as pc:
                rank=0;feasible=None
                if os.environ.get('DEX_SELECTION')=='front':
                    # Use physical clearance and the open side of the shelf for the wrist center.
                    # Candidate order is fixed by the network. No feedback from test rollouts.
                    wrists=z['trans']+z['rot']@np.array([0.,0.,-.06])
                    mask=(wrists[:,0]<0)&(wrists[:,2]>=.01)&(np.abs(wrists[:,1])<=.12)
                    feasible=int(mask.sum())
                    if feasible:rank=int(np.flatnonzero(mask)[0])
                chosen.append(dict(replica=i,rank_zero_based=rank,feasible_count=feasible))
                g={k:z[k][rank] for k in ['rot','trans','joints']}
                p,r=grasp_to_inspire_wrist(g,pc['origin'])
            ps.append(p);qs.append(Rotation.from_matrix(r).as_quat()[[3,0,1,2]])
            fs.append(leap_joints_to_inspire(g['joints']))
        if os.environ.get("DEX_OUT"):
            (Path(os.environ["DEX_OUT"])/"candidates.json").write_text(json.dumps(chosen))
        def tensor(values):return torch.as_tensor(np.array(values),dtype=self.p0.dtype,device=env.device)
        self.p=tensor(ps)+env.scene.env_origins;self.q=tensor(qs);self.f=tensor(fs)
        self.ik=DifferentialIKController(DifferentialIKControllerCfg(command_type='pose',use_relative_mode=False,ik_method='dls'),num_envs=env.num_envs,device=env.device)
    def step(self):
        e=self.env;t=self.tick;self.tick+=1
        def ramp(i,j):
            a=min(1.,max(0.,(t-i)/(j-i)));return a*a*(3-2*a)
        u=ramp(0,48);p=self.p0*(1-u)+self.p*u
        p[:,0]-=.055*u*(1-ramp(48,72))
        p[:,2]+=.065*ramp(105,135)
        p[:,0]-=.22*ramp(135,200)
        # Shortest quaternion arc, normalized interpolation to the fixed proposal.
        q1=torch.where((self.q0*self.q).sum(1,keepdim=True)<0,-self.q,self.q)
        q=torch.nn.functional.normalize(self.q0*(1-u)+q1*u,dim=1)
        robot=e.robot;rp,rq=robot.data.root_pos_w,robot.data.root_quat_w
        self.wrist_trace.append(torch.cat([
            p-e.scene.env_origins,robot.data.body_pos_w[:,self.body]-e.scene.env_origins,
            robot.data.body_pos_w[:,self.trace_wrist_id]-e.scene.env_origins,
            robot.data.body_quat_w[:,self.trace_wrist_id]],dim=1).detach())
        tp,tq=subtract_frame_transforms(rp,rq,p,q)
        self.ik.set_command(torch.cat([tp,tq],1))
        cur,rot=subtract_frame_transforms(rp,rq,robot.data.body_pos_w[:,self.body],robot.data.body_quat_w[:,self.body])
        jac=robot.root_physx_view.get_jacobians()[:,self.jbody,:,:][:,:,self.cols]
        inv=matrix_from_quat(rq).transpose(1,2)
        arm=self.ik.compute(cur,rot,torch.cat([inv@jac[:,:3],inv@jac[:,3:]],1),robot.data.joint_pos[:,self.arm])
        if not hasattr(self, "close_tick"):
            self.close_tick = torch.full((e.num_envs,), 65, dtype=torch.long, device=e.device)
        if os.environ["CLOSURE_RULE"] == "near" and t < 65:
            distance = e._finger_surface_dist(e._finger_positions()).amin(dim=1)
            trigger = (distance <= .02) & (self.close_tick == 65)
            self.close_tick = torch.where(trigger, t, self.close_tick)
        age = ((t-self.close_tick)/38.).clamp(0,1)
        close = (age*age*(3-2*age))[:,None]
        if os.environ["CLOSURE_RULE"] == "fixed":
            close = ramp(65,103)
        else:
            close = torch.where((self.close_tick == 65)[:,None], ramp(65,103), close)
        hand=self.f0*(1-close)+self.f*close
        return ((torch.cat([arm,hand],1)-e._joint_targets)/e._action_scale).clamp(-1,1)
