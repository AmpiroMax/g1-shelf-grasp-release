"""Log the finish at 50 Hz and project it into the real head-camera frame for display."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from home_finish import flags, RADIUS, TICKS, palm_center, PALM_REFERENCE, SHELF_SHIFT


def make_projection(home, wrist, pos, quat, K, width, height, radius=RADIUS):
    rot=Rotation.from_quat(np.asarray(quat)[[1,2,3,0]]).inv()
    center, hand=rot.apply(np.stack((home-pos,wrist-pos)))
    K=np.diag([320/width,240/height,1.])@K
    def pixels(x):
        if np.any(x[:,2]<=.001):return []
        uv=x@K.T
        return np.round(uv[:,:2]/uv[:,2:3],2).tolist()
    length=np.linalg.norm(center)
    if length<=radius:return [],pixels(hand[None,:])
    axis=center/length
    v=np.cross(axis,[1,0,0] if abs(axis[0])<.9 else [0,1,0]);v/=np.linalg.norm(v)
    angle=np.linspace(0,2*np.pi,48,endpoint=False)
    ring=np.cos(angle)[:,None]*v+np.sin(angle)[:,None]*np.cross(axis,v)
    circle=center*(1-(radius/length)**2)+radius*np.sqrt(1-(radius/length)**2)*ring
    return pixels(circle),pixels(hand[None,:])


class Tracker:
    def __init__(self,env,cuts):
        self.body=env.robot.body_names.index('right_wrist_yaw_link')
        self.home=(env.robot.data.body_pos_w[:,self.body]-env.scene.env_origins).detach().cpu().double().numpy().copy()
        self.home=palm_center(self.home,env.robot.data.body_quat_w[:,self.body].detach().cpu().numpy()) + SHELF_SHIFT
        self.cuts=np.asarray(cuts)
        self.streak=np.zeros(len(cuts),dtype=int)
        self.prev_obj=None
        self.frames=[{} for _ in cuts]

    def observe(self,probe,selected,ticks):
        cam=probe.cams['head']
        pos=(cam.data.pos_w-probe.env.scene.env_origins).detach().cpu().numpy()
        quat=cam.data.quat_w_ros.detach().cpu().numpy()
        K=cam.data.intrinsic_matrices.detach().cpu().numpy()
        wrists=(probe.robot.data.body_pos_w[:,self.body]-probe.env.scene.env_origins).detach().cpu().numpy()
        wrists=palm_center(wrists,probe.robot.data.body_quat_w[:,self.body].detach().cpu().numpy())
        for i in selected:
            polygon,point=make_projection(self.home[i],wrists[i],pos[i],quat[i],K[i],cam.cfg.width,cam.cfg.height)
            self.frames[i][int(ticks[i])]=dict(polygon=polygon,point=point,dist=float(np.linalg.norm(wrists[i]-self.home[i])),
                                               streak=int(self.streak[i]), offset=(wrists[i]-self.home[i]).tolist())

    def after(self,env,physics,held,ticks,active):
        values=env._phase_recorder.recorder.frames[-1]
        obj=physics[:,:7].astype(float)
        _,ready=flags(self.home,palm_center(values[:,64:67],values[:,67:71]),palm_center(values[:,19:22],values[:,22:26]),
                      obj,self.prev_obj if self.prev_obj is not None else obj,np.asarray(held,bool))
        self.prev_obj=obj.copy()
        ready &= active & (ticks>=self.cuts) & (ticks>0)
        self.streak=np.where(ready,self.streak+1,0)
        return self.streak==TICKS

    def save(self,out,i,row):
        (out/f'home_view_{i:02}.json').write_text(json.dumps(dict(source=row['source'],slot=int(i),radius=RADIUS,
            reference=PALM_REFERENCE,shift_m=SHELF_SHIFT.tolist(),center=self.home[i].tolist(),steps=int(row['steps']),home10=bool(row['home10']),frames=self.frames[i]),allow_nan=False))
