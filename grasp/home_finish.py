"""Return the grasped target to the palm finish region. Coordinates are environment-local metres."""
from pathlib import Path
import json
import numpy as np

RADIUS = .07
# Shelf depth increases along scene-local +X (extraction moves toward -X).
SHELF_SHIFT = np.array([.025, 0., 0.])
TICKS = 10
HZ = 50
LINEAR = .15
ANGULAR = 1.
POTENTIAL_PER_METRE = 10.
# Midpoint of the right_hand_base_link mesh bounds in right_wrist_yaw_link axes,
# computed from the G1 Inspire USD. The palm is attached by a fixed joint.
PALM_OFFSET = np.array([.11227329635, -.00298956628, -.00202536227])
PALM_REFERENCE = 'right_palm_mesh_center_v1'


def palm_center(xyz, wxyz):
    q = np.asarray(wxyz, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    twice_cross = 2*np.cross(q[..., 1:], PALM_OFFSET)
    return xyz + PALM_OFFSET + q[..., :1]*twice_cross + np.cross(q[..., 1:], twice_cross)


def flags(home, wrist, previous_wrist, obj, previous_obj, held, radius=RADIUS):
    distance = np.linalg.norm(wrist-home, axis=-1)
    wrist_speed = HZ*np.linalg.norm(wrist-previous_wrist, axis=-1)
    speed = HZ*np.linalg.norm(obj[..., :3]-previous_obj[..., :3], axis=-1)
    # Sign-invariant chord length gives the shortest angular step, including reversals.
    q, prev = obj[..., 3:7], previous_obj[..., 3:7]
    q = q/np.linalg.norm(q, axis=-1, keepdims=True)
    prev = prev/np.linalg.norm(prev, axis=-1, keepdims=True)
    chord = np.minimum(np.linalg.norm(q-prev,axis=-1), np.linalg.norm(q+prev,axis=-1))
    spin = 4*HZ*np.arcsin(np.clip(chord/2, 0, 1))
    ready = held & (distance<=radius) & (wrist_speed<=LINEAR) & (speed<=LINEAR) & (spin<=ANGULAR)
    return distance, ready


def measure(folder, slot, spec):
    with np.load(folder/f'phase_{slot:02}.npz') as side, np.load(folder/f'trace_{slot:02}.npz') as tr:
        assert str(side['source_id'])==spec['start_id'] and int(side['step_hz'])==HZ
        before=side['wrist_xyz_before'].astype(float)
        wrist=side['wrist_xyz_after'].astype(float)
        view = folder/f'home_view_{slot:02}.json'
        geometry = json.loads(view.read_bytes()) if view.is_file() else {}
        if geometry.get('reference') == PALM_REFERENCE:
            before = palm_center(before, side['wrist_quat_before'])
            wrist = palm_center(wrist, side['wrist_quat_after'])
        obj=tr['physics50'][:,:7].astype(float)
        held=tr['held'].astype(bool)
        np.testing.assert_array_equal(held,tr['phase'][:,1:3].all(1))
    assert np.isfinite(wrist).all() and np.isfinite(obj).all()
    center = before[0] + np.asarray(geometry.get('shift_m',[0.,0.,0.]))
    if geometry:
        np.testing.assert_allclose(center,geometry['center'],atol=2e-5,rtol=0)
    dist,ready=flags(center,wrist,before,obj,np.concatenate((obj[:1],obj[:-1])),held,radius=geometry.get('radius',.05))
    cut=spec['cut']; ready[:max(1,cut)]=False
    streak=np.zeros(len(held),dtype=int)
    for t in range(max(1,cut),len(held)):
        if ready[t]:streak[t]=1+streak[t-1]
    hits=np.flatnonzero(streak>=TICKS)
    return before,wrist,held,dist,streak,int(hits[0]) if len(hits) else None


def field_rewards(distance, held, lifted, cut):
    """Signed wrist potential differences from first confirmed lift in each grasp."""
    potential = -POTENTIAL_PER_METRE * np.asarray(distance, dtype=float)
    rewards = np.zeros_like(potential)
    engaged = False
    anchor = None
    for t, phi in enumerate(potential):
        if not held[t]:
            # Releasing and returning with an empty hand cannot earn a second carry reward.
            if t >= cut and anchor is not None:
                rewards[t] = -max(0., potential[t-1] - anchor)
            engaged = False
            anchor = None
            continue
        if not engaged:
            if lifted[t]:
                engaged = True
                if t >= cut:
                    anchor = phi
            continue
        if t >= cut:
            if anchor is None:
                anchor = potential[t-1]  # Expert has already lifted the object at handoff.
            rewards[t] = phi - potential[t-1]
    return rewards


def episode(row,spec,folder):
    from learner import episode as original
    # Retain the validated handoff-admission test, including the target pose and held state.
    _,valid,_,_=original(row,dict(spec,hold_ticks=30),folder)
    if not valid:return [],False,False,0
    _,_,held,distance,streak,hit=measure(folder,row['env'],spec)
    cut=row['cut']
    if hit==row['steps']-1 and row.get('neighbor_fell'):hit=None
    assert len(held)==row['steps'] and (hit is not None)==row['home10']
    if hit is not None:assert hit+1==row['steps']
    with np.load(folder/f"trace_{row['env']:02}.npz") as tr:
        ph=tr['phase']
        features=np.stack((.25*np.clip(1-ph[:,0]/.15,0,1),ph[:,1],2*ph[:,1:4].all(1)),axis=1)
    peak=np.maximum.accumulate(np.vstack((np.zeros(3),features)),axis=0)
    rewards=np.diff(peak,axis=0).sum(axis=1)[cut:]
    gains=field_rewards(distance,held,ph[:,1:4].all(axis=1),cut)
    rewards+=gains[cut:]
    rewards[-1]+=-2*int(row['drop'])-float(spec['neighbor_penalty'])*int(row['nbr'])
    geometry=json.loads((folder/f"home_view_{row['env']:02}.json").read_bytes())
    data=dict(radius_m=geometry['radius'],shift_m=geometry.get('shift_m',[0.,0.,0.]),hold_ticks=TICKS,home10=bool(hit is not None),best_ticks=int(streak.max()),
              progress_reward=float(gains.sum()),finish_bonus=0.,field_per_m=POTENTIAL_PER_METRE)
    (folder/f"home_reward_{row['env']:02}.json").write_text(json.dumps(data))
    return rewards,True,hit is not None,int(streak.max())
