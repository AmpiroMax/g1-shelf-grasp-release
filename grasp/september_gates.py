from types import SimpleNamespace
import torch
from isaaclab.utils.math import quat_rotate_inverse

PROFILES={k:SimpleNamespace(**v) for k,v in {'cola': {'arm_shelf_force': 1.0, 'contact_force_threshold': 0.5, 'nbr_shift_max': 0.05, 'nbr_tilt_max': 0.52, 'opp_min_span': 0.04, 'require_opposition': 1.0, 'shelf_contact_force': 0.5, 'success_ang_vel_max': 1.0, 'success_lift_hi': 0.12, 'success_lift_lo': 0.04, 'success_lin_vel_max': 0.3, 'success_nbr_force': 0.5, 'success_thumb_curl': 0.85, 'success_tilt': 0.26, 'wrap_min_bottom': 0.02}, 'barilla': {'arm_shelf_force': 1.0, 'contact_force_threshold': 0.5, 'nbr_shift_max': 0.05, 'nbr_tilt_max': 0.52, 'opp_min_span': 0.035, 'require_opposition': 1.0, 'shelf_contact_force': 0.5, 'success_ang_vel_max': 1.0, 'success_lift_hi': 0.12, 'success_lift_lo': 0.04, 'success_lin_vel_max': 0.3, 'success_nbr_force': 0.5, 'success_thumb_curl': 0.85, 'success_tilt': 0.26, 'wrap_min_bottom': 0.03}, 'milk': {'arm_shelf_force': 1.0, 'contact_force_threshold': 0.5, 'nbr_shift_max': 0.05, 'nbr_tilt_max': 0.52, 'opp_min_span': 0.035, 'require_opposition': 1.0, 'shelf_contact_force': 0.5, 'success_ang_vel_max': 1.0, 'success_lift_hi': 0.13, 'success_lift_lo': 0.04, 'success_lin_vel_max': 0.3, 'success_nbr_force': 0.5, 'success_thumb_curl': 0.85, 'success_tilt': 0.26, 'wrap_min_bottom': 0.025}, 'oreo': {'arm_shelf_force': 1.0, 'contact_force_threshold': 0.5, 'nbr_shift_max': 0.05, 'nbr_tilt_max': 0.52, 'opp_min_span': 0.03, 'require_opposition': 1.0, 'shelf_contact_force': 0.5, 'success_ang_vel_max': 1.0, 'success_lift_hi': 0.12, 'success_lift_lo': 0.04, 'success_lin_vel_max': 0.3, 'success_nbr_force': 0.5, 'success_thumb_curl': 0.85, 'success_tilt': 0.26, 'wrap_min_bottom': 0.025}, 'havregryn': {'arm_shelf_force': 1.0, 'contact_force_threshold': 0.5, 'nbr_shift_max': 0.05, 'nbr_tilt_max': 0.52, 'opp_min_span': 0.04, 'require_opposition': 1.0, 'shelf_contact_force': 0.5, 'success_ang_vel_max': 1.0, 'success_lift_hi': 0.13, 'success_lift_lo': 0.04, 'success_lin_vel_max': 0.3, 'success_nbr_force': 0.5, 'success_thumb_curl': 0.85, 'success_tilt': 0.26, 'wrap_min_bottom': 0.025}, 'nutella': {'arm_shelf_force': 1.0, 'contact_force_threshold': 0.5, 'nbr_shift_max': 0.05, 'nbr_tilt_max': 0.52, 'opp_min_span': 0.03, 'require_opposition': 0, 'shelf_contact_force': 0.5, 'success_ang_vel_max': 1.0, 'success_lift_hi': 0.1, 'success_lift_lo': 0.02, 'success_lin_vel_max': 0.3, 'success_nbr_force': 0.5, 'success_thumb_curl': 0.85, 'success_tilt': 0.26, 'wrap_min_bottom': 0.02}}.items()}

def gates(self,sku):
    cfg=PROFILES[sku]
    contacts=self._item_contact_matrix()[:,1:6]>cfg.contact_force_threshold
    lift=self._obj_pos()[:,2]-self._settle_z
    tilt=self._obj_tilt()
    if cfg.wrap_min_bottom > 0.0:
        # ОБХВАТ, а не подковыривание: контакт пальца ниже wrap_min_bottom
        # от дна объекта (подсунут под дно) хватом не считается
        fp = self._finger_positions()
        q = self._obj_quat()
        c = self._obj_center()
        pz = quat_rotate_inverse(
            q.unsqueeze(1).expand(-1, 5, -1).reshape(-1, 4),
            (fp - c.unsqueeze(1)).reshape(-1, 3)
        ).reshape(self.num_envs, 5, 3)[..., 2]
        contacts = contacts & (pz > (-self._half_dims_t[2]
                                     + cfg.wrap_min_bottom))
    n_contacts = contacts.sum(dim=-1).float()
    valid_grasp = contacts[:, 0] & (contacts.sum(dim=-1) >= 3)
    opposition = torch.ones_like(valid_grasp)
    if cfg.require_opposition:
        tips = self._finger_positions()                  # (N,5,3) кончики
        c = self._obj_center()                           # (N,3)
        oth = contacts[:, 1:].float()                    # (N,4)
        k = oth.sum(dim=-1, keepdim=True).clamp(min=1.0)
        p_oth = (tips[:, 1:] * oth.unsqueeze(-1)).sum(dim=1) / k
        v_t = tips[:, 0] - c
        v_o = p_oth - c
        # объект МЕЖДУ большим пальцем и остальными: векторы из центра
        # смотрят в разные стороны, и раствор достаточный
        span = (tips[:, 0] - p_oth).norm(dim=-1)
        opp_thumb = (((v_t * v_o).sum(dim=-1) < 0.0)
                     & (span > cfg.opp_min_span)
                     & (oth.sum(dim=-1) > 0))
        # ЛАДОННЫЙ обхват: для крупных объектов палец против пальца не
        # сходится, зато объект зажат между ЛАДОНЬЮ и кончиками. Кулак,
        # прижатый сбоку, этим не проходит: там ладонь и кончики с одной
        # стороны объекта.
        n_all = contacts.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        p_all = (tips * contacts.float().unsqueeze(-1)).sum(dim=1) / n_all
        v_p = self._hand_pos() - c
        opp_palm = (((v_p * (p_all - c)).sum(dim=-1) < 0.0)
                    & ((self._hand_pos() - p_all).norm(dim=-1)
                       > cfg.opp_min_span)
                    & (contacts.float().sum(dim=-1) > 0))
        opposition = opp_thumb | opp_palm
        valid_grasp = valid_grasp & opposition
    _up = quat_rotate_inverse(self._obj_quat(), torch.tensor(
        [0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3))
    _wn = _up[:, :2] / _up[:, :2].norm(dim=-1, keepdim=True).clamp(min=1e-6)
    _arm = (self._half_dims_t[0] * _wn[:, 0].abs()
            + self._half_dims_t[1] * _wn[:, 1].abs())
    lift_eff = lift - _arm * torch.sin(tilt)
    _tc = self._finger_joint_cols[0]
    _qt = self.robot.data.joint_pos[:, self._hand_ids][:, _tc]
    thumb_curl = (_qt.abs()
                  / self._closed_pose[_tc].abs().clamp(min=1e-6)).mean(dim=-1)
    thumb_ok = thumb_curl < cfg.success_thumb_curl
    # рука (плечо/локоть/запястье) не опирается на полку — держим на весу
    arm_touch = self._arm_shelf_force() > cfg.arm_shelf_force


    pos,quat,_ = self._nbr_state()
    r33 = 1.0 - 2.0*(quat[...,1]**2+quat[...,2]**2)
    shift = (pos[...,:2]-self._canon_nbr[:,:,:2]).norm(dim=-1)
    bad = ((r33.clamp(-1.,1.).acos()>cfg.nbr_tilt_max)|(shift>cfg.nbr_shift_max)).any(dim=1)
    if not hasattr(self,'_september_neighbor_failed'):
        self._september_neighbor_failed=torch.zeros_like(bad)
    self._september_neighbor_failed &= self.episode_length_buf>1
    self._september_neighbor_failed |= bad
    nbr_ok=~self._september_neighbor_failed
    in_air=self._shelf_contact()<cfg.shelf_contact_force
    free_of_nbrs=self._nbr_support()<cfg.success_nbr_force
    lin_vel=self._obj_lin_vel().norm(dim=-1)
    ang_vel=self._obj_ang_vel().norm(dim=-1)
    gates = {
        "valid_grasp": valid_grasp,
        "in_air": in_air,
        "nbr_not_failed": nbr_ok,
        "free_of_nbrs": free_of_nbrs,
        "thumb_ok": thumb_ok,
        "arm_free": ~arm_touch,
        "lift_above_lo": lift_eff >= cfg.success_lift_lo,
        "lift_below_hi": lift_eff <= cfg.success_lift_hi,
        "lin_vel_ok": lin_vel < cfg.success_lin_vel_max,
        "ang_vel_ok": ang_vel < cfg.success_ang_vel_max,
        "tilt_ok": tilt < cfg.success_tilt,
    }
    return torch.stack(tuple(gates.values()),dim=1)
