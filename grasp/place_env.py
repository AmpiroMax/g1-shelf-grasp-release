"""place_shelf: поставить объект из позы переноски на доску, отпустить и убрать кисть.

Старт -- состояние из банка поз переноски (tools/make_carry_bank.py, позже -- концы эпизодов pick):
объект в кисти и вынут из полки, его место на доске свободно, соседи стоят. Цель -- то же место
(каноническая поза объекта в сцене). Та же фикс-сцена, те же 19 действий, что у pick.

Предикат успеха (держится place_ready_ticks тиков):
  объект стоит на доске (контакт с полкой), центр в зоне цели (goal_tol_xy), наклон < place_tilt_max;
  кисть отпустила: сила каждого пальца на объект < release_force;
  кисть отведена от объекта на retract_min дальше, чем была в хвате на старте;
  объект неподвижен; соседи целы.
Конец эпизода: успех, объект уронен (не в кисти и не на доске, ниже доски или далеко от кисти),
опрокинут, сбит сосед, таймаут.

Наблюдения: 146 от pick + блок цели (6): цель относительно объекта (мир) и относительно ладони.
"""
import grasp_paths as _GP  # noqa: E402

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_rotate_inverse

from scene_env import NUM_OBS_SCENE, SceneGraspEnv, SceneGraspEnvCfg

NUM_OBS_PLACE = NUM_OBS_SCENE + 6


@configclass
class PlaceShelfEnvCfg(SceneGraspEnvCfg):
    carry_bank: str = ""              # .npz из make_carry_bank.py (путь или имя в $OUT_ROOT/carry_banks)
    bank_sequential: int = 0          # 1: состояния банка по кругу (детерминированная оценка), 0: случайно
    # цель: "slot" -- пустое место объекта на доске; "basket" -- статичная корзина (паритет v1 Pick to basket)
    place_target: str = "slot"
    basket_dx: float = 0.20            # м: центр корзины по x (env-локально; передний край полки ~0.30)
    basket_dy: float = -0.26           # м: центр по y относительно базы робота (минус -- вправо)
    basket_floor_z: float = 0.74       # м: верх дна
    basket_inner_x: float = 0.18       # м: внутренний размер по x
    basket_inner_y: float = 0.22       # м: по y
    basket_wall_h: float = 0.10        # м: высота стенок над дном
    basket_wall_t: float = 0.008       # м: толщина стенок и дна
    episode_length_s = 7.0
    goal_tol_xy: float = 0.03         # м
    place_tilt_max: float = 0.26      # рад (15 град)
    release_force: float = 0.5        # Н на палец
    retract_min: float = 0.08         # м сверх дистанции ладонь-объект в хвате
    place_ready_ticks: int = 30
    support_force: float = 1.0        # Н: объект опирается на полку
    still_lin: float = 0.05           # м/с
    still_ang: float = 0.5            # рад/с
    # награды
    rew_goal_progress: float = 4.0    # за сокращение расстояния объект-цель (на 1 см)
    rew_supported: float = 1.0        # объект стоит на доске в зоне цели, ровно
    rew_release: float = 1.0          # ... и пальцы отпустили
    rew_retract_progress: float = 3.0 # ... и кисть уходит (на 1 см)
    rew_place_success: float = 100.0
    pen_place_drop: float = -20.0
    pen_place_tip: float = -10.0
    pen_place_nbr: float = -6.0
    pen_place_armshelf: float = -1.0
    pen_place_time: float = -0.05
    pen_place_action_rate: float = -0.005

    def __post_init__(self):
        super().__post_init__()
        self.observation_space = NUM_OBS_PLACE
        # старт не из якоря и не из стартовой позы pick -- из банка
        self.curr_frac = 0.0
        self.lift_curr_frac = 0.0
        self.robot_yaw_range = 0.0
        self.robot_pos_range = 0.0
        if self.place_target == "basket" and self.robot_y is not None:
            # корзина = дно + 4 стенки, статичные коллайдеры (без тела), серые
            cx, cy = self.basket_dx, self.robot_y + self.basket_dy
            fz, ix, iy, h, t = (self.basket_floor_z, self.basket_inner_x, self.basket_inner_y,
                                self.basket_wall_h, self.basket_wall_t)
            parts = {
                "floor": ((ix + 2 * t, iy + 2 * t, t), (cx, cy, fz - t / 2)),
                "wall_xn": ((t, iy + 2 * t, h), (cx - ix / 2 - t / 2, cy, fz + h / 2)),
                "wall_xp": ((t, iy + 2 * t, h), (cx + ix / 2 + t / 2, cy, fz + h / 2)),
                "wall_yn": ((ix, t, h), (cx, cy - iy / 2 - t / 2, fz + h / 2)),
                "wall_yp": ((ix, t, h), (cx, cy + iy / 2 + t / 2, fz + h / 2)),
            }
            for name, (size, pos) in parts.items():
                setattr(self.scene, f"basket_{name}", AssetBaseCfg(
                    prim_path="{ENV_REGEX_NS}/basket_" + name,
                    spawn=sim_utils.CuboidCfg(
                        size=size, collision_props=sim_utils.CollisionPropertiesCfg(),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.42))),
                    init_state=AssetBaseCfg.InitialStateCfg(pos=pos)))
            self._basket_center = (cx, cy, fz)


class PlaceShelfEnv(SceneGraspEnv):
    cfg: PlaceShelfEnvCfg

    def __init__(self, cfg: PlaceShelfEnvCfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        dev, n = self.device, self.num_envs
        p = _GP.resolve_data(cfg.carry_bank)
        if not p.exists():
            p = _GP.OUT_ROOT / "carry_banks" / cfg.carry_bank
        assert p.exists(), f"нет банка поз переноски: {cfg.carry_bank}"
        b = np.load(p)
        self._bank = {k: torch.tensor(b[k], dtype=torch.float32, device=dev)
                      for k in ("root", "joint_pos", "targets", "obj")}
        print(f"[place_env] банк поз переноски: {p} ({self._bank['obj'].shape[0]} состояний)", flush=True)
        self._goal = torch.zeros(n, 3, device=dev)
        self._grip_dist0 = torch.zeros(n, device=dev)
        self._prev_goal_d = torch.zeros(n, device=dev)
        self._prev_away = torch.zeros(n, device=dev)
        self._place_t = torch.zeros(n, device=dev)
        self._placed_ever = torch.zeros(n, dtype=torch.bool, device=dev)

    # --------------------------------------------------------------
    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = env_ids.to(self.device)
        if hasattr(self, "_ep_outcomes"):
            # исход place пишем сами: (успех, уронил, поставил хоть раз, успех)
            s = self._success[env_ids].cpu(); d = self._dropped[env_ids].cpu()
            pl = self._placed_ever[env_ids].cpu()
            for i in range(len(env_ids)):
                self._ep_outcomes.append((float(s[i]), float(d[i]), float(pl[i]), float(s[i])))
            outcomes, self._ep_outcomes = self._ep_outcomes, []
        super()._reset_idx(env_ids)                 # канон сцены, буферы pick; руку перепишем
        if hasattr(self, "_ep_outcomes") and "outcomes" in locals():
            self._ep_outcomes = outcomes
        n, dev = len(env_ids), self.device
        org = self.scene.env_origins[env_ids]
        B = self._bank["obj"].shape[0]
        if self.cfg.bank_sequential:
            c = getattr(self, "_bank_cursor", 0)
            k = (c + torch.arange(n, device=dev)) % B
            self._bank_cursor = int((c + n) % B)
        else:
            k = torch.randint(0, B, (n,), device=dev)
        root = self._bank["root"][k].clone(); root[:, :3] += org
        self.robot.write_root_pose_to_sim(root, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
        jp = self._bank["joint_pos"][k]
        self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=env_ids)
        tg = self._bank["targets"][k]
        self._joint_targets[env_ids] = tg
        full = jp.clone(); full[:, self._act_ids] = tg
        self.robot.set_joint_position_target(full, env_ids=env_ids)
        op = self._bank["obj"][k].clone(); op[:, :3] += org
        self.item.write_root_pose_to_sim(op, env_ids=env_ids)
        self.item.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
        if self.cfg.place_target == "basket":
            # цель -- центр дна корзины (позиция корня объекта: у ассетов RBM корень у дна)
            cx, cy, fz = self.cfg._basket_center
            self._goal[env_ids] = torch.tensor([cx, cy, fz + 0.005], device=dev)
        else:
            # цель -- каноническое место объекта на доске
            self._goal[env_ids] = self._canon_item[env_ids, :3]
        obj = self._bank["obj"][k, :3]
        self._prev_goal_d[env_ids] = (self._goal[env_ids] - obj).norm(dim=-1)
        self._grip_dist0[env_ids] = -1.0            # снимем на первом шаге (ладонь ещё не пересчитана)
        self._prev_away[env_ids] = 0.0
        self._place_t[env_ids] = 0.0
        self._placed_ever[env_ids] = False
        self._was_lifted[env_ids] = True            # объект в руке с самого начала

    # --------------------------------------------------------------
    def _get_observations(self) -> dict:
        out = super()._get_observations()
        pq = self._palm_quat()
        obj = self._obj_pos()
        g_obj = self._goal - obj
        g_hand = quat_rotate_inverse(pq, self._goal - self._hand_pos())
        blk = torch.nan_to_num(torch.cat([g_obj, g_hand], dim=-1), nan=0.0)
        out["policy"] = torch.cat([out["policy"], blk], dim=-1)
        return out

    # --------------------------------------------------------------
    def _place_state(self):
        cfg = self.cfg
        obj, hand = self._obj_pos(), self._hand_pos()
        dist_oh = (obj - hand).norm(dim=-1)
        first = self._grip_dist0 < 0
        self._grip_dist0 = torch.where(first, dist_oh, self._grip_dist0)
        err_xy = (obj[:, :2] - self._goal[:, :2]).norm(dim=-1)
        tilt = self._obj_tilt()
        if cfg.place_target == "basket":
            # в корзине: центр объекта внутри внутреннего объёма (по xy с запасом на радиус, по z -- над дном
            # и не выше стенок + половина объекта); опору на дно отдельным датчиком не меряем -- «лежит»
            # обеспечивает условие неподвижности в предикате успеха
            c = self._obj_center()
            cx, cy, fz = cfg._basket_center
            inside = ((c[:, 0] - cx).abs() < cfg.basket_inner_x / 2) & ((c[:, 1] - cy).abs() < cfg.basket_inner_y / 2) \
                & (c[:, 2] > fz) & (c[:, 2] < fz + cfg.basket_wall_h + float(self._half_dims_t[2]))
            supported = inside
            on_goal = inside
        else:
            supported = self._shelf_contact() > cfg.support_force
            on_goal = supported & (err_xy < cfg.goal_tol_xy) & (tilt < cfg.place_tilt_max)
        finger_f = self._item_contact_matrix()[:, 1:6]
        released = (finger_f < cfg.release_force).all(dim=-1)
        away = (dist_oh - self._grip_dist0).clamp(min=0.0)
        retracted = away > cfg.retract_min
        still = (self._obj_lin_vel().norm(dim=-1) < cfg.still_lin) & (self._obj_ang_vel().norm(dim=-1) < cfg.still_ang)
        held = self._valid_grasp(self._finger_contacts())
        return dict(obj=obj, dist_oh=dist_oh, err_xy=err_xy, supported=supported, tilt=tilt, on_goal=on_goal,
                    released=released, away=away, retracted=retracted, still=still, held=held)

    def _get_rewards(self) -> torch.Tensor:
        cfg = self.cfg
        s = self._place_state()
        goal_d = (self._goal - s["obj"]).norm(dim=-1)
        r_prog = cfg.rew_goal_progress * ((self._prev_goal_d - goal_d) / 0.01).clamp(-1.0, 1.0) \
            * (~s["released"] | ~s["on_goal"]).float()
        self._prev_goal_d = goal_d
        r_sup = cfg.rew_supported * s["on_goal"].float()
        r_rel = cfg.rew_release * (s["on_goal"] & s["released"]).float()
        gain = ((s["away"] - self._prev_away) / 0.01).clamp(-1.0, 1.0)
        r_ret = cfg.rew_retract_progress * gain * (s["on_goal"] & s["released"]).float()
        self._prev_away = s["away"]
        self._placed_ever |= s["on_goal"]

        ready = s["on_goal"] & s["released"] & s["retracted"] & s["still"] & ~self._nbr_failed
        self._place_t = torch.where(ready, self._place_t + 1.0, torch.zeros_like(self._place_t))
        new_success = (self._place_t >= cfg.place_ready_ticks) & ~self._success
        self._success |= new_success
        r_succ = cfg.rew_place_success * new_success.float()

        r_drop = cfg.pen_place_drop * getattr(self, "_drop_new", torch.zeros_like(r_succ)).float()
        r_tip = cfg.pen_place_tip * self._tipped.float()
        r_nbr = cfg.pen_place_nbr * self._nbr_failed_new.float()
        r_arm = cfg.pen_place_armshelf * (self._arm_shelf_force() > cfg.arm_shelf_force).float()
        r_act = cfg.pen_place_action_rate * ((self.actions - self._prev_action) ** 2).sum(dim=-1)
        r_time = torch.full_like(r_succ, cfg.pen_place_time)
        terms = (r_prog, r_sup, r_rel, r_ret, r_succ, r_drop, r_tip, r_nbr, r_arm, r_act, r_time)
        bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for t in terms:
            bad |= torch.isnan(t) | torch.isinf(t)
        bad |= torch.isnan(s["obj"]).any(dim=-1)
        self._bad_physics = bad
        clip = float(cfg.reward_term_clip)
        fin = lambda t: torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).clamp(-clip, clip)
        reward = torch.where(bad, torch.zeros_like(r_succ), sum(fin(t) for t in terms))
        self.extras["bad_physics"] = bad
        self.extras["nan_truncate_lookback"] = int(cfg.nan_truncate_lookback)
        log = {
            "Reward/goal_progress": fin(r_prog).mean(), "Reward/supported": fin(r_sup).mean(),
            "Reward/release": fin(r_rel).mean(), "Reward/retract": fin(r_ret).mean(),
            "Reward/success": fin(r_succ).mean(), "Reward/drop_pen": fin(r_drop).mean(),
            "Metrics/goal_dist_m": goal_d.mean(), "Metrics/goal_err_xy_m": s["err_xy"].mean(),
            "Metrics/held_frac": s["held"].float().mean(), "Metrics/supported_frac": s["supported"].float().mean(),
            "Metrics/on_goal_frac": s["on_goal"].float().mean(), "Metrics/released_frac": s["released"].float().mean(),
            "Metrics/retracted_frac": s["retracted"].float().mean(), "Metrics/ready_ticks": self._place_t.mean(),
            "Metrics/obj_tilt_rad": s["tilt"].mean(), "Metrics/nbr_failed_frac": self._nbr_failed.float().mean(),
            "Metrics/bad_physics_frac": bad.float().mean(),
        }
        if self._ep_outcomes:
            arr = np.array(self._ep_outcomes, dtype=np.float32)
            log["Metrics/success_rate"] = float(arr[:, 0].mean())
            log["Metrics/drop_rate"] = float(arr[:, 1].mean())
            log["Metrics/placed_rate"] = float(arr[:, 2].mean())
            log["Metrics/success_rate_strict"] = float(arr[:, 0].mean())
        self.extras["log"] = log
        return reward

    def _get_dones(self):
        cfg = self.cfg
        obj, hand = self._obj_pos(), self._hand_pos()
        dist_oh = (obj - hand).norm(dim=-1)
        if cfg.place_target == "basket":
            c = self._obj_center(); cx, cy, fz = cfg._basket_center
            supported = ((c[:, 0] - cx).abs() < cfg.basket_inner_x / 2) & ((c[:, 1] - cy).abs() < cfg.basket_inner_y / 2) \
                & (c[:, 2] > fz)
            below = obj[:, 2] < fz - 0.05                          # мимо корзины, ниже её дна
        else:
            supported = self._shelf_contact() > cfg.support_force
            below = obj[:, 2] < self._settle_z - cfg.fell_below
        loose = (dist_oh > cfg.drop_hand_dist) & ~supported
        drop = below | loose
        self._drop_new = drop & ~self._dropped
        self._dropped |= drop
        self._tipped = self._obj_tilt() > cfg.tip_terminate_tilt
        if cfg.place_target == "basket":
            # в корзине лежать можно (критерий v1 -- «товар в корзине»); наклон в кисти при переносе -- тоже
            self._tipped = self._tipped & ~supported & ~self._valid_grasp(self._finger_contacts())
        nbr_bad = self._nbr_violation()
        self._nbr_failed_new = nbr_bad & ~self._nbr_failed
        self._nbr_failed |= nbr_bad
        bad = getattr(self, "_bad_physics", None)
        if bad is None:
            bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        terminated = self._success | drop | self._tipped | self._nbr_failed_new
        truncated = (self.episode_length_buf >= self.max_episode_length - 1) | bad
        return terminated, truncated
