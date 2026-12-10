"""Демо с камерами для дообучения VLA (SmolVLA, pi0.5, GR00T) и замер VLA по контракту vla/CONTRACT.md.

Режим УЧИТЕЛЯ (по умолчанию): RL-чекпоинт (rsl_rl, LSTM, вход 146 без картинок) ведёт N сред параллельно,
в среду добавлены три камеры G1 по пресетам unitree_sim_isaaclab (head = D435 в голове, wrist_left/right =
наручные Inspire), рендер 480x640 (как в контракте) -> площадное уменьшение на GPU до --save_hw.
Сохраняются только эпизоды, прошедшие --keep (clean = успех без опрокидывания, задетых соседей и падения),
в СЫРОМ формате: <out>/episodes/ep_NNNNNN.npz (кадры трёх камер без потерь + полный proprio контракта +
цели суставов среды на каждом шаге 50 Гц + готовые state/action по vla/lerobot_layout.py). Датасет LeRobot
v3.0 из сырого собирает tools/raw_to_lerobot.py в окружении `vla` (LeRobot в robobench не ставится).

    python tools/record_lerobot.py --checkpoint $LOGS_ROOT/<run>/model_999.pt --num_envs 64 --steps 300 \\
        --out ~/vla_data/raw/cola_7f_s1_smoke --headless

Режим VLA (--vla_port P): те же среда, камеры и proprio, но действия берутся у сервера модели по контракту
(запрос: instruction, images 480x640, proprio, seed; ответ: chunk с right_arm_q + fig6d_right), чанк исполняется
по --vla_exec действий с частотой ответа (hz), цели переводятся в приращения среды, как в eval_unifolm.py.
Чекпоинт нужен только ради experiment.json (сцена, стартовая поза, оверрайды среды).

    python tools/record_lerobot.py --checkpoint <тот же model.pt> --vla_port 8614 --episodes 64 --num_envs 16 \\
        --out ~/vla_data/eval/smolvla_cola --headless

Тайминг: среда 50 Гц (dt 0.02), рендер раз в --render_every шагов (sim.render_interval = decimation * N), кадр
пишется для среды, только если рендер был ПОСЛЕ её последнего ресета (иначе на картинке конец прошлого
эпизода). Действие кадра t = цель последнего шага его интервала (--render_every шагов), т.е. «где учитель хочет
быть к следующему кадру»; все цели 50 Гц лежат в targets19 сырого эпизода.
Критерий успеха по умолчанию мягкий (2 рад/с, 15 тиков; --soft 0 = строгий 1 рад/с, 30 тиков), расписание
критерия и якорные старты выключены. Старты -- обычная рандомизация обучения (поворот базы +-30 градусов,
сдвиг +-5 см, шум руки), а не детерминированная сетка eval_scene.py.
"""
import grasp_paths as _GP  # noqa: E402
import argparse
import json
import math
import os
import sys
import time
import types
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True, help="RL-чекпоинт (experiment.json рядом)")
ap.add_argument("--task_exp", default="", help="experiment.json среды задачи (по умолчанию -- чекпоинта)")
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--steps", type=int, default=0,
                help="предел шагов среды (50 Гц) на все среды параллельно; 0 = 300 у учителя, до квоты эпизодов у VLA")
ap.add_argument("--paired_eval", action="store_true", help="Evaluate exactly the first episode of each seeded replica and save its initial state and physics trace.")
ap.add_argument("--target_eps", type=int, default=0, help="учитель: остановиться, сохранив столько эпизодов")
ap.add_argument("--keep", default="clean", choices=["all", "success", "clean", "none"])
ap.add_argument("--min_frames", type=int, default=10, help="короче -- не сохранять")
ap.add_argument("--noise", type=float, default=0.0, help="учитель: sigma шума исполнения (метка остаётся чистой)")
ap.add_argument("--out", required=True)
ap.add_argument("--instruction", default="Pick up the cola can from the shelf.")
ap.add_argument("--render_every", type=int, default=2, help="кадр раз в N шагов: 50/N fps (2 -> 25 fps)")
ap.add_argument("--render_hw", type=int, nargs=2, default=[480, 640], metavar=("H", "W"))
ap.add_argument("--save_hw", type=int, nargs=2, default=[240, 320], metavar=("H", "W"))
ap.add_argument("--wrist_mount", default="",
                help="x,y,z,roll,pitch,yaw (м, град) наручных камер в {side}_wrist_yaw_link; пусто = пресет Unitree")
ap.add_argument("--camera_warmup", type=int, default=8, help="рендеров до первого шага (подгрузка текстур)")
ap.add_argument("--writers", type=int, default=8, help="потоков записи npz")
ap.add_argument("--preview", type=int, default=2, help="mp4-превью первых N сохранённых эпизодов")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--soft", type=int, default=1, help="1: мягкий критерий (2 рад/с, 15 тиков), 0: строгий (1 рад/с, 30)")
ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="поле cfg среды поверх experiment.json")
ap.add_argument("--vla_port", type=int, default=0, help=">0: режим замера VLA по контракту")
ap.add_argument("--vla_host", default="127.0.0.1")
ap.add_argument("--vla_exec", type=int, default=10, help="VLA: действий чанка до перепланирования")
ap.add_argument("--adjacent_history", action="store_true", help="Pass the preceding 25 Hz observation to Octo")
ap.add_argument("--label_port", type=int, default=0,
                help="on-policy дистилляция (DAgger): второй сервер VLA -- учитель; тот же запрос, его чанк пишется меткой "
                     "(targets19), исполненное -- в targets19_exec")
ap.add_argument("--label_host", default="127.0.0.1")
ap.add_argument("--beta", type=float, default=0.0, help="с --label_port: доля чанков, исполняемых учителем (DAgger beta)")
ap.add_argument("--episodes", type=int, default=64, help="VLA: эпизодов всего (ровно ceil(N/num_envs) на среду)")
ap.add_argument("--policy_seed", type=int, default=42, help="VLA: база seed шума диффузии/flow")
ap.add_argument("--record_vla", action="store_true", help="VLA: писать и эпизоды модели (по --keep) в сырой формат")
ap.add_argument("--place_script", action="store_true",
                help="учитель place: среда PlaceShelfEnv со стартом из банка поз переноски, действия -- скрипт по IK "
                     "(подвести объект к месту, опустить до опоры, разжать кисть, отвести); чекпоинт -- только ради experiment.json")
ap.add_argument("--carry_bank", default="cola601.npz", help="банк поз переноски для --place_script")
ap.add_argument("--place_above", type=float, default=0.025, help="м: высота подвода объекта над местом перед опусканием")
ap.add_argument("--place_release_gate", action="store_true",
                help="постановка скриптом: отводить кисть только когда все пальцы давят на объект < 0.5 Н (ждать до +1.2 с)")
ap.add_argument("--place_retract", default="away", choices=["back", "side", "away"],
                help="отвод кисти: back -- 12 см к себе и 3 см вверх; side -- сперва 7 см вправо, затем 10 см к себе и 3 см "
                     "вверх (как в планировщике; 22.10: успех 0.06 против 0.33 -- ладонь тащит объект); away -- сперва 6 см "
                     "по горизонтали прочь от объекта (направление объект -> ладонь на конце разжатия), затем 10 см к себе и 3 см вверх; "
                     "по умолчанию с 26.10: 0.40 против 0.33 у back на 620 эп.")
ap.add_argument("--legs", default="", help="свободная база: ноги и поясницу ведёт контроллер ctrl_bench (dwbc | amo)")
ap.add_argument("--body_script", default="", choices=["", "squat", "standup"],
                help="учитель тела (нужен --legs): squat -- из стойки присесть до случайной высоты таза из --body_h и держать; "
                     "standup -- контроллер приседает (эти кадры отрезаются), затем встать до стойки. Рука держит стартовую позу; "
                     "команда высоты таза пишется в кадр (base_height_cmd)")
ap.add_argument("--body_h", type=float, nargs=2, default=[0.30, 0.50], help="диапазон высоты таза присяда, м")
ap.add_argument("--squat_pick", type=float, nargs=2, default=None, metavar=("H", "PITCH"),
                help="хват с нижней доски (нужен --legs): прелюдия 2.5 с -- контроллер приседает до высоты таза H и наклона "
                     "торса PITCH (рука стоит), затем RL-учитель (LSTM сброшен); кадры прелюдии и команда высоты пишутся")
ap.add_argument("--squat_tuck", action="store_true",
                help="к --squat_pick: как в планировщике -- рука опущена (поза пресета) на время приседа, в приседе за 2 с "
                     "поднимается в стартовую позу учителя; прелюдия 5 с. НЕ РАБОТАЕТ (22.10): в позе пресета кисть упирается в "
                     "колени, робот в приседе разворачивается до 2.7 рад, хват 1/32")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True
class SelectedLauncher(AppLauncher):
    def _resolve_device_settings(self,settings):
        super()._resolve_device_settings(settings)
        settings.update(active_gpu=0,physics_gpu=0,multi_gpu=False)
app = SelectedLauncher(args).app

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402
from isaaclab.sensors import CameraCfg, TiledCameraCfg  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_mul, subtract_frame_transforms  # noqa: E402

try:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
except ModuleNotFoundError:
    import isaaclab
    for _p in Path(isaaclab.__file__).resolve().parents:
        if (_p / "source" / "isaaclab_rl").exists():
            sys.path.insert(0, str(_p / "source" / "isaaclab_rl"))
            break
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from grasp_policy import GraspActorCriticRecurrent, GraspPPO, GraspRunner  # noqa: E402
from robot_cfg import RIGHT_ARM_JOINT_NAMES, RIGHT_HAND_JOINT_NAMES  # noqa: E402
from place_env import PlaceShelfEnv, PlaceShelfEnvCfg  # noqa: E402
from scene_env import SceneGraspEnv, SceneGraspEnvCfg  # noqa: E402
from train_cfg import make_train_cfg  # noqa: E402
import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402
_opr.GraspActorCriticRecurrent = GraspActorCriticRecurrent
_opr.GraspPPO = GraspPPO

sys.path.insert(0, str(_GP.GRASP_ROOT / "vla"))
import lerobot_layout as L  # noqa: E402
from unifolm_bridge import fig6d_to_inspire12, inspire12_to_fig6d  # noqa: E402

assert L.RIGHT_ARM_JOINT_NAMES == list(RIGHT_ARM_JOINT_NAMES), "порядок руки в lerobot_layout разошёлся с robot_cfg"
LEGS_CTRL, LEGS_DX, LEGS_PITCH = None, 0.0, 0.0
if args.legs:
    sys.path.insert(0, str(_GP.GRASP_ROOT / "ctrl_bench"))
    from legs_adapter import LegsMixin, legs_robot_cfg, make_controller  # noqa: E402
    from self_collision import filter_hand_self_collisions  # noqa: E402
    LEGS_CTRL = make_controller(args.legs, **({"calib": True} if args.legs == "dwbc" else {}))
    LEGS_DX, LEGS_PITCH = {"amo": (0.065, -0.1)}.get(args.legs, (0.0, 0.0))   # подбор 19.10: стойка AMO дальше и с наклоном
STAND_H = 0.72
LEFT_HAND_JOINT_NAMES = [x.replace("R_", "L_") for x in RIGHT_HAND_JOINT_NAMES]
ROLES = L.CAMERA_ROLES
PRESETS = {"head": "g1_front_camera", "wrist_left": "left_inspire_wrist_camera",
           "wrist_right": "right_inspire_wrist_camera"}
STEP_HZ = 50.0


class RecMixin:
    """Снимает цели суставов шага и причины конца эпизода до ресета (родитель обнуляет флаги на том же шаге)."""

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        self._rec_targets = self._joint_targets.clone()
        if hasattr(self, "_pool_ids"):          # target_pool: наибольший подъём каждой банки ряда за эпизод
            ids = torch.arange(self.num_envs, device=self.device)
            lf = self.pool_lifts(ids)
            if not hasattr(self, "_ep_lift_max") or self._ep_lift_max.shape != lf.shape:
                self._ep_lift_max = torch.zeros_like(lf)
            self._ep_lift_max = torch.maximum(self._ep_lift_max, lf)

    def _reset_idx(self, env_ids):
        if hasattr(self, "_tipped"):
            ids = (torch.arange(self.num_envs, device=self.device) if env_ids is None
                   else torch.as_tensor(env_ids, device=self.device))
            if hasattr(self, "_pool_ids") and hasattr(self, "_ep_lift_max"):   # какую банку ряда подняли (до ресета)
                if not hasattr(self, "_end_lift"):
                    self._end_lift = torch.zeros_like(self._ep_lift_max)
                    self._end_lift_max = torch.zeros_like(self._ep_lift_max)
                self._end_lift[ids] = self.pool_lifts(ids)
                self._end_lift_max[ids] = self._ep_lift_max[ids]
                self._ep_lift_max[ids] = 0.0
            z = torch.zeros_like(self._tipped)
            flags = {"success": self._success, "strict": getattr(self, "_success_strict", z),
                     "tip": self._tipped, "nbr": getattr(self, "_nbr_failed", z), "drop": self._dropped}
            flags.update(neighbor_on_side=getattr(self, '_neighbor_side', z),
                         neighbor_off_shelf=getattr(self, '_neighbor_off', z))
            if not hasattr(self, "_end_flags"):
                self._end_flags = {k: torch.zeros_like(self._tipped) for k in flags}
            for k, v in flags.items():
                self._end_flags[k][ids] = v[ids]
        super()._reset_idx(env_ids)


from neighbor_fall import NeighborFalls
from replay_matched import Replay
play = Replay(Path(args.out))
cuts = [row['cut'] for row in play.rows]
def home_mode():
    folder=Path(args.out)
    return folder.parent.parent.name.startswith('update_') or folder.parent.name.startswith('home_eval_')

class RecEnv(RecMixin, SceneGraspEnv):
    def _get_dones(self):
        _,truncated=super()._get_dones()
        if not hasattr(self,'_tip_seen'):
            self._tip_seen=torch.zeros_like(self._tipped)
        self._tip_seen |= self._tipped
        fell_off=self._obj_pos()[:,2]-self._settle_z < -self.cfg.fell_below
        run=getattr(self,'_transport_run',torch.zeros_like(self.episode_length_buf))
        damaged=self._nbr_failed | self._tip_seen | self._dropped
        # The 30-tick training curriculum is still attainable on clean attempts.
        required=torch.where(damaged,20,self._training_duration) if hasattr(self,'_training_duration') else 20
        pos, quat, _ = self._nbr_state()
        if not hasattr(self, '_fall_monitor'):
            self._fall_monitor = NeighborFalls(self._canon_nbr, self._nbr_dims,
                                               [r['prefix'] for r in self.cfg._manifest['neighbors']])
        self._neighbor_side, self._neighbor_off = self._fall_monitor.step(pos, quat)
        return ((run>=required) & (not home_mode())) | fell_off | self._neighbor_side | self._neighbor_off,truncated

    def _reset_idx(self,env_ids):
        if hasattr(self,'_tip_seen'):
            ids=slice(None) if env_ids is None else env_ids
            self._tipped[ids] |= self._tip_seen[ids]
        super()._reset_idx(env_ids)
        if hasattr(self,'_tip_seen'):
            self._tip_seen[ids]=False
        if hasattr(self, '_fall_monitor'):
            self._fall_monitor.reset(ids)
            self._neighbor_side[ids] = False
            self._neighbor_off[ids] = False
        if hasattr(self,'_transport_run'):
            self._transport_run[ids]=0
        play.reset(self, env_ids)
        if hasattr(self,'_window_history'):
            ids=slice(None) if env_ids is None else env_ids
            self._window_age[ids]=0
            self._window_run[ids]=0

    def _get_rewards(self):
        rewards=super()._get_rewards()
        q=self._obj_quat()
        if not hasattr(self,'_window_history'):
            self._window_history=q.unsqueeze(0).repeat(5,1,1)
            self._window_age=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
            self._window_run=torch.zeros_like(self._window_age)
            self._window_cursor=0
        old=self._window_history[self._window_cursor]
        speed=2*torch.acos((old*q).sum(-1).abs().clamp(max=1.))/(5*self.step_dt)
        old.copy_(q)
        self._window_cursor=(self._window_cursor+1)%5
        self._window_age+=1
        gates=self._gate_bool
        ready=(self._window_age>5)&(speed<self.cfg.success_ang_vel_max)
        for key in ('valid_grasp','in_air','nbr_not_failed','free_of_nbrs','thumb_ok','arm_free',
                    'lift_above_lo','lift_below_hi','lin_vel_ok','tilt_ok'):
            ready &= gates[key]
        assert self.cfg.pick_extract
        ready &= self._obj_pos()[:,0] < self._shelf_front_x-self._obj_R-self.cfg.extract_margin
        self._six_soft=(self._window_age>5)&(speed<2.)
        for key in ('valid_grasp','in_air','nbr_not_failed','free_of_nbrs','thumb_ok','arm_free','lift_above_lo','lift_below_hi','lin_vel_ok','tilt_ok'):
            self._six_soft &= gates[key]
        self._six_soft &= self._obj_pos()[:,0]<self._shelf_front_x-self._obj_R-self.cfg.extract_margin
        transport=(self._window_age>5)&(speed<self.cfg.success_ang_vel_max)
        for key in ('valid_grasp','in_air','free_of_nbrs','thumb_ok','arm_free',
                    'lift_above_lo','lift_below_hi','lin_vel_ok','tilt_ok'):
            transport &= gates[key]
        transport &= self._obj_pos()[:,0]<self._shelf_front_x-self._obj_R-self.cfg.extract_margin
        if not hasattr(self,'_transport_run'):
            self._transport_run=torch.zeros_like(self._window_run)
        if getattr(self,'_duration_sources',None) is not play:
            self._duration_sources=play
            self._training_duration=torch.tensor([max(20,r['hold_ticks']) for r in play.rows],device=self.device)
        self._transport_run=torch.where(transport,self._transport_run+1,0)
        clean_history=~(self._tip_seen | self._nbr_failed | self._dropped)
        clean_history &= ~(self._neighbor_side | self._neighbor_off)
        ready &= clean_history
        self._six_soft &= clean_history
        self._recovery_tick=torch.stack((transport.float(),self._neighbor_ratio,self._nbr_failed.float(),
                                         self._tip_seen.float(),self._dropped.float()),dim=1)
        self._window_run=torch.where(ready,self._window_run+1,0)
        self._success.copy_(self._window_run>=int(self.cfg.success_ready_ticks))
        self._success_strict.copy_(self._success)
        # Archive pre-reset gates and poses at the simulator's 50 Hz control rate.
        pos,quat,_=self._nbr_state()
        self._quality_tick=torch.cat((self._obj_pos(),q,torch.cat((pos,quat),-1).flatten(1),
                                      torch.stack([speed,ready.float(),self._window_run.float()],-1)),dim=-1)
        if args.paired_eval:
            self._clean_ready_tick = (ready & ~self._tipped & ~self._dropped
                & ~self._nbr_failed & ~getattr(self, '_bad_physics', torch.zeros_like(ready))).clone()
            self._eval_hold_tick = (gates['valid_grasp'] & gates['in_air']).clone()
            distance=self._finger_surface_dist(self._finger_positions()).min(dim=1).values
            self._phase_tick=torch.stack((distance, gates['valid_grasp'].float(), gates['in_air'].float(),
                                           gates['lift_above_lo'].float(),self._six_soft.float()), dim=-1)
            from september_gates import gates as archive_gates
            historic=archive_gates(self,os.environ['SEPTEMBER_RULE_SKU'])
            assert historic.shape==(self.num_envs,11)
            self._phase_tick=torch.cat((self._phase_tick,historic.float()),dim=1)

        if hasattr(self,'_phase_recorder'):
            self._phase_recorder.call('after',self)
        return rewards

    @staticmethod
    def _up(q):
        w,x,y,z=q.unbind(-1)
        return torch.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)),-1)

    def _nbr_violation(self):
        pos,quat,_=self._nbr_state()
        canonical=self._canon_nbr
        cos_delta=(self._up(quat)*self._up(canonical[...,3:])).sum(-1)
        delta=torch.acos(cos_delta.clamp(-1,1))
        shift=(pos[...,:2]-canonical[...,:2]).norm(dim=-1)
        self._neighbor_ratio=torch.maximum(delta/self.cfg.nbr_tilt_max,shift/self.cfg.nbr_shift_max).amax(1) if shift.shape[1] else shift.new_zeros(self.num_envs)
        return ((delta>self.cfg.nbr_tilt_max)|(shift>self.cfg.nbr_shift_max)).any(-1)


class RecPlaceEnv(RecMixin, PlaceShelfEnv):
    pass


if args.legs:
    class RecLegsEnv(RecMixin, LegsMixin, SceneGraspEnv):
        def _setup_scene(self):
            super()._setup_scene()
            import omni.usd
            filter_hand_self_collisions(omni.usd.get_context().get_stage(), ["/World/envs/env_0/Robot"])


class SquatPrelude:
    """Прелюдия хвата с нижней доски: за 1.5 с -- спуск к H и наклон к PITCH, ещё 1 с -- держать; потом учитель.
    tuck (--squat_tuck, как planner/tasks.py pick_low): 0.5 с рука в походную позу (пресет make_g1_inspire_cfg, опущена),
    1.5 с спуск, 0.5 с держать, 2 с рука в стартовую позу учителя, 0.5 с держать; потом учитель. С вытянутой рукой
    DWBC в приседе разворачивает корпус (22.10: курс до 0.3 рад в 5 из 8 эп.), учитель с нижней доски брал 2 из 3092."""

    PRE = 125

    def __init__(self, env, h, pitch, tuck=False):
        self.env, self.h, self.pitch, self.tuck = env, float(h), float(pitch), bool(tuck)
        self.cmd = np.full(env.num_envs, STAND_H, np.float32)
        self.pre, self.t0 = (250, 25) if self.tuck else (self.PRE, 0)
        if self.tuck:
            import re
            from bench_robot import inspire_preset_default
            pd = inspire_preset_default()
            val = lambda n: next((float(v) for k, v in pd.items() if re.fullmatch(k, n)), 0.0)
            self.tuck_q = torch.tensor([val(n) for n in RIGHT_ARM_JOINT_NAMES], device=env.device)
            self.start_q = env._joint_targets[:, :7].clone()

    def step(self, t):
        f = np.clip((t.astype(np.float64) - self.t0) / 75.0, 0.0, 1.0)
        self.cmd = (STAND_H + (self.h - STAND_H) * f).astype(np.float32)
        pt = torch.as_tensor(LEGS_PITCH + self.pitch * f, device=self.env.device, dtype=torch.float32)
        self.env.legs.set_command(height=torch.as_tensor(self.cmd, device=self.env.device),
                                  torso_rpy=torch.stack([torch.zeros_like(pt), pt, torch.zeros_like(pt)], -1))
        if self.tuck:
            tt = torch.as_tensor(t, device=self.env.device, dtype=torch.float32)
            new = tt == 0
            if bool(new.any()):                     # начало эпизода: цели руки = стартовая поза учителя после сброса
                self.start_q[new] = self.env._joint_targets[new, :7]
            w = ((tt / 25.0).clamp(0, 1) * (1 - ((tt - 125.0) / 100.0).clamp(0, 1)))[:, None]   # доля походной позы
            q = self.start_q * (1 - w) + self.tuck_q * w
            pm = tt < self.pre
            self.env._joint_targets[pm, :7] = q[pm]


class BodyScript:
    """Учитель тела по таймлайну (шаги 50 Гц от начала эпизода). squat: 0.5 с стоя, 1.5 с спуск к h, дальше держать.
    standup: 1.5 с спуск к h + 1 с держать (прелюдия PRE, кадры отрезаются), 0.5 с держать, 1.5 с подъём к стойке, держать."""

    PRE = 125

    def __init__(self, env, mode):
        self.env, self.mode, self.N = env, mode, env.num_envs
        self.rng = np.random.default_rng(args.seed + 7)
        self.h = self.rng.uniform(*args.body_h, size=self.N)
        self.cmd = np.full(self.N, STAND_H, np.float32)

    def reset(self, ids):
        self.h[ids] = self.rng.uniform(*args.body_h, size=len(ids))

    def step(self, t):
        t = t.astype(np.float64)
        if self.mode == "squat":
            f = np.clip((t - 25) / 75.0, 0.0, 1.0)
            h = STAND_H + (self.h - STAND_H) * f
        else:
            down = np.clip(t / 75.0, 0.0, 1.0)
            up = np.clip((t - self.PRE - 25) / 75.0, 0.0, 1.0)
            h = np.where(t < self.PRE, STAND_H + (self.h - STAND_H) * down, self.h + (STAND_H - self.h) * up)
        self.cmd = h.astype(np.float32)
        self.env.legs.set_command(height=torch.as_tensor(self.cmd, device=self.env.device), torso_rpy=[0.0, LEGS_PITCH, 0.0])

    def ok(self, i, z_end):
        return abs(z_end - self.h[i]) < 0.04 if self.mode == "squat" else z_end > STAND_H - 0.03


class ScriptedPlacer:
    """Учитель place (векторно по средам). Фазы: 0 -- подвести объект по IK на place_above над его местом
    (шаг кисти <= 4 мм) и выпрямить его поворотом кисти (<= 0.02 рад за шаг), 1 -- опускать до опоры на доску,
    2 -- плавно разжать кисть (кроме разворота большого пальца), 3 -- отвести кисть на 12 см к себе и на 3 см вверх,
    4 -- раскрыть большой палец и держать.
    Выход -- желаемые цели 19 суставов. PLACE_DEBUG=1 -- печать переходов фаз для первых сред."""

    T_MOVE, T_DOWN, T_OPEN, T_BACK = 180, 120, 50, 70
    UP = (0.0, 0.0, 1.0)

    def __init__(self, env):
        self.env, self.r, self.dev = env, env.robot, env.device
        n = env.num_envs
        sh = env._shoulder_ids
        self.arm = (sh + env._ctrl_arm_ids if isinstance(sh, list)
                    else torch.cat([torch.as_tensor(sh), torch.as_tensor(env._ctrl_arm_ids)]).tolist())
        self.ee = env._hand_body_id
        self.jb = self.ee - 1 if self.r.is_fixed_base else self.ee
        self.jc = self.arm if self.r.is_fixed_base else [i + 6 for i in self.arm]
        self.ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False,
                                                                       ik_method="dls"), num_envs=n, device=self.dev)
        self.open12 = torch.as_tensor(fig6d_to_inspire12(np.ones(6, np.float32)), dtype=torch.float32, device=self.dev)
        z = lambda *s: torch.zeros(*s, device=self.dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.t = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.hand_c, self.p_rel, self.q_rel = z(n, 12), z(n, 3), z(n, 4)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.away = z(n, 3)               # --place_retract away: горизонтальное направление объект -> ладонь
        self.tilt0 = z(n)                 # наклон объекта в кисти на старте эпизода (из банка поз переноски), рад
        self.debug = os.environ.get("PLACE_DEBUG") == "1"
        self.up = torch.tensor(self.UP, device=self.dev)

    def reset(self, ids):
        self.fresh[torch.as_tensor(ids, device=self.dev)] = True

    def _upright_quat(self, hq):
        """Целевая ориентация кисти: та же, но повернутая так, чтобы ось объекта шла к вертикали (<= 0.02 рад)."""
        u = quat_apply(self.env._obj_quat(), self.up.expand(hq.shape[0], 3))
        axis = torch.linalg.cross(u, self.up.expand_as(u))
        s = axis.norm(dim=-1).clamp(min=1e-8)
        ang = torch.atan2(s, (u * self.up).sum(-1)).clamp(max=0.02)
        h = ang / 2
        qc = torch.cat([torch.cos(h)[:, None], axis / s[:, None] * torch.sin(h)[:, None]], -1)
        return quat_mul(qc, hq)

    def step(self):
        env, d = self.env, self.r.data
        org = env.scene.env_origins
        hp, hq = d.body_pos_w[:, self.ee], d.body_quat_w[:, self.ee]
        f = self.fresh
        if f.any():
            self.hand_c[f] = env._joint_targets[f, 7:]
            self.tilt0[f] = env._obj_tilt()[f]
            self.phase[f] = 0
            self.t[f] = 0
            self.fresh[:] = False
        obj = env._obj_pos() + org
        goal = env._goal + org
        ph, t = self.phase, self.t
        m0, m1, m2, m3, m4 = (ph == k for k in range(5))
        sup = env._shelf_contact() > env.cfg.support_force
        tilt = env._obj_tilt()
        # 0: подвод над местом + выпрямление
        mv = goal + torch.tensor([0.0, 0.0, args.place_above], device=self.dev) - obj
        nrm = mv.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        tgt = torch.where(m0[:, None], hp + mv * (nrm.clamp(max=0.004) / nrm), hp)
        done0 = m0 & (((mv[:, :2].norm(dim=-1) < 0.008) & (mv[:, 2].abs() < 0.01) & (tilt < 0.08)) | (t >= self.T_MOVE))
        # 1: опускание (по xy -- дотягиваем к месту) до опоры
        dxy = torch.cat([(goal - obj)[:, :2].clamp(-0.002, 0.002), torch.full_like(obj[:, :1], -0.002)], -1)
        tgt = torch.where(m1[:, None], hp + dxy, tgt)
        done1 = m1 & ((sup & (t >= 5)) | (obj[:, 2] <= goal[:, 2] + 0.002) | (t >= self.T_DOWN))
        # 2: разжать (кисть на месте), 3: отвести, 4: держать
        tgt = torch.where((m2 | m4)[:, None], self.p_rel, tgt)
        fwd = quat_apply(d.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.dev).expand(env.num_envs, 3))
        up3 = torch.tensor([0.0, 0.0, 0.03], device=self.dev)
        if args.place_retract == "away":
            h = self.T_BACK // 2
            a1 = (t.float() / (h - 5)).clamp(0, 1)[:, None]
            a2 = ((t.float() - h) / (h - 5)).clamp(0, 1)[:, None]
            fh = fwd.clone(); fh[:, 2] = 0.0
            fh = fh / fh.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            back = a1 * (0.06 * self.away) + a2 * (-0.10 * fh + up3)
        elif args.place_retract == "side":
            fh = fwd.clone(); fh[:, 2] = 0.0
            fh = fh / fh.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            left = torch.stack([-fh[:, 1], fh[:, 0], torch.zeros_like(fh[:, 0])], -1)
            h = self.T_BACK // 2
            a1 = (t.float() / (h - 5)).clamp(0, 1)[:, None]
            a2 = ((t.float() - h) / (h - 5)).clamp(0, 1)[:, None]
            back = a1 * (-0.07 * left) + a2 * (-0.10 * fh + up3)
        else:
            a = (t.float() / (self.T_BACK - 10)).clamp(max=1.0)[:, None]
            back = a * (-0.12 * fwd + up3)
        tgt = torch.where(m3[:, None], self.p_rel + back, tgt)
        done2 = m2 & (t >= self.T_OPEN)
        if args.place_release_gate:      # отпустил: все пальцы давят на объект < 0.5 Н (или ждали 60 шагов сверх разжатия)
            released = (env._item_contact_matrix()[:, 1:6] < 0.5).all(-1)
            done2 = done2 & (released | (t >= self.T_OPEN + 60))
        done3 = m3 & (t >= self.T_BACK)
        tq = torch.where((m0 | m1)[:, None], self._upright_quat(hq), self.q_rel)
        # IK (DLS)
        rp, rq = d.root_pos_w, d.root_quat_w
        tpb, tqb = subtract_frame_transforms(rp, rq, tgt, tq)
        epb, eqb = subtract_frame_transforms(rp, rq, hp, hq)
        self.ik.set_command(torch.cat([tpb, tqb], -1))
        J = self.r.root_physx_view.get_jacobians()[:, self.jb, :, :][:, :, self.jc]
        R = matrix_from_quat(rq).transpose(1, 2)
        qa = self.ik.compute(epb, eqb, torch.cat([R @ J[:, :3], R @ J[:, 3:]], dim=1), d.joint_pos[:, self.arm])
        want = env._joint_targets.clone()
        want[:, :7] = qa
        # разжатие без поворота основания большого пальца (его разворот толкает объект вбок): сустав 0 кисти
        # (thumb_proximal_yaw) держит хватовое значение до конца отвода, раскрывается только в фазе 4
        k = (t.float() / self.T_OPEN).clamp(max=1.0)[:, None]
        open_keep = self.open12.expand_as(self.hand_c).clone()
        open_keep[:, 0] = self.hand_c[:, 0]
        hand = torch.where(m2[:, None], self.hand_c * (1 - k) + open_keep * k, self.hand_c)   # 0-1: хват как в банке
        hand = torch.where(m3[:, None], open_keep, hand)
        want[:, 7:] = torch.where(m4[:, None], self.open12.expand_as(hand), hand)
        # переходы
        done = done0 | done1 | done2 | done3
        if self.debug:
            for i in torch.nonzero(done[:4]).flatten().tolist():
                print(f"[place] env {i} фаза {int(ph[i])} -> {int(ph[i]) + 1} на t={int(t[i])}: xy-ошибка "
                      f"{float((goal - obj)[i, :2].norm()):.3f} dz {float((obj - goal)[i, 2]):+.3f} наклон {float(tilt[i]):.2f} "
                      f"опора {bool(sup[i])}", flush=True)
        if args.place_retract == "away" and bool(done2.any()):
            aw = hp - obj; aw[:, 2] = 0.0
            aw = aw / aw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            self.away = torch.where(done2[:, None], aw, self.away)
        self.p_rel = torch.where((done1 | done2)[:, None], hp, self.p_rel)
        self.q_rel = torch.where((done1 | done2)[:, None], hq, self.q_rel)
        self.t = torch.where(done, torch.zeros_like(t), t + 1)
        self.phase = (ph + done.long()).clamp(max=4)
        return want.clamp(env._ctrl_lo, env._ctrl_hi)


PLACE_PHASES = ("подвод", "опускание", "разжатие", "отвод", "держать")


def place_diag_summary(rows):
    """Сводка постановки скриптом: исход x фаза скрипта на конце эпизода; успех по третям наклона на старте."""
    def label(r):
        return "успех" if r["success"] else ("уронил" if r["drop"] else ("опрокинул" if r["tip"] else
                                                                          ("задел соседа" if r["nbr"] else "таймаут")))
    by = {}
    for r in rows:
        key = f"{label(r)} @ {PLACE_PHASES[min(r['place_phase'], 4)]}"
        by[key] = by.get(key, 0) + 1
    t = np.array([r["tilt0"] for r in rows]); ok = np.array([r["success"] for r in rows], float)
    edges = np.quantile(t, [0, 1 / 3, 2 / 3, 1]) if len(t) >= 3 else np.array([t.min(), t.max()])
    terc = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (t >= lo) & (t <= hi)
        terc.append({"наклон0": [round(float(lo), 3), round(float(hi), 3)], "эп": int(m.sum()),
                     "успех": round(float(ok[m].mean()), 3) if m.any() else None})
    return {"episodes": len(rows), "исход@фаза": dict(sorted(by.items(), key=lambda kv: -kv[1])), "по_наклону": terc}


def _val(v):
    try:
        return float(v) if "." in v else int(v)
    except ValueError:
        return v


def _euler_deg_to_quat(r, p, y):
    hr, hp, hy = (math.radians(a) / 2 for a in (r, p, y))
    return (math.cos(hr) * math.cos(hp) * math.cos(hy) + math.sin(hr) * math.sin(hp) * math.sin(hy),
            math.sin(hr) * math.cos(hp) * math.cos(hy) - math.cos(hr) * math.sin(hp) * math.sin(hy),
            math.cos(hr) * math.sin(hp) * math.cos(hy) + math.sin(hr) * math.cos(hp) * math.sin(hy),
            math.cos(hr) * math.cos(hp) * math.sin(hy) - math.sin(hr) * math.sin(hp) * math.cos(hy))


def camera_cfg(role):
    """Пресет Unitree как TiledCamera (одна отрисовка на все среды), разрешение --render_hw."""
    from tasks.common_config.camera_configs import CameraPresets   # пакет tasks застаблен в robot_cfg
    base = getattr(CameraPresets, PRESETS[role])()
    prim = base.prim_path.replace("/World/envs/env_.*/", "{ENV_REGEX_NS}/")
    offset = base.offset
    if args.wrist_mount and role != "head":
        x, y, z, r, p, yw = (float(v) for v in args.wrist_mount.split(","))
        side = role.split("_")[1]
        if side == "left":
            y, r, yw = -y, -r, -yw
        prim = "{ENV_REGEX_NS}/Robot/" + side + "_wrist_yaw_link/rec_" + side + "_wrist_cam"
        offset = CameraCfg.OffsetCfg(pos=(x, y, z), rot=_euler_deg_to_quat(r, p, yw), convention="world")
    return TiledCameraCfg(prim_path=prim, update_period=0.0, height=args.render_hw[0], width=args.render_hw[1],
                          update_latest_camera_pose=(role=="head"), data_types=["rgb"], spawn=base.spawn, offset=offset)


def build_env(exp):
    cfg = PlaceShelfEnvCfg() if args.place_script else SceneGraspEnvCfg()
    cfg.scene_manifest = exp["scene_manifest"]
    cfg.start_pose = exp["start_pose"]
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    for k, v in exp.get("preset", {}).items():
        setattr(cfg, k, v)
    crit = (["success_ang_vel_max=2.0", "success_ready_ticks=15"] if args.soft
            else ["success_ang_vel_max=1.0", "success_ready_ticks=30"])
    for kv in exp.get("env_overrides", []) + crit + args.set:
        k, v = kv.split("=", 1)
        setattr(cfg, k, _val(v))
    cfg.curr_frac = 0.0
    cfg.lift_curr_frac = 0.0                    # без якорных стартов и скриптового подъёма
    cfg.crit_it0 = 0
    cfg.crit_it1 = 0                            # критерий целевой, без расписания
    if args.place_script:
        cfg.carry_bank = args.carry_bank
        cfg.bank_sequential = 0
    cfg.__post_init__()
    if args.legs:
        legs_robot_cfg(cfg, LEGS_CTRL, dz=-0.04)       # свободный корень + PD контроллера, стеллаж ниже на 4 см
        if LEGS_DX:
            p0 = cfg.scene.robot.init_state.pos
            cfg.scene.robot = cfg.scene.robot.replace(init_state=cfg.scene.robot.init_state.replace(pos=(p0[0] + LEGS_DX, p0[1], p0[2])))
    cfg.sim.render_interval = cfg.decimation * args.render_every
    for role in ROLES:
        setattr(cfg.scene, f"cam_{role}", camera_cfg(role))
    if args.legs:
        return RecLegsEnv(cfg), cfg
    return (RecPlaceEnv(cfg) if args.place_script else RecEnv(cfg)), cfg


class Probe:
    """Proprio контракта и кадры камер для всех сред сразу (на GPU, потом на CPU)."""

    def __init__(self, env):
        self.env, self.robot, self.dev = env, env.robot, env.device
        r = self.robot
        self.body = r.find_joints(L.G1_BODY_JOINT_NAMES, preserve_order=True)[0]
        self.lhand = r.find_joints(LEFT_HAND_JOINT_NAMES, preserve_order=True)[0]
        self.rhand = r.find_joints(RIGHT_HAND_JOINT_NAMES, preserve_order=True)[0]
        tf = json.loads(Path(__file__).with_name("wbt_tool_frames.json").read_text())
        self.tool = {}
        for side in ("left", "right"):
            bid = r.find_bodies([tf[side]["body"]])[0][0]
            off = torch.tensor(tf[side]["offset_m"], dtype=torch.float32, device=self.dev)
            q = torch.tensor(tf[side]["quat_wxyz"], dtype=torch.float32, device=self.dev)
            self.tool[side] = (bid, off, q)
        self.cams = {role: env.scene[f"cam_{role}"] for role in ROLES}

    def proprio(self):
        """dict массивов [N, ...] (numpy float32): все поля proprio контракта + поза объекта."""
        env, d = self.env, self.robot.data
        org = env.scene.env_origins
        n = env.num_envs
        out = {"body_q": d.joint_pos[:, self.body], "body_dq": d.joint_vel[:, self.body],
               "hand_q_left": d.joint_pos[:, self.lhand], "hand_q_right": d.joint_pos[:, self.rhand],
               "pelvis_pos_world": d.root_pos_w - org, "pelvis_quat_wxyz": d.root_quat_w,
               "gravity_b": d.projected_gravity_b, "omega_b": d.root_ang_vel_b,
               "pelvis_height": (d.root_pos_w[:, 2] - org[:, 2]),
               "item_pos": env.item.data.root_pos_w - org, "item_quat_wxyz": env.item.data.root_quat_w}
        for side, (bid, off, q) in self.tool.items():
            bq = d.body_quat_w[:, bid]
            pw = d.body_pos_w[:, bid] + quat_apply(bq, off.expand(n, 3))
            qw = quat_mul(bq, q.expand(n, 4))
            pb, qb = subtract_frame_transforms(d.root_pos_w, d.root_quat_w, pw, qw)
            out[f"ee_{side}_pelvis"] = torch.cat((pb, qb), -1)
            out[f"_ee_{side}_world7"] = torch.cat((pw - org, qw), -1)
        out = {k: v.detach().float().cpu().numpy() for k, v in out.items()}
        for side in ("left", "right"):
            out[f"fig6d_{side}"] = inspire12_to_fig6d(out[f"hand_q_{side}"])
            out[f"ee_{side}_world"] = L.pose_to_xyz_rot6d(out.pop(f"_ee_{side}_world7"))
        return out

    def images(self, idx, hw=None):
        """{role: uint8 [len(idx), H, W, 3]}; hw -> площадное уменьшение на GPU."""
        ids = torch.as_tensor(idx, dtype=torch.long, device=self.dev)
        res = {}
        for role, cam in self.cams.items():
            x = cam.data.output["rgb"][ids, ..., :3]
            if x.dtype != torch.uint8:
                x = (x.float().clamp(0, 1) * 255 if x.is_floating_point() and x.max() <= 1.0 else x.float())
                x = x.round().clamp(0, 255).to(torch.uint8)
            if hw is not None and tuple(x.shape[1:3]) != tuple(hw):
                x = TF.interpolate(x.permute(0, 3, 1, 2).float(), size=tuple(hw), mode="area")
                x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
            res[role] = x.contiguous().cpu().numpy()
        return res


def contract_proprio(pro, i):
    p = {k: pro[k][i].astype(float).tolist() for k in (
        "body_q", "body_dq", "hand_q_left", "hand_q_right", "fig6d_left", "fig6d_right",
        "ee_left_pelvis", "ee_right_pelvis", "ee_left_world", "ee_right_world",
        "pelvis_pos_world", "pelvis_quat_wxyz", "gravity_b", "omega_b")}
    p["pelvis_height"] = float(pro["pelvis_height"][i])
    p["body_joint_names"] = list(L.G1_BODY_JOINT_NAMES)
    return p


class EpisodeSink:
    """Буферы кадров по средам и фоновая запись сохранённых эпизодов."""

    def __init__(self, out, fps, meta_base):
        self.out = out
        (out / "episodes").mkdir(parents=True, exist_ok=True)
        self.fps, self.meta_base = fps, meta_base
        self.pool = ThreadPoolExecutor(max_workers=max(1, args.writers))
        self.futures = []
        self.saved = 0
        self.frames_saved = 0
        self.jsonl = open(out / "episodes.jsonl", "a")

    def submit(self, frames, outcome, physics=None):
        k = self.saved
        self.saved += 1
        self.frames_saved += len(frames)
        K = args.render_every
        arr = {f"img_{r}": np.stack([f["img"][r] for f in frames]) for r in ROLES}
        for key in frames[0]["pro"]:
            arr[key] = np.stack([f["pro"][key] for f in frames]).astype(np.float32)
        tg = np.zeros((len(frames), K, 19), np.float32)
        for j, f in enumerate(frames):
            seq = f["tg"] or [f["tg_fallback"]]
            seq = (seq + [seq[-1]] * K)[:K]      # хвост последнего кадра добивается последней целью
            tg[j] = np.stack(seq)
        arr["targets19"] = tg
        if any(f.get("lab") for f in frames):         # DAgger: действие эпизода -- метки учителя
            lab = tg.copy()
            for j, f in enumerate(frames):
                for k_, r_ in enumerate((f.get("lab") or [])[:K]):
                    if r_ is not None:
                        lab[j, k_] = r_
                arr["targets19_exec"] = tg
            arr["targets19"] = lab
            tg = lab
        arr["step"] = np.asarray([f["t"] for f in frames], np.int32)
        arr["state"] = L.state_from_arrays(arr["body_q"][:, L.RIGHT_ARM_IN_BODY], arr["fig6d_right"],
                                           arr["ee_right_pelvis"])
        arr["action"] = L.action_from_targets19(tg[:, -1])
        if physics is not None:
            arr['physics50']=np.stack(physics).astype(np.float32)
            assert len(arr['physics50'])==outcome['steps']
        meta = dict(self.meta_base, episode=k, frames=len(frames), **outcome)
        arr["meta"] = np.asarray(json.dumps(meta, ensure_ascii=False))
        path = self.out / "episodes" / f"ep_{k:06d}.npz"
        self.jsonl.write(json.dumps(dict(file=path.name, **meta), ensure_ascii=False) + "\n")
        self.jsonl.flush()
        self.futures.append(self.pool.submit(self._write, path, arr, k < args.preview))

    def _write(self, path, arr, preview):
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arr)
        os.replace(tmp, path)
        if preview:
            (self.out / "preview").mkdir(exist_ok=True)
            for r in ROLES:
                imageio.mimsave(self.out / "preview" / f"{path.stem}_{r}.mp4", list(arr[f"img_{r}"]),
                                fps=self.fps, macro_block_size=8)

    def close(self):
        for f in self.futures:
            f.result()
        self.pool.shutdown()
        self.jsonl.close()


def load_teacher(wrapped, t_exp, ckpt):
    tcfg = make_train_cfg(types.SimpleNamespace(object="rollouts", logger="tensorboard", run_name=""))
    if t_exp.get("rnn_hidden_dim"):
        tcfg["policy"]["rnn_hidden_dim"] = int(t_exp["rnn_hidden_dim"])
    if t_exp.get("mlp"):
        dims = [int(x) for x in str(t_exp["mlp"]).split(",")]
        tcfg["policy"]["actor_hidden_dims"] = dims
        tcfg["policy"]["critic_hidden_dims"] = dims
    runner = GraspRunner(wrapped, tcfg, log_dir=None, device=wrapped.unwrapped.device)
    try:
        runner.load(str(ckpt), load_optimizer=False)
    except (RuntimeError, KeyError):
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)["model_state_dict"]
        need = [k for k in runner.alg.policy.state_dict()
                if k.startswith(("memory_a.", "actor.", "actor_obs_normalizer.", "std")) and k not in sd]
        runner.alg.policy.load_state_dict(sd, strict=False)
        assert not need, f"в чекпоинте нет весов актора: {need}"
    return runner.get_inference_policy(device=wrapped.unwrapped.device), runner.alg.policy


def main():
    ckpt = Path(args.checkpoint).expanduser()
    t_exp = _GP.jloads((ckpt.parent / "experiment.json").read_text())
    exp = _GP.jloads(Path(args.task_exp).expanduser().read_text()) if args.task_exp else t_exp
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    vla = args.vla_port > 0

    env, cfg = build_env(exp)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    settle=dict(neighbor_ids=[n['entity'] for n in cfg._manifest['neighbors']],
                target_xyz=env._canon_item[:,:3].cpu().tolist(),
                neighbor_pos_quat=env._canon_nbr.cpu().tolist(),
                target_id=cfg._manifest['target']['entity'])
    (out/'settled.json').write_text(json.dumps(settle))
    probe = Probe(env)
    N, dev, K = env.num_envs, env.device, args.render_every
    ri = env.cfg.sim.render_interval
    fps = STEP_HZ / K
    assert abs(env.step_dt - 1.0 / STEP_HZ) < 1e-6, f"шаг среды {env.step_dt}, ожидался 0.02"
    print(f"[rec] envs={N} step_dt={env.step_dt} render_interval={ri} fps={fps} render={args.render_hw} "
          f"save={args.save_hw} mode={'vla' if vla else 'teacher'}", flush=True)

    meta_base = {"instruction": args.instruction, "fps": fps, "render_every": K, "step_hz": STEP_HZ,
                 "checkpoint": str(ckpt), "scene_manifest": cfg.scene_manifest, "neighbor_reference":"settled vertical-axis change", "scene_sha256":__import__("hashlib").sha256(Path(cfg.scene_manifest).read_bytes()).hexdigest(), "start_pose": str(cfg.start_pose), "angular_metric": "five-tick window", "physics50_columns": "target xyz,wxyz | per-neighbor xyz,wxyz in settled.json order | angular_speed_rad_s,ready,consecutive_ready_ticks",
                 "soft": args.soft, "seed": args.seed, "noise": args.noise, "save_hw": args.save_hw,
                 "render_hw": args.render_hw, "wrist_mount": args.wrist_mount or "unitree_preset",
                 "source": (f"dagger:student{args.vla_port}:teacher{args.label_port}:beta{args.beta}" if vla and args.label_port
                            else f"vla:{args.vla_port}" if vla else (os.environ['SHELF_POSE_METHOD'] + ':rank0_ik')),
                 "carry_bank": args.carry_bank if args.place_script else None,
                 "legs": args.legs or None, "body_script": args.body_script or None}
    sink = EpisodeSink(out, fps, meta_base) if (not vla or args.record_vla) and args.keep != "none" else None
    (out / "record_meta.json").write_text(json.dumps(dict(
        meta_base, args=vars(args), state_names=L.STATE_NAMES, action_names=L.ACTION_NAMES,
        body_joint_names=L.G1_BODY_JOINT_NAMES, right_hand_joint_names=list(RIGHT_HAND_JOINT_NAMES),
        targets19_names=list(RIGHT_ARM_JOINT_NAMES) + list(RIGHT_HAND_JOINT_NAMES),
        cameras={r: PRESETS[r] for r in ROLES}), ensure_ascii=False, indent=1, default=str))

    if vla:
        sys.path.insert(0, str(_GP.GRASP_ROOT / "vla"))
        from rpc import RpcClient
        client = RpcClient(args.vla_host, args.vla_port, timeout=600.0)
        lclient = RpcClient(args.label_host, args.label_port, timeout=600.0) if args.label_port else None
        beta_rng = np.random.default_rng(args.seed + 99)
        policy = pol_module = None
    elif args.place_script:
        policy = pol_module = None
        placer = ScriptedPlacer(env)
    elif args.body_script:
        assert args.legs, "--body_script нужен --legs"
        policy = pol_module = None
    else:
        policy, pol_module = load_teacher(wrapped, t_exp, ckpt)
    body = None
    squat = None
    if args.legs:
        env.attach_legs(LEGS_CTRL)
        env._reset_idx(torch.arange(env.num_envs, device=env.device))      # стойка + сброс контроллера после attach
        if args.body_script:
            body = BodyScript(env, args.body_script)
        elif args.squat_pick:
            squat = SquatPrelude(env, *args.squat_pick, tuck=args.squat_tuck)

    if args.paired_eval:
        paired_keep = ("none", "all") if os.environ.get("SHELF_POSE_METHOD") else ("none",)
        assert args.episodes == N and args.keep in paired_keep and not args.legs and not args.place_script
        assert not args.label_port and not args.noise
        env.reset(seed=args.seed)
        play.verify_start(env)
        if getattr(env, '_resident_visit_number', 1) > 1 and out.name in ('barilla', 'havregryn', 'oreo'):
            # Warm the contact solver outside the recorded attempt, then restore its start.
            # Two control steps also return the camera clock to the same render phase.
            if (2 * cfg.decimation) % cfg.sim.render_interval:
                raise ValueError('Pre-reset steps would change the camera phase')
            with torch.inference_mode():
                passive = torch.zeros_like(env._joint_targets)
                peak = torch.zeros(env.num_envs, device=env.device)
                for _ in range(2):
                    wrapped.step(passive)
                    peak = torch.maximum(peak, env._neighbor_ratio)
                env.reset(seed=args.seed)
                play.verify_start(env)
            receipt = dict(visit=env._resident_visit_number, preprocessing_ticks=2,
                           max_neighbor_ratio=peak.cpu().tolist(), seed=args.seed)
            (out/'resident_reset.json').write_text(json.dumps(receipt))
        pos, quat, _ = env._nbr_state()
        root_state = env.robot.data.root_state_w.clone()
        root_state[:, :3] -= env.scene.env_origins
        np.savez_compressed(out/'initial.npz', robot=root_state.cpu().numpy(),
            joints=env.robot.data.joint_pos.cpu().numpy(), joint_velocity=env.robot.data.joint_vel.cpu().numpy(),
            joint_targets=env._joint_targets.cpu().numpy(), target=torch.cat((env._obj_pos(),env._obj_quat()),-1).cpu().numpy(),
            neighbors=torch.cat((pos,quat),-1).cpu().numpy())
        handoff_names = list(RIGHT_ARM_JOINT_NAMES) + list(RIGHT_HAND_JOINT_NAMES)
        handoff_ids = [env.robot.joint_names.index(name) for name in handoff_names]
        assert len(set(handoff_ids)) == 19
        handoff = [dict(handoff_tick=[], handoff_q_before=[], handoff_target_before=[],
                        handoff_action=[], handoff_target_applied=[]) for _ in range(N)]
        from phase_recorder import OptionalRecorder
        env._phase_recorder = OptionalRecorder(out,env,handoff_names,handoff_ids)
        if not vla: env._phase_recorder.recorder = None
        env._record_box_gates = (out.name in ('oreo', 'havregryn', 'barilla') and bool(cfg.require_opposition))
        gate_samples = []
        recovery_trace = [[] for _ in range(N)]
        phase_trace = [[] for _ in range(N)]
        hold_trace = [[] for _ in range(N)]
        clean_ready_trace = [[] for _ in range(N)]

    pose_policy = None
    if os.environ.get('SHELF_POSE_METHOD'):
        import subprocess
        from dex_arm import DexArm
        pose_policy=DexArm(env)
    from home_capture import Tracker
    home=Tracker(env,cuts) if home_mode() else None
    # прогрев рендера (текстуры), кадры до первого шага не пишутся
    for _ in range(args.camera_warmup):
        env.sim.render()
    for cam in probe.cams.values():
        cam.update(env.physics_dt, force_recompute=True)

    frames = [[] for _ in range(N)]
    quality=[[] for _ in range(N)]
    attempts=(out/'attempts.jsonl').open('x')
    serial=np.zeros(N,dtype=np.int64)
    ep_t = np.zeros(N, np.int64)
    # инструкция по эпизоду: в шаблоне {ord} -> слот цели словами (env.target_ordinal, cfg.target_pool); фиксируется
    # в начале эпизода -- на шаге конца эпизода среда уже сброшена и слот новый
    ord_mode = "{ord}" in args.instruction
    ep_instr = [args.instruction] * N
    ep_slot = [-1] * N
    stale = np.zeros(N, bool)          # кадр среды показывает состояние до её последнего ресета
    rendered_prev = True               # прогрев отрисовал стартовое состояние
    queues = [deque() for _ in range(N)]
    previous_frames = [None] * N
    lqueues = [deque() for _ in range(N)]          # DAgger: метки учителя по шагам
    chunk_no = np.zeros(N, np.int64)
    k_per_env = -(-args.episodes // N)
    ep_cnt = np.zeros(N, np.int64)
    stats = {k: 0 for k in ("episodes", "success", "strict", "clean", "tip", "nbr", "drop", "kept")}
    place_diag = []          # --place_script: исход каждого эпизода с фазой скрипта на конце и наклоном на старте
    results, latencies = [], []
    if not args.steps:
        args.steps = k_per_env * (int(env.max_episode_length) + 4) + 10 if vla or args.paired_eval else 300
    t0 = time.time()
    obs = wrapped.get_observations()
    step = 0
    with torch.inference_mode():
        while step < args.steps:
            if (vla or args.paired_eval) and not (ep_cnt < k_per_env).any():
                break
            if ord_mode:
                for i in np.nonzero(ep_t == 0)[0]:
                    ep_instr[i] = args.instruction.format(ord=env.target_ordinal(int(i)))
                    ep_slot[i] = int(env._target_slot[int(i)])
            # ---- снимок наблюдения (кадр + proprio) для сред со свежим кадром ----
            snap = None
            if rendered_prev:
                fresh = ~stale
                rec_ids = np.nonzero(fresh & (ep_cnt < k_per_env) if vla else fresh)[0]
                if sink is not None and len(rec_ids):
                    pro = probe.proprio()
                    if body is not None or squat is not None:
                        pro["base_height_cmd"] = (body or squat).cmd[:, None].copy()
                    imgs = probe.images(rec_ids, args.save_hw)
                    tgt_now = env._joint_targets.detach().cpu().numpy()
                    for j, i in enumerate(rec_ids):
                        frames[i].append({"img": {r: imgs[r][j] for r in ROLES},
                                          "pro": {k: v[i] for k, v in pro.items()},
                                          "tg": [], "lab": [], "tg_fallback": tgt_now[i], "t": int(ep_t[i])})
                    snap = pro
                if vla:
                    rec_ids = [i for i in rec_ids if ep_t[i] >= cuts[i] or (cuts[i] - ep_t[i]) % 8 == 0]
                    need = [i for i in rec_ids if not queues[i]]
                    selected = rec_ids if args.adjacent_history else need
                    if len(selected):
                        pro = snap if snap is not None else probe.proprio()
                        full = probe.images(selected, args.save_hw if args.adjacent_history else None)
                        if home is not None: home.observe(probe,selected,ep_t)
                        pending = []
                        for j, i in enumerate(selected):
                            frame = dict(images=[(r, full[r][j]) for r in ROLES], proprio=contract_proprio(pro, i))
                            if args.adjacent_history:
                                assert K == 2 and args.vla_exec == 4
                                prev = previous_frames[i]
                                previous_frames[i] = dict(frame, tick=int(ep_t[i]))
                            if queues[i]:
                                continue
                            req = {"instruction": ep_instr[i],
                                   **frame,
                                   "history_episode": (args.seed,args.policy_seed,int(i),int(ep_cnt[i])), "history_index": int(ep_t[i] // 8),
                                   "observe_only": bool(ep_t[i] < cuts[i]),
                                   "physics_tick": int(ep_t[i]), "seed": int(args.policy_seed + i * 1_000_000 + ep_cnt[i] * 1000 + chunk_no[i])}
                            if args.adjacent_history:
                                if prev is not None:
                                    assert prev['tick'] + K == ep_t[i]
                                req['previous'] = prev
                            pending.append((i, req))
                        for i, req, rep in call_actor_group(client, pending):
                            if req['observe_only']:
                                continue
                            chunk_no[i] += 1
                            latencies.append(float(rep.get("latency_s", 0.0)))
                            ch = rep.get("chunk", {})
                            hz = float(rep.get("hz", fps))
                            rep_steps = max(1, int(round(STEP_HZ / hz)))
                            def _rows(ch_, steps_):
                                if "right_arm_q" in ch_ and "fig6d_right" in ch_:
                                    a_ = np.concatenate((np.asarray(ch_["right_arm_q"], np.float32),
                                                         np.asarray(ch_["fig6d_right"], np.float32)), -1)
                                    return [r_ for r_ in L.targets19_from_action(a_[:args.vla_exec]) for _ in range(steps_)]
                                return None
                            rows = _rows(ch, rep_steps)
                            if lclient is not None:            # DAgger: метка -- чанк учителя на том же запросе
                                lrep = lclient.call(req)
                                lrows = _rows(lrep.get("chunk", {}), max(1, int(round(STEP_HZ / float(lrep.get("hz", fps))))))
                                if lrows is not None and beta_rng.random() < args.beta:
                                    rows = lrows               # этот чанк исполняет учитель
                                n_ = len(rows) if rows is not None else K
                                lab = (lrows + [lrows[-1]] * n_)[:n_] if lrows else [None] * n_
                                lqueues[i].extend(lab)
                            if args.paired_eval:
                                if rows is None or len(rows)!=8 or args.label_port:
                                    env._phase_recorder.disable('Unexpected actor command')
                                env._phase_recorder.call('command',i,req['physics_tick'],ch,rep_steps)
                            if rows is not None:
                                queues[i].extend(rows)
                            else:  # модель не дала исполнимых ключей -- держать цели один интервал
                                queues[i].extend([None] * K)
            # ---- действие ----
            if vla:
                act = torch.zeros(N, 19, device=dev)
                for i in range(N):
                    if lqueues[i]:
                        lab_row = lqueues[i].popleft()
                        if frames[i]:
                            frames[i][-1]["lab"].append(lab_row)
                    if queues[i]:
                        row = queues[i].popleft()
                        if row is not None:
                            want = torch.as_tensor(row, device=dev)
                            act[i] = ((want - env._joint_targets[i]) / env._action_scale).clamp(-1.0, 1.0)
                for i, cut in enumerate(cuts):
                    if not ep_cnt[i] and ep_t[i] < cut:
                        act[i] = torch.as_tensor(play.inputs[i]['actions50'][ep_t[i]], device=dev)
                    elif not ep_cnt[i] and ep_t[i] == cut and cut:
                        # The student must earn all thirty consecutive ticks independently.
                        env._window_run[i]=0
                exe = act
            elif pose_policy is not None:
                exe = pose_policy.step()
            elif args.place_script:
                exe = ((placer.step() - env._joint_targets) / env._action_scale).clamp(-1.0, 1.0)
            elif body is not None:
                body.step(ep_t)
                exe = torch.zeros(N, env.cfg.action_space, device=dev)      # рука и кисть держат стартовую позу
            else:
                mean = policy(obs).clamp(-1.0, 1.0)
                exe = (mean + args.noise * torch.randn_like(mean)).clamp(-1.0, 1.0) if args.noise > 0 else mean
                if squat is not None:
                    squat.step(ep_t)
                    pre_m = torch.as_tensor(ep_t < squat.pre, device=dev)
                    exe = torch.where(pre_m[:, None], torch.zeros_like(exe), exe)
            if body is not None:      # высота таза до шага: на шаге конца эпизода среда уже ставит робота в стойку сброса
                z_prev = (env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]).cpu().numpy()
            if args.paired_eval:
                watching = np.flatnonzero((ep_cnt == 0) & (ep_t >= np.asarray(cuts)-1) & (ep_t <= np.asarray(cuts)+8))
                if len(watching):
                    idx = torch.as_tensor(watching,device=dev)
                    q = env.robot.data.joint_pos[idx][:,handoff_ids].detach().cpu().numpy()
                    targets = env._joint_targets[idx].detach().cpu().numpy()
                    action = exe[idx].detach().cpu().numpy()
                    for j,i in enumerate(watching):
                        handoff[i]['handoff_tick'].append(int(ep_t[i]))
                        handoff[i]['handoff_q_before'].append(q[j])
                        handoff[i]['handoff_target_before'].append(targets[j])
                        handoff[i]['handoff_action'].append(action[j])
            if args.paired_eval:
                env._phase_recorder.call('before',env,exe)
            obs, _, dones, _ = wrapped.step(exe)
            if args.paired_eval and len(watching):
                targets = env._rec_targets[idx].detach().cpu().numpy()
                for j,i in enumerate(watching):
                    handoff[i]['handoff_target_applied'].append(targets[j])
            step += 1
            tick=env._quality_tick.detach().cpu().numpy()
            if args.paired_eval:
                box_gates = getattr(env, '_box_gate_sample', None)
                if env._record_box_gates and box_gates is not None:
                    gate_samples.append(box_gates.detach().cpu().numpy())
                phase=env._phase_tick.detach().cpu().numpy()
                clean_ready=env._clean_ready_tick.cpu().tolist()
                recovery=env._recovery_tick.detach().cpu().numpy()
                holds=env._eval_hold_tick.detach().cpu().tolist()
                for i in range(N):
                    if ep_cnt[i]==0:
                        clean_ready_trace[i].append(clean_ready[i])
                        hold_trace[i].append(holds[i])
                        recovery_trace[i].append(recovery[i].copy())
                        phase_trace[i].append(phase[i].copy())
            for i in range(N):
                quality[i].append(tick[i].copy())
            arrived=home.after(env,tick,holds,ep_t,ep_cnt==0) if home is not None else np.zeros(N,bool)
            ep_t += 1
            rendered = env._sim_step_counter % ri == 0
            actual_done = dones.bool().cpu().numpy()
            logical = arrived & ~actual_done
            done = actual_done | logical
            tg = env._rec_targets.detach().cpu().numpy()
            for i in range(N):
                if frames[i]:
                    frames[i][-1]["tg"].append(tg[i])
            if pol_module is not None:
                pol_module.reset(dones.bool())
                if squat is not None:
                    st = torch.as_tensor(ep_t == squat.pre, device=dev)
                    if bool(st.any()):
                        pol_module.reset(st)            # учитель стартует после прелюдии с чистым LSTM
            if args.place_script and not vla and done.any():      # в режиме VLA скриптового учителя постановки нет
                placer.reset(np.nonzero(done)[0])
            if done.any():
                current=dict(success=env._success,strict=env._success_strict,tip=env._tip_seen,nbr=env._nbr_failed,
                             drop=env._dropped,neighbor_on_side=env._neighbor_side,neighbor_off_shelf=env._neighbor_off)
                ef={k:v.detach().cpu().numpy().copy() for k,v in current.items()}
                if actual_done.any():
                    for k,v in ef.items():v[actual_done]=env._end_flags[k].detach().cpu().numpy()[actual_done]
                el = (env._end_lift.cpu().numpy(), env._end_lift_max.cpu().numpy()) if hasattr(env, "_end_lift") else None
                for i in np.nonzero(done)[0]:
                    counted = (not (vla or args.paired_eval)) or ep_cnt[i] < k_per_env
                    succ = bool(ef["success"][i])
                    clean = succ and not (ef["tip"][i] or ef["nbr"][i] or ef["drop"][i])
                    outcome = {"cut": cuts[i], "source":play.rows[i]['start_id'], "env": int(i), "instruction": ep_instr[i], "target_slot": ep_slot[i],
                               "success": succ, "strict": bool(ef["strict"][i]), "clean": clean,
                               "tip": bool(ef["tip"][i]), "nbr": bool(ef["nbr"][i]), "drop": bool(ef["drop"][i]),
                               "steps": int(ep_t[i])}
                    outcome.update(neighbor_on_side=bool(ef["neighbor_on_side"][i]),
                                   neighbor_off_shelf=bool(ef["neighbor_off_shelf"][i]))
                    outcome['neighbor_fell'] = outcome['neighbor_on_side'] or outcome['neighbor_off_shelf']
                    if outcome['neighbor_fell']:
                        succ = clean = False
                        outcome.update(success=False, strict=False, clean=False)
                    if el is not None:          # target_pool: какую банку ряда подняли (>= 4 см на конце эпизода)
                        le, lm = el[0][i], el[1][i]
                        outcome.update(picked_slot=int(np.argmax(le)) if le.max() >= 0.04 else -1,
                                       lift_end_mm=[int(round(v * 1000)) for v in le],
                                       lift_max_mm=[int(round(v * 1000)) for v in lm])
                    if args.place_script and not vla:
                        outcome.update(place_phase=int(placer.phase[i]), tilt0=round(float(placer.tilt0[i]), 3))
                        if counted:
                            place_diag.append(outcome.copy())
                    if body is not None:
                        ok = bool(body.ok(i, float(z_prev[i])))
                        outcome.update(success=ok, strict=ok, clean=ok and float(z_prev[i]) > 0.2, tip=False, nbr=False, drop=False,
                                       h_target=round(float(body.h[i]), 3), pelvis_end=round(float(z_prev[i]), 3))
                        succ, clean = ok, outcome["clean"]
                        if args.body_script == "standup":
                            frames[i] = [f for f in frames[i] if f["t"] >= BodyScript.PRE]
                    if counted:
                        outcome.update(env_episode=int(serial[i]), peak_ready_run=int(max(row[-1] for row in quality[i])))
                        if home is not None:
                            outcome['home10']=bool(arrived[i] and not outcome['neighbor_fell'])
                            home.save(out,i,outcome)
                        attempts.write(json.dumps(outcome)+'\n')
                        attempts.flush()
                        stats["episodes"] += 1
                        for k in ("success", "strict", "clean", "tip", "nbr", "drop"):
                            stats[k] += int(outcome[k])
                        if args.paired_eval:
                            env._phase_recorder.call('save',out,int(i),outcome,play.rows[i],args.seed,args.policy_seed)
                            if gate_samples and len(gate_samples) == ep_t[i]:
                                values = np.stack([batch[i] for batch in gate_samples])
                                np.savez_compressed(out/f'box_gates_{i:02d}.npz', force_n=values[:,:5],
                                    contacts=values[:,5:10].astype(bool), thumb_opposition=values[:,10].astype(bool),
                                    palm_opposition=values[:,11].astype(bool), grasp=values[:,12].astype(bool),
                                    threshold_n=float(cfg.contact_force_threshold), wrap_min_bottom_m=float(cfg.wrap_min_bottom),
                                    span_m=float(cfg.opp_min_span), source=play.rows[i]['start_id'], cut=int(outcome['cut']))
                            trace=np.stack(quality[i])
                            held=np.asarray(hold_trace[i],dtype=bool)
                            assert len(trace)==len(held)==ep_t[i] and serial[i]==0
                            np.savez_compressed(out/f'trace_{i:02d}.npz',physics50=trace,held=held,phase=np.stack(phase_trace[i]),recovery50=np.stack(recovery_trace[i]),
                                                handoff_joint_names=np.asarray(handoff_names),
                                                **{k: np.asarray(v) for k,v in handoff[i].items()},
                                                clean_ready=np.asarray(clean_ready_trace[i], dtype=bool))
                        if vla or args.paired_eval:
                            results.append(outcome)
                            ep_cnt[i] += 1
                        keep = args.keep == "all" or (args.keep == "success" and succ) or \
                            (args.keep == "clean" and clean)
                        if sink is not None and keep and len(frames[i]) >= args.min_frames:
                            sink.submit(frames[i], outcome, quality[i])
                            stats["kept"] += 1
                    frames[i] = []
                    quality[i]=[]
                    serial[i]+=1
                    ep_t[i] = 0
                    queues[i].clear()
                    previous_frames[i] = None
                    lqueues[i].clear()
                if body is not None:
                    body.reset(np.nonzero(done)[0])
            stale = done.copy() if rendered else (stale | done)
            rendered_prev = rendered
            if step % 50 == 0:
                e = max(stats["episodes"], 1)
                print(f"[rec] шаг {step}/{args.steps} {step / (time.time() - t0):.1f} шаг/с: эпизодов {stats['episodes']}, "
                      f"успех {stats['success'] / e:.3f}, чистых {stats['clean'] / e:.3f}, сохранено {stats['kept']}"
                      + (f", латентность VLA {np.mean(latencies):.3f} с" if latencies else ""), flush=True)
            if not vla and args.target_eps and stats["kept"] >= args.target_eps:
                print(f"[rec] набрано {stats['kept']} эпизодов на шаге {step}", flush=True)
                break
    if args.paired_eval:
        assert len(results)==N and {r['env'] for r in results}==set(range(N))
    if pose_policy is not None and hasattr(pose_policy,'wrist_trace'):
        state=torch.stack(pose_policy.wrist_trace).detach().cpu().numpy()
        np.savez_compressed(out/'pose_execution.npz',goal=state[:,:,:3],measured=state[:,:,3:6],
                            wrist=state[:,:,6:9],wrist_quat_wxyz=state[:,:,9:13],
                            ik_body=pose_policy.env.robot.body_names[pose_policy.body],
                            wrist_body=pose_policy.env.robot.body_names[pose_policy.trace_wrist_id])
    (out/"close_ticks.json").write_text(json.dumps(pose_policy.close_tick.tolist()))
    attempts.close()
    if sink is not None:
        sink.close()
    e = max(stats["episodes"], 1)
    summary = dict(meta_base, mode="pose_ik", steps=step, sec=round(time.time() - t0, 1),
                   num_envs=N, **stats,
                   SR=stats["success"] / e, strict_SR=stats["strict"] / e, clean_rate=stats["clean"] / e,
                   tip_rate=stats["tip"] / e, nbr_rate=stats["nbr"] / e, drop_rate=stats["drop"] / e,
                   frames_saved=sink.frames_saved if sink else 0)
    if place_diag:
        summary["place_diag"] = place_diag_summary(place_diag)
        print("PLACE_DIAG " + json.dumps(summary["place_diag"], ensure_ascii=False), flush=True)
    if results and "picked_slot" in results[0]:
        from collections import Counter
        summary["picked_hist"] = dict(sorted(Counter(r["picked_slot"] for r in results).items()))
        print("PICKED " + json.dumps(summary["picked_hist"]), flush=True)
    if vla:
        summary["inference_latency_mean_s"] = float(np.mean(latencies)) if latencies else None
        summary["episodes_detail"] = results
        summary["vla_exec"] = args.vla_exec
    (out / ("vla_result.json" if vla else "record_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print("RECORD_RESULT " + json.dumps({k: summary[k] for k in (
        "mode", "episodes", "SR", "strict_SR", "clean_rate", "tip_rate", "nbr_rate", "drop_rate", "kept",
        "frames_saved", "steps", "sec")}, ensure_ascii=False), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
