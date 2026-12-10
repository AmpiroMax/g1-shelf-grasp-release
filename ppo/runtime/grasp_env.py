"""Direct-workflow RL env: G1 + Inspire hand grasps one object on a shelf.

Episode layout (per env):
  phase 0 (grasp): the hand spawns next to the object (arm joints come from a
    precomputed pre-grasp grid + noise, fingers half-closed + noise, sometimes
    wildly randomized). The policy controls elbow + wrist + all fingers and
    must wrap the object and lift it a few cm off the board.
  phase 1 (retract): optional shaping after a stable lift (shoulder pull).
    Success no longer requires retract: it matches the extract-demo trigger —
    valid grasp + can off the shelf for a few stable ticks (then a script can
    pull the can out).

One policy per object: set `object_name` in the cfg ("tuna_can" / "cola_can" /
"duff_can"). Requires pregrasp_grid_<object>.npz (see pregrasp_grid.py).
"""

import sys
from pathlib import Path

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul, quat_rotate_inverse

_PROJECT_ROOT = Path(__file__).parent.resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from policies import CLOSED_POSE  # noqa: E402
from robot_cfg import (  # noqa: E402
    HAND_BASE_BODY_NAME,
    RIGHT_ARM_JOINT_NAMES,
    RIGHT_FINGERTIP_BODIES,
    RIGHT_HAND_FINGERS,
    RIGHT_HAND_JOINT_NAMES,
    make_g1_inspire_cfg,
)
from scene_builder import (  # noqa: E402
    OBJECTS,
    SHELF_ASSET_KEY,
    SHELF_DISTANCE,
    SHELF_YAW_DEG,
    get_assets_lib,
    resolve_item_spawn,
    yaw_quat,
)

# Policy-controlled arm joints (shoulder is scripted, see module docstring).
CTRL_ARM_JOINT_NAMES = [
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
SHOULDER_JOINT_NAMES = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
]
FINGER_ORDER = list(RIGHT_HAND_FINGERS.keys())  # thumb..pinky

# Policy-controlled joints, in action order. The SHOULDER is now controlled by
# the policy in phase 0 (so the hand can actually reach the can); in phase 1
# (retract) the shoulder columns are overridden by the scripted pull-back.
ACT_JOINT_NAMES = SHOULDER_JOINT_NAMES + CTRL_ARM_JOINT_NAMES + RIGHT_HAND_JOINT_NAMES
NUM_ACTIONS = len(ACT_JOINT_NAMES)  # 3 + 4 + 12 = 19
# Everything spatial is expressed in the PALM frame (no world coordinates):
#   ctrl q(19) + ctrl dq(19)
#   + obj rel pos(3) + obj rel lin vel(3) + obj rel quat(4) + obj rel ang vel(3)
#   + gravity dir in palm(3)                      # the only "which-way-is-up" cue
#   + fingertip->obj-center vec(5*3=15) + fingertip surface dist(5)
#   + contact flags(5) + contact force mag(5) + contact force dir(5*3=15)
#   + can surface points in palm frame (center + 5 top rim + 5 bottom rim)(11*3=33)
#   + height above shelf(1) + phase(1) + retract progress(1) + last action(19)
NUM_OBS_CLASSIC = 154
NUM_OBS = NUM_OBS_CLASSIC  # alias; cfg may use NUM_OBS_NEIGHBORS
# Optional append (obs_variant="neighbors"): K nearest clutter objects to the palm
#   per neighbor: dist(1) + roll,pitch,yaw(3). Missing → dist=-0.1, angles=0.
NEIGHBOR_K = 5
NEIGHBOR_FEAT = 4  # dist, roll, pitch, yaw
NUM_OBS_NEIGHBORS = NUM_OBS_CLASSIC + NEIGHBOR_K * NEIGHBOR_FEAT  # 174
NEIGHBOR_DIST_PAD = -0.1

# Object approximated as an upright cylinder for the (object-agnostic) surface
# distance used by the envelop reward. Only these two numbers change per object;
# the reward/obs code stays identical. For genuinely non-convex geometry later
# this is where an SDF / mesh-nearest-point query would slot in.
OBJECT_GRASP_SIZE = {              # (radius_m, half_height_m)
    # NOTE: the can USD origin sits at the BASE of the can, not its center, so
    # the geometric center is root + half_height*axis (see _obj_center). Measured
    # cola body spans ~0.15 m in z -> half_height 0.075.
    "cola_can": (0.033, 0.075),
    "tuna_can": (0.043, 0.021),
    "duff_can": (0.033, 0.075),
    # Real2Sim mustard bottle: USD origin at the geometric CENTER, body spans
    # z in [-0.079, +0.10] -> ~0.09 half-height, ~0.03 grasp radius at the body.
    "mustard": (0.030, 0.090),
}

# Vertical offset (m) from the USD ROOT origin DOWN to the object's lowest point.
# Cans are modelled with the origin at their base (offset 0). The mustard USD
# has its origin at the center, so its base is 0.079 m BELOW the root -> it must
# be spawned that much HIGHER or it clips through the board and topples.
OBJECT_BASE_OFFSET = {
    "cola_can": 0.0,
    "tuna_can": 0.0,
    "duff_can": 0.0,
    "mustard": 0.079,
}

# Height (m) of the object's grasp CENTER above its settled ROOT z. For the
# base-origin cans this is half_height; for the center-origin mustard the root
# already sits near the center, so it is ~0. Used to aim the pre-grasp palm.
OBJECT_CENTER_ABOVE_ROOT = {
    "cola_can": 0.075,
    "tuna_can": 0.021,
    "duff_can": 0.075,
    "mustard": 0.0,
}

# Asymmetric critic / auxiliary-head observation groups (see grasp_policy.py):
#   privileged: mass(1) + friction(1) + true obj lin vel(3) + true obj ang vel(3)
#               + tilt(1) + fingertip surface dist(5)          -> critic + sys-id
#   aux_target: obj rel pos in palm(3) + finger force mags(5)  -> forward model
PRIV_DIM = 14
AUX_DIM = 8

# per-episode domain randomization ranges for system identification
MASS_SCALE_RANGE = (0.7, 1.3)
FRICTION_RANGE = (1.0, 2.5)

# Human-readable names for every scalar, in the exact order they are packed in
# _get_observations. Single source of truth for TensorBoard diagnostics.
_CTRL_JOINTS = ACT_JOINT_NAMES  # 19, action order (shoulder + elbow/wrist + hand)


def _build_obs_names():
    xyz = ("x", "y", "z")
    pol = []
    pol += [f"q/{j}" for j in _CTRL_JOINTS]
    pol += [f"dq/{j}" for j in _CTRL_JOINTS]
    pol += [f"obj_rel/{a}" for a in xyz]
    pol += [f"obj_vel/{a}" for a in xyz]
    pol += [f"obj_quat/{a}" for a in ("w", "x", "y", "z")]
    pol += [f"obj_ang/{a}" for a in xyz]
    pol += [f"gravity/{a}" for a in xyz]
    pol += [f"ftip/{f}_{a}" for f in FINGER_ORDER for a in xyz]
    pol += [f"surf/{f}" for f in FINGER_ORDER]
    pol += [f"contact/{f}" for f in FINGER_ORDER]
    pol += [f"force_mag/{f}" for f in FINGER_ORDER]
    pol += [f"force_dir/{f}_{a}" for f in FINGER_ORDER for a in xyz]
    _canpt = ["center"] + [f"top{i}" for i in range(5)] + [f"bot{i}" for i in range(5)]
    pol += [f"canpt/{p}_{a}" for p in _canpt for a in xyz]
    pol += ["height", "phase", "progress"]
    pol += [f"act/{j}" for j in _CTRL_JOINTS]
    return pol


def _build_neighbor_obs_names(k: int = NEIGHBOR_K):
    names = []
    for i in range(k):
        names += [f"nbr{i}/dist", f"nbr{i}/roll", f"nbr{i}/pitch", f"nbr{i}/yaw"]
    return names


def _build_priv_aux_names():
    xyz = ("x", "y", "z")
    priv = ["mass", "friction"]
    priv += [f"obj_vel_true/{a}" for a in xyz]
    priv += [f"obj_ang_true/{a}" for a in xyz]
    priv += ["tilt"]
    priv += [f"surf_true/{f}" for f in FINGER_ORDER]
    aux = [f"obj_rel/{a}" for a in xyz] + [f"force_mag/{f}" for f in FINGER_ORDER]
    return priv, aux


POLICY_OBS_NAMES_CLASSIC = _build_obs_names()
POLICY_OBS_NAMES_NEIGHBORS = POLICY_OBS_NAMES_CLASSIC + _build_neighbor_obs_names()
POLICY_OBS_NAMES = POLICY_OBS_NAMES_CLASSIC  # default export; env may use neighbors
PRIV_OBS_NAMES, AUX_OBS_NAMES = _build_priv_aux_names()
ACTION_NAMES = list(_CTRL_JOINTS)
assert len(POLICY_OBS_NAMES_CLASSIC) == NUM_OBS_CLASSIC
assert len(POLICY_OBS_NAMES_NEIGHBORS) == NUM_OBS_NEIGHBORS
assert len(PRIV_OBS_NAMES) == PRIV_DIM
assert len(AUX_OBS_NAMES) == AUX_DIM

FINGERTIP_SENSOR_BODIES = {
    "thumb": "R_thumb_.*",
    "index": "R_index_.*",
    "middle": "R_middle_.*",
    "ring": "R_ring_.*",
    "pinky": "R_pinky_.*",
}

# --- RL scene geometry (shared with pregrasp_grid.py) ---
# The benchmark spawns the robot at x=0.10 with items at the very board edge
# (setback 0.25). For RL the robot stands further back and items sit deeper
# on the board.
# Base ~0.5 m from the items: the arm works near full extension instead of
# being crammed against the shelf.
ROBOT_INIT_POS = (-0.15, 0.0, 0.76)
RL_ITEM_SETBACK = 0.20  # m from shelf center plane toward the robot


@configclass
class GraspSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = None
    item: RigidObjectCfg = None
    shelf: RigidObjectCfg = None
    backstop: RigidObjectCfg = None

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class G1GraspEnvCfg(DirectRLEnvCfg):
    # task
    object_name: str = "cola_can"
    grid_path: str | None = None  # default: rl/pregrasp_grid_<object>.npz
    # cylinder proxy for the object-agnostic envelop reward (set per object)
    object_radius: float = 0.033
    object_half_height: float = 0.061
    # "classic" = 154-D (legacy W3); "neighbors" = 174-D (+ K clutter feats)
    obs_variant: str = "classic"
    neighbor_k: int = NEIGHBOR_K
    # Dense-neighbor penalties (used when subclass provides clutter; else 0).
    # Default = 1/20 of the post-R5 levels (those still taught avoidance).
    # Override via --env for ablations (0 = off; -0.4/-0.02/-0.01 = "current").
    pen_neighbor_tilt: float = -0.02
    neighbor_tilt_deadband: float = 0.50  # rad (~29 deg) before tilt pen
    pen_neighbor_move: float = -0.001    # per m/s lin vel of near neighbors
    pen_neighbor_ang: float = -0.0005    # per rad/s ang vel of near neighbors
    neighbor_reward_clip: float = 5.0    # |neighbor_pen| cap per step (pre-sum)
    # Per-component |r| clamp before sum (stops exploding terms when objects fly).
    reward_term_clip: float = 100.0
    # On NaN/Inf physics: zero reward + truncate, and also scrub this many
    # *previous* transitions from the rollout (don't learn the pre-blow-up actions).
    nan_truncate_lookback: int = 12

    decimation = 4
    episode_length_s = 7.0  # 350 control steps @ 50 Hz
    action_space = NUM_ACTIONS
    observation_space = NUM_OBS_CLASSIC

    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=4)
    scene: GraspSceneCfg = GraspSceneCfg(
        num_envs=1024, env_spacing=4.0, replicate_physics=False)

    # --- action scaling (rad per control step, applied to PD targets) ---
    shoulder_action_scale = 0.03    # policy drives the shoulder in phase 0
    arm_action_scale = 0.04
    hand_action_scale = 0.08

    # --- reset randomization ---
    y_range = (-0.22, 0.22)        # lateral object spawn range on the board
    shoulder_noise = 0.02           # rad, uniform
    arm_noise = 0.08                # rad, elbow + wrist (more start-pose variety)
    finger_open_frac = 0.15         # reset finger pose = this * closed (mostly open)
    finger_noise = 0.15             # rad around the open pose
    crazy_finger_prob = 0.10        # chance to fully randomize 1-3 fingers

    # --- phase logic ---
    # We only want a small lift (2-3 cm) followed quickly by a short pull-in.
    lift_threshold = 0.01           # m above settled height (lift/hold band lo)
    lift_band_hi = 0.03             # m upper edge; lifting higher stops paying
    # HARD target band for the held can: lift to 1-3 cm and keep it there. Going
    # above 3 cm or dropping below 1 cm while holding in the air is penalized, so
    # the policy learns "lift a little, then hold steady" instead of hoisting /
    # sagging / bouncing the can up and down.
    height_target_lo = 0.01
    height_target_hi = 0.03
    pen_height = -6.0               # per m outside the [1,3]cm band while holding
    # consecutive stable steps required to trigger retract, RANDOMIZED per episode
    # ~ N(mean, std) clamped to [min, max]: mean 5, std 2.5 -> ~66% in [3,8],
    # ~99% in [1,10]. Sometimes only a couple of steps are needed (policy stumbles
    # into "pull now"), sometimes many (must hold the arm steady) -> it learns both.
    stable_steps = 8                # (kept for reference; overridden by _stable_req)
    stable_req_mean = 5.0
    stable_req_std = 2.5
    stable_req_min = 1
    stable_req_max = 10
    stable_lin_vel = 0.30           # m/s max object speed while "stable" (a freshly
                                    # grasped can always drifts a little)
    stable_ang_vel = 1.5            # rad/s
    # partial "settle" reward: smooth gradient toward holding the lifted can STILL
    # and upright (not a binary gate), so the policy has a signal to slow down and
    # keep the arm steady instead of jittering the can around.
    rew_settle = 0.5
    settle_vel_scale = 0.2          # m/s scale in exp(-lin_vel/scale)
    settle_tilt_scale = 0.4         # rad scale in exp(-tilt/scale): the settle reward
                                    # now decays smoothly with tilt, so there is a
                                    # gradient to STRAIGHTEN the can even from ~55 deg
                                    # (a binary upright gate gave zero signal there)
    stable_tilt = 0.6               # rad max tilt while "stable" (a bit of lean ok)
    # --- SUCCESS v3 (утверждено 2026-08-09, см. ANALYSIS_SR1.md п.4) ---
    # Хват thumb+>=2, банка в воздухе (по силе контакта с полкой), подъём в
    # [1,6] см, наклон < 15 град, спокойно (|v|<0.3, |w|<1) 10 тиков подряд.
    # Ретракт/экстракция — скриптовый слой сверху, НЕ часть успеха.
    success_tilt = 0.26             # rad (~15 deg) max tilt at terminal success
    success_lin_vel_max = 0.30      # m/s while success-ready
    success_ang_vel_max = 1.0       # rad/s while success-ready
    success_lift_hi = 0.06          # m; higher than this is swinging, not holding
    success_ready_ticks = 10        # consecutive ready ticks (0.2 s) → success
    # Рампа гейта hold-ревордов (НЕ успеха): probe показал аттрактор «банка в
    # 3-5 мм над доской» — между ним и полосой успеха мёртвая зона без дохода,
    # которую разведка не пересекает. Гейт стартует там, где политика уже
    # живёт, и ползёт к lift_threshold за hold_gate_ramp_steps env-шагов.
    hold_gate_start = 0.003         # m; начальный порог оплачиваемого удержания
    hold_gate_ramp_steps = 20000    # env-шагов до порога lift_threshold (~200 итер)
    retract_steps = 90              # control steps for the shoulder pull-back
    success_pull_dx = 0.05          # legacy retract pull (no longer gates success)
    contact_force_threshold = 0.5   # N (can<->finger contact via the item sensor)
    squeeze_force_limit = 30.0      # N, above this the grip is "crushing"

    # --- grasp security / stability shaping ---
    # A lift only counts with a proper grasp: thumb + >=2 opposing (>=3 fingers).
    # Reward then scales x1/x2/x3 with 3/4/5 fingers in contact, and is scaled
    # by how STILL the can is (little spin about its own axis) and how upright.
    grip_mult_max = 3.0             # cap of the per-finger multiplier
    spin_stab_scale = 0.7           # exp(-scale*|spin|) about the can's own axis
    # tilt scales the reward DOWN to a floor (not to zero): an upright grasp is
    # worth full reward, a fully horizontal ("rescued") grasp still earns half.
    tilt_min_factor = 0.2           # reward floor when the can is fully horizontal
                                    # (0.5 let the policy farm half-reward for a
                                    # horizontal "rescued" grasp -> lowered so a
                                    # tilted hold is clearly worse than an upright one)
    tilt_full = 1.5708              # rad (90 deg) at which the floor is reached

    # --- termination ---
    drop_hand_dist = 0.30           # m object-to-palm -> dropped
    fell_below = 0.08               # m below settle height -> knocked off
    # Опрокинул банку (не держа её) -> эпизод окончен. Видео A5 показало режим
    # «опрокинул и доил»: у лежащей банки tilt~90 град, успех v3 (tilt<15) с
    # этого момента недостижим, но пакет за контакты продолжал капать, поэтому
    # опрокидывание было выгодной стратегией. Терминация убирает этот доход
    # целиком и экономит 300+ шагов бесполезного эпизода.
    tip_terminate_tilt = 0.79       # rad (~45 deg) без хвата -> terminated
    # Масса объекта. Историческая S3 (lifted_rate 0.95) училась на 0.20 кг;
    # 0.35 я поставил против "лёгкую банку разгоняет любой тычок", но эту
    # проблему уже решают трение полки + angular damping + задний упор, а
    # утяжеление на 75% сделало отрыв от доски заметно труднее (проба A10:
    # банка на полке 94.6% времени при валидном хвате в 35%).
    object_mass = 0.25              # kg
    # Задний упор: моё добавление, которого НЕ было в исторических ранах
    # W1-W3 (lifted 0.98). Держим выключаемым, чтобы можно было честно
    # сравнить с их конфигом.
    use_backstop: bool = True
    # Терминация БЕЗ штрафа оказалась бесплатной кнопкой "рестарт": политика
    # подходила (собирая телескопический approach ~14/эпизод), опрокидывала
    # банку, эпизод обрывался и цикл повторялся -- tipped_frac совпал с 1/ep_len,
    # т.е. так кончались ПРАКТИЧЕСКИ ВСЕ эпизоды. Нужен штраф, который делает
    # цикл невыгодным, но не настолько большой, чтобы породить страх лезть
    # (урок R8b): approach за эпизод ~14, поэтому -8 обнуляет выгоду цикла,
    # оставляя подход-с-хватом прибыльным.
    pen_tip = -8.0                  # one-time on tipping the can over

    # --- reward weights (phase-structured) ---
    # Passive per-step terms are small and offset by the time penalty:
    # idling must be net-negative, profit requires lifting + retracting.
    rew_reach = 0.1                 # small always-on exp-shaped palm-to-can dist
    # approach is a PROGRESS reward on the mean fingertip->surface distance,
    # paid only BEFORE the first can contact and symmetric (closing pays,
    # retreating costs the same) so hovering / oscillating cannot farm it -- it
    # telescopes to the total distance actually closed.
    rew_approach = 3.0
    rew_first_contact = 2.0         # one-time bonus the first time a finger touches
    pen_pretip = -3.0               # per rad the can tips FURTHER (event, not state)
    rew_contact = 0.1               # per finger in contact (dense shaping)
    # graded closure bridge: thumb-gated, grows with each extra opposing finger
    # (thumb+1 -> 1x, thumb+2 -> 2x, thumb+3 -> 3x, thumb+4 -> 4x). Smoothly
    # guides touch -> full wrap so there is no cliff before valid_grasp.
    rew_wrap = 0.3
    rew_valid_grasp = 0.8           # thumb + >=2 opposing fingers in contact
    grasp_reward_budget = 80        # steps/episode the grasp/contact reward pays
                                    # (longer, so building a real grip is worth it)
    rew_lift_progress = 8.0         # per (height delta / 0.01 m), clamped;
                                    # gated on a valid grasp, x finger & stability
    # Плотный ДОХОД ОТ ВЫСОТЫ (урок A2/A3): пороговые hold-реворды с занятостью
    # ~0.1% не бутстрапятся — политика не открывает оплачиваемую зону. Этот терм
    # платит каждый шаг честного хвата в воздухе пропорционально высоте (кап на
    # 3 см), давая непрерывный градиент «выше = лучше» прямо из аттрактора
    # «банка в миллиметрах над доской». Фармится только желаемым поведением.
    rew_altitude = 3.0              # per-step at full 3 cm while grasped in air
    # Доход за высоту домножается на "спокойствие" exp(-|w|/scale): проба A6
    # показала, что банка крутится в пальцах на 2.25 рад/с (p50), а гейт успеха
    # требует <1.0 — при этом трясти её на 6 мм было так же выгодно, как держать
    # ровно. Теперь высокий доход платят только за ПОДНЯЛ И УСПОКОИЛ.
    altitude_calm_scale = 1.0       # rad/s; при 2.25 рад/с доход падает ~в 10 раз
    rew_stable_hold = 0.6           # lifted into band, slow, upright, x fingers
    rew_phase_bonus = 15.0          # one-time on entering retract
    rew_hold_retract = 0.6          # per step holding (valid grasp) during retract
    rew_success = 100.0             # must beat dense neighbor/drop path economics
    pen_drop = -15.0                # scaled x1/x2/x3 by the grip held before drop
    pen_fell = -10.0
    pen_push = -0.5                 # sliding the can around before grasping
    pen_squeeze = -0.1              # per step of crushing-level grip force
    # Прямой штраф за кручение УДЕРЖИВАЕМОЙ банки. До него вращение душило
    # доход только через множители (spin_factor в secure_mult, calm в altitude),
    # т.е. "не верти" выражалось как отсутствие награды — слабый сигнал, который
    # вдобавок убивал стимул поднимать. Теперь это отдельный аддитивный штраф,
    # а множители можно ослабить (см. spin_stab_scale / altitude_calm_scale).
    pen_obj_spin = -0.1             # per rad/s of |w| while holding a valid grasp
    obj_spin_clip = 5.0             # rad/s cap for that penalty
    pen_action_rate = -0.002        # small: don't freeze the hand
    pen_time = -0.05                # per step, creates urgency
    # --- smooth-hold shaping: stop the "grab it, swing the arm sideways and bang
    # the can on the shelf" behaviour. All gated on holding an already-lifted can
    # (valid grasp + was_lifted) so they never punish the approach/close phase.
    pen_swing = -0.8                # per m/s HORIZONTAL can speed (anti sideways swing);
                                    # phase-0 only so it never fights the retract pull
    pen_shake = -2.0                # per m/s VERTICAL can speed (anti up/down shaking)
    pen_sink = -5.0                 # EXTRA per m/s of DOWNWARD can speed -- lowering /
                                    # dropping the can is punished much harder than
                                    # rising, so it stops bobbing the can down
    pen_can_accel = -0.4            # per m/s velocity CHANGE step-to-step (anti jerk);
                                    # phase-0 only so it does not block the pull start
    can_accel_clip = 3.0            # m/s cap on the per-step velocity change term
    pen_can_shelf = -2.0            # per step the HELD (already-lifted) can hits shelf
    # direct penalty when the ARM (shoulder/elbow/wrist links, NOT the hand or
    # fingers) touches the shelf -- the honest signal against jamming into it
    pen_arm_shelf = -0.5            # per step any arm link is in shelf contact
    arm_shelf_force = 1.0           # N; net contact force above this = touching

    # --- new shaping terms (fingertips / grip quality / posture) ---
    # Fingertip PROXIMITY guides the approach but is BUDGETED (paid only the
    # first N steps/episode) so the policy cannot farm reward by just hovering
    # next to the can -- after the budget it must progress to a grasp+lift.
    rew_envelop = 0.0               # DISABLED: folded into the progress-based approach
    envelop_budget = 150            # steps/episode the approach shaping is paid
    rew_opposition = 0.2            # opposed, balanced normal forces (force closure)
    opposition_force_ref = 10.0     # N, scale for the opposition geometric mean
    pen_slip = -0.05                # object sliding in-hand while held (small!)
    pen_force_var = -0.02           # uneven force distribution across fingers
    pen_tilt_lift = -1.0            # per rad of tilt (beyond deadband) while the can
                                    # is grasped/lifted -> pushes the can upright and
                                    # kills the "grab it lying down" horizontal farm
    tilt_deadband = 0.14            # rad (~8 deg): below this tilt is free, beyond it
                                    # is penalized -> aims for an ~8 deg upright lift
    pen_contact_churn = -0.02       # contacts flickering on/off while grasping
    rew_retract_progress = 8.0      # per (dx toward robot / 0.01 m) while held
    pen_posture = -0.05             # controlled joints pushed against their limits
    posture_margin = 0.15           # rad from a limit before the penalty starts
    # keep the palm AT the can's height (phase 0) so it stops reaching over the
    # top and knocking the can down instead of wrapping it from the side
    rew_palm_align = 0.0            # DISABLED: 3D approach distance already covers it
    # "straddle": reward EVERY fingertip hugging the can surface (not just the
    # nearest, which envelop's mean already covers) -- pushes all fingers onto
    # the can so a real multi-finger wrap forms. Budgeted with the approach.
    rew_straddle = 0.0              # DISABLED: folded into the progress-based approach

    # --- careful upright hold (the MAIN "hold it steady" reward) ---
    # Paid while a valid (>=4-finger) grasp holds the can IN THE AIR -- detected
    # by the can<->shelf CONTACT sensor, NOT by height -- and the can is upright
    # and not rotating. Orientation must stay within `careful_angle` of the pose
    # captured when the hold began; the reward ramps up over `careful_ramp` ticks
    # so a long, steady hold is worth a lot. If the can starts rotating the
    # reward stops and a brief penalty applies; once it settles again (angular
    # velocity drops) the reference is re-captured at the new pose and the reward
    # resumes -- teaching the policy to hold the can still by its rotation angles.
    rew_careful_hold = 2.0          # per-step at full ramp (big, sustained)
    careful_ramp = 15               # ticks to reach the full per-step reward
    careful_angle = 0.05            # rad (~2.9 deg) allowed orientation drift
    careful_ang_vel = 0.3           # rad/s below which the can counts as "settled"
    pen_careful = -0.3              # brief penalty while the can is rotating
    shelf_contact_force = 0.5       # N; above this the can is touching the shelf
    rew_fifth_finger = 0.5          # bonus when ALL five fingers hold in the air
    upright_tilt = 0.175            # rad (~10 deg) max tilt for a valid hold/success:
                                    # a lift held within 8-10 deg counts as "careful"

    def __post_init__(self):
        self.viewer.eye = (2.0, -1.8, 1.7)
        self.viewer.lookat = (0.3, 0.0, 0.9)

        variant = (self.obs_variant or "classic").strip().lower()
        if variant not in ("classic", "neighbors"):
            raise ValueError(f"obs_variant must be classic|neighbors, got {variant!r}")
        self.obs_variant = variant
        self.observation_space = (
            NUM_OBS_NEIGHBORS if variant == "neighbors" else NUM_OBS_CLASSIC)

        if self.object_name in OBJECT_GRASP_SIZE:
            self.object_radius, self.object_half_height = \
                OBJECT_GRASP_SIZE[self.object_name]

        self.scene.robot = make_g1_inspire_cfg(init_pos=ROBOT_INIT_POS)

        lib = get_assets_lib()
        self.scene.shelf = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/shelf",
            spawn=sim_utils.UsdFileCfg(
                usd_path=lib[SHELF_ASSET_KEY].asset_file_path,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(SHELF_DISTANCE, 0.0, 0.0), rot=yaw_quat(SHELF_YAW_DEG)),
        )
        item_usd, item_mass_props = resolve_item_spawn(OBJECTS[self.object_name][0])
        # --- физика объекта (см. ANALYSIS_SR1.md п.5): банки катались из-за
        # 1) average-combine трения со скользкой полкой (пара получала половину
        #    трения банки) -> в _randomize_dynamics трение ПОЛКИ тоже
        #    поднимается до 1.5 (combine mode в этой версии isaaclab через cfg
        #    не задаётся, но average от (1.0..2.5, 1.5) даёт паре 1.25-2.0);
        # 2) отсутствия rolling resistance в PhysX (опрокинутый цилиндр катится
        #    вечно при любом трении) -> angular_damping гасит качение;
        # 3) нереально лёгкой банки (0.20 кг) -> 0.35 кг (найдено ещё в
        #    скриптовых экспериментах: лёгкую банку разгоняет любой тычок).
        if item_mass_props is not None:
            item_mass_props = sim_utils.MassPropertiesCfg(mass=self.object_mass)
        self.scene.item = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/item",
            spawn=sim_utils.UsdFileCfg(
                usd_path=item_usd,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    angular_damping=0.2,
                ),
                mass_props=item_mass_props,
                activate_contact_sensors=True,  # needed for the can<->shelf sensor
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(SHELF_DISTANCE - RL_ITEM_SETBACK, 0.0, 1.02)),
        )
        # Задний упор за банкой. Свободно стоящую банку (15 см высотой при
        # 6.6 см диаметра) пальцы физически не могут обойти, чтобы обхватить, —
        # они её сметают: в A9 доля опрокидываний держалась ровно на 1/ep_len
        # (т.е. так кончался КАЖДЫЙ эпизод) и не сдвинулась даже под штрафом -8
        # за 291 итерацию. Это геометрия, а не экономика. Упор уже был найден
        # в scene_builder.add_single_shelf_object_to_scene для той же проблемы,
        # но в RL-среду его не переносили. Он позволяет прижать банку и
        # обхватить её вместо того, чтобы толкать. Ширина 0.6 м покрывает весь
        # диапазон спавна по y, высота — от доски вверх на 22 см.
        self.scene.backstop = None if not self.use_backstop else RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/backstop",
            spawn=sim_utils.CuboidCfg(
                size=(0.02, 0.6, 0.22),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.4, 0.4, 0.45)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(SHELF_DISTANCE - RL_ITEM_SETBACK + 0.055, 0.0, 1.088),
                rot=(1.0, 0.0, 0.0, 0.0)),
        )
        for finger, body in FINGERTIP_SENSOR_BODIES.items():
            setattr(self.scene, f"contact_{finger}", ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + body,
                update_period=0.0,
                history_length=3,
            ))
        # single contact sensor ON THE CAN, filtered against the shelf AND each
        # fingertip. force_matrix_w[:, 0, 0] = can<->shelf (tells us if the can is
        # in the air, by force not height); [:, 0, 1:6] = can<->each finger (an
        # authoritative per-finger grasp contact -- a finger braced on the shelf
        # is simply not in contact with the can, so it cannot fake a grasp).
        self.scene.item_contacts = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/item",
            update_period=0.0,
            history_length=3,
            filter_prim_paths_expr=(
                ["{ENV_REGEX_NS}/shelf"]
                + ["{ENV_REGEX_NS}/Robot/" + RIGHT_FINGERTIP_BODIES[f]
                   for f in FINGER_ORDER]
                # backstop идёт ПОСЛЕДНИМ (колонка 6): иначе сдвинулись бы
                # индексы shelf(0) / пальцев(1..5) во всём коде. Когда упора
                # нет, фильтр не добавляем -- иначе PhysX ругается, что паттерн
                # не сматчился, а колонки 6 просто не будет (код это учитывает).
                + (["{ENV_REGEX_NS}/backstop"] if self.use_backstop else [])
            ),
        )
        # arm links (shoulder/elbow/wrist, NOT hand/fingers): in the grasp scene
        # the only thing near these is the shelf, so their net contact force is
        # effectively arm<->shelf -- used for a direct anti-jamming penalty.
        self.scene.arm_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/right_(shoulder|elbow|wrist).*",
            update_period=0.0,
            history_length=3,
        )


class G1GraspEnv(DirectRLEnv):
    cfg: G1GraspEnvCfg

    def __init__(self, cfg: G1GraspEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev = self.device

        self.robot: Articulation = self.scene["robot"]
        self.item: RigidObject = self.scene["item"]

        def jids(names):
            ids, _ = self.robot.find_joints(names, preserve_order=True)
            return torch.tensor(ids, dtype=torch.long, device=dev)

        self._shoulder_ids = jids(SHOULDER_JOINT_NAMES)
        self._ctrl_arm_ids = jids(CTRL_ARM_JOINT_NAMES)
        self._hand_ids = jids(RIGHT_HAND_JOINT_NAMES)
        self._arm7_ids = jids(RIGHT_ARM_JOINT_NAMES)
        # action/target joints, in action order: shoulder(3) + elbow/wrist(4) + hand(12)
        self._act_ids = torch.cat(
            [self._shoulder_ids, self._ctrl_arm_ids, self._hand_ids])
        # column blocks inside the 19-wide action/target vector
        self._sh_cols = slice(0, 3)
        self._hand_cols0 = 3 + len(CTRL_ARM_JOINT_NAMES)  # 7 (hand starts here)

        self._hand_body_id = self.robot.find_bodies([HAND_BASE_BODY_NAME])[0][0]

        # order of shoulder/elbow/wrist joints inside the 7-joint grid rows
        arm_name_to_col = {n: i for i, n in enumerate(RIGHT_ARM_JOINT_NAMES)}
        self._grid_shoulder_cols = torch.tensor(
            [arm_name_to_col[n] for n in SHOULDER_JOINT_NAMES], device=dev)
        self._grid_ctrl_cols = torch.tensor(
            [arm_name_to_col[n] for n in CTRL_ARM_JOINT_NAMES], device=dev)

        self._closed_pose = torch.tensor(
            [CLOSED_POSE[j] for j in RIGHT_HAND_JOINT_NAMES], device=dev)
        hand_idx = {n: i for i, n in enumerate(RIGHT_HAND_JOINT_NAMES)}
        self._finger_joint_cols = [
            torch.tensor([hand_idx[j] for j in RIGHT_HAND_FINGERS[f]], device=dev)
            for f in FINGER_ORDER]

        self._contact_sensors = [
            self.scene.sensors[f"contact_{f}"] for f in FINGER_ORDER]
        # combined can-contact sensor: filter col 0 = shelf, cols 1..5 = fingers
        self._item_contact_sensor = self.scene.sensors["item_contacts"]
        self._arm_contact_sensor = self.scene.sensors["arm_contact"]

        # fingertip body id per finger: the single DISTAL phalanx (the actual
        # tip), not the mean over all finger links -- so surface-distance / the
        # near-can contact gate are measured at the tip where contact happens
        self._finger_body_ids = []
        for f in FINGER_ORDER:
            ids, _ = self.robot.find_bodies([RIGHT_FINGERTIP_BODIES[f]])
            self._finger_body_ids.append(
                torch.tensor(ids, dtype=torch.long, device=dev))

        # joint limits for the controlled joints (in action order)
        limits = self.robot.data.soft_joint_pos_limits  # (N, J, 2)
        self._ctrl_lo = limits[:, self._act_ids, 0]
        self._ctrl_hi = limits[:, self._act_ids, 1]

        n_ctrl = len(self._act_ids)
        self._joint_targets = torch.zeros(self.num_envs, n_ctrl, device=dev)
        self._shoulder_start = torch.zeros(self.num_envs, 3, device=dev)
        self._shoulder_targets = self.robot.data.default_joint_pos[
            :, self._shoulder_ids].clone()
        self._shoulder_home = self.robot.data.default_joint_pos[
            :, self._shoulder_ids].clone()
        self._phase = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self._retract_t = torch.zeros(self.num_envs, device=dev)
        self._stable_t = torch.zeros(self.num_envs, device=dev)
        # per-episode randomized number of consecutive stable steps -> retract
        self._stable_req = torch.full((self.num_envs,), self.cfg.stable_req_mean,
                                      device=dev)
        self._prev_obj_z = torch.zeros(self.num_envs, device=dev)
        self._grasp_paid = torch.zeros(self.num_envs, device=dev)
        self._envelop_paid = torch.zeros(self.num_envs, device=dev)
        self._prev_contacts = torch.zeros(self.num_envs, 5, device=dev)
        self._prev_obj_x = torch.zeros(self.num_envs, device=dev)
        self._prev_obj_vel = torch.zeros(self.num_envs, 3, device=dev)
        # progress-based approach shaping: whether a finger has touched the can
        # yet (one-time first-contact bonus), whether a valid grasp has ever
        # formed (gates the approach reward off), and the previous mean
        # fingertip->surface distance (for the symmetric progress term)
        self._touched = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._grasped_ever = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._prev_surf = torch.full((self.num_envs,), 0.1, device=dev)
        self._prev_tilt = torch.zeros(self.num_envs, device=dev)
        # peak finger count held while lifted (drives the drop penalty scale)
        self._grip_peak = torch.zeros(self.num_envs, device=dev)
        # careful-hold state: reference orientation the hold started at, how many
        # consecutive still-hold ticks so far, and whether we held last step
        self._hold_ref_quat = torch.zeros(self.num_envs, 4, device=dev)
        self._hold_ref_quat[:, 0] = 1.0
        self._hold_t = torch.zeros(self.num_envs, device=dev)
        self._was_secure = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._settle_z = torch.zeros(self.num_envs, device=dev)
        self._spawn_x = torch.zeros(self.num_envs, device=dev)
        self._spawn_y = torch.zeros(self.num_envs, device=dev)  # sampled target y
        self._was_lifted = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._success = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._dropped = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._success_ready_t = torch.zeros(self.num_envs, device=dev)
        # Bad physics / NaN in reward or key state → truncate episode this step.
        self._bad_physics = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._tipped = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._prev_action = torch.zeros(self.num_envs, NUM_ACTIONS, device=dev)
        self.actions = torch.zeros(self.num_envs, NUM_ACTIONS, device=dev)

        # rolling per-episode outcome stats (window of recent finished episodes)
        from collections import deque
        self._ep_outcomes = deque(maxlen=200)  # tuples (success, dropped, lifted)

        self._action_scale = torch.cat([
            torch.full((len(SHOULDER_JOINT_NAMES),), self.cfg.shoulder_action_scale),
            torch.full((len(CTRL_ARM_JOINT_NAMES),), self.cfg.arm_action_scale),
            torch.full((len(RIGHT_HAND_JOINT_NAMES),), self.cfg.hand_action_scale),
        ]).to(dev)

        self._obj_mass = torch.full((self.num_envs,), 0.4, device=dev)
        self._obj_friction = torch.full((self.num_envs,), 2.0, device=dev)

        # Per-env object geometry, so a subclass can mix objects of different
        # size in one batch. The base env fills all envs from the single cfg
        # object, so behaviour is unchanged here. `_obj_center_off` is the height
        # of the grasp center above the settled ROOT (half_height for base-origin
        # cans, ~0 for the center-origin mustard).
        self._obj_R = torch.full((self.num_envs,), self.cfg.object_radius, device=dev)
        self._obj_H = torch.full((self.num_envs,), self.cfg.object_half_height,
                                 device=dev)
        self._obj_center_off = torch.full(
            (self.num_envs,), self.cfg.object_half_height, device=dev)

        self._load_grid()
        self._randomize_dynamics()

    # ------------------------------------------------------------------
    # setup helpers
    # ------------------------------------------------------------------
    def _load_grid(self):
        path = self.cfg.grid_path or str(
            Path(__file__).parent / f"pregrasp_grid_{self.cfg.object_name}.npz")
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Pre-grasp grid not found: {path}. Generate it first:\n"
                f"  python rl/pregrasp_grid.py --object {self.cfg.object_name} --headless")
        data = np.load(path, allow_pickle=True)
        dev = self.device
        self._grid_ys = torch.tensor(data["ys"], dtype=torch.float32, device=dev)
        arm_qpos = torch.tensor(data["arm_qpos"], dtype=torch.float32, device=dev)
        obj_z = torch.tensor(data["obj_z"], dtype=torch.float32, device=dev)
        ok = torch.tensor(np.asarray(data["ok"], dtype=bool), device=dev)
        # Fill failed cells with the nearest converged cell on the same shelf.
        n_shelf, n_y = ok.shape
        step = float(self._grid_ys[1] - self._grid_ys[0])
        keep_rows, y_lo, y_hi = [], [], []
        for si in range(n_shelf):
            good = torch.nonzero(ok[si]).flatten()
            if len(good) == 0:
                print(f"[grasp_env] WARNING: shelf row {si} has no converged "
                      f"pre-grasp cells; excluding it from training resets")
                continue
            keep_rows.append(si)
            # sample y only within the converged span (+ half a cell margin)
            y_lo.append(float(self._grid_ys[good.min()]) - 0.5 * step)
            y_hi.append(float(self._grid_ys[good.max()]) + 0.5 * step)
            for yi in range(n_y):
                if not ok[si, yi]:
                    j = good[(good - yi).abs().argmin()]
                    arm_qpos[si, yi] = arm_qpos[si, j]
                    obj_z[si, yi] = obj_z[si, j]
        if not keep_rows:
            raise RuntimeError(
                f"Pre-grasp grid {path} has no converged cells at all; "
                f"regenerate with pregrasp_grid.py")
        rows = torch.tensor(keep_rows, device=dev)
        self._grid_arm_qpos = arm_qpos[rows]  # (S', Y, 7)
        # One settle height per shelf row (median over converged cells): an
        # upright can has the same z everywhere on the board, and per-cell
        # values can be polluted by tipped-over outcomes.
        row_z = []
        for si in keep_rows:
            good = torch.nonzero(ok[si]).flatten()
            row_z.append(obj_z[si, good].median())
        self._grid_row_z = torch.stack(row_z)  # (S',)
        self._n_shelves = len(keep_rows)
        lo = torch.tensor(y_lo, device=dev).clamp(min=self.cfg.y_range[0])
        hi = torch.tensor(y_hi, device=dev).clamp(max=self.cfg.y_range[1])
        self._shelf_y_lo, self._shelf_y_hi = lo, hi
        print(f"[grasp_env] usable shelf rows: {keep_rows}, "
              f"y-ranges: {[(round(a, 2), round(b, 2)) for a, b in zip(y_lo, y_hi)]}")

    def _randomize_dynamics(self):
        """Per-env domain randomization of object mass and friction. Gives the
        system-ID head something real to infer and matches the benchmark's
        higher-friction tweak on average. Values are fixed per env for the whole
        run (envs are indistinguishable to the net, so it must infer them from
        the interaction history rather than memorize)."""
        dev = self.device
        n = self.num_envs
        fr = torch.empty(n, device=dev).uniform_(*FRICTION_RANGE)
        ms = torch.empty(n, device=dev).uniform_(*MASS_SCALE_RANGE)
        self._obj_friction = fr
        try:
            view = self.item.root_physx_view
            mats = view.get_material_properties()          # (count, shapes, 3) cpu
            mats[..., 0] = fr.cpu().unsqueeze(-1)
            mats[..., 1] = fr.cpu().unsqueeze(-1)
            view.set_material_properties(mats, torch.arange(view.count))
            masses = view.get_masses()                      # (count, bodies) cpu
            masses = masses * ms.cpu().unsqueeze(-1)
            view.set_masses(masses, torch.arange(view.count))
            self._obj_mass = masses.sum(dim=-1).to(dev)
        except Exception as e:  # noqa: BLE001
            print(f"[grasp_env] could not randomize dynamics: {e}")
        # Трение ПОЛКИ: ассет RoboBenchMart скользкий, а PhysX combine mode по
        # умолчанию average — пара банка-полка получала половину трения банки.
        # Поднимаем материал полки, чтобы банки не скользили по доске.
        try:
            shelf = self.scene["shelf"]
            sview = shelf.root_physx_view
            smats = sview.get_material_properties()        # (count, shapes, 3) cpu
            smats[..., 0] = 1.5
            smats[..., 1] = 1.5
            sview.set_material_properties(smats, torch.arange(sview.count))
        except Exception as e:  # noqa: BLE001
            print(f"[grasp_env] could not set shelf friction: {e}")

    # ------------------------------------------------------------------
    # sensing helpers
    # ------------------------------------------------------------------
    def _obj_pos(self) -> torch.Tensor:
        return self.item.data.root_pos_w - self.scene.env_origins

    # Target kinematics routed through overridable helpers so a subclass can
    # select a DIFFERENT target object per env (see bench_env.py). The base env
    # always returns the single `item`, so behaviour is unchanged here.
    def _obj_quat(self) -> torch.Tensor:
        return self.item.data.root_quat_w

    def _obj_lin_vel(self) -> torch.Tensor:
        return self.item.data.root_lin_vel_w

    def _obj_ang_vel(self) -> torch.Tensor:
        return self.item.data.root_ang_vel_w

    def _hand_pos(self) -> torch.Tensor:
        return (self.robot.data.body_pos_w[:, self._hand_body_id]
                - self.scene.env_origins)

    def _item_contact_matrix(self) -> torch.Tensor:
        """(num_envs, 6) force magnitude between the can and each filtered body:
        col 0 = shelf, cols 1..5 = fingertips (FINGER_ORDER)."""
        f = getattr(self._item_contact_sensor.data, "force_matrix_w", None)
        if f is None:
            return torch.zeros(self.num_envs, 7, device=self.device)
        f = torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
        # (N, bodies=1, filters=6, 3) -> (N, 6)
        return f.view(f.shape[0], -1, 3).norm(dim=-1)

    def _finger_contacts(self) -> torch.Tensor:
        """(num_envs, 5) bool, order = FINGER_ORDER. Uses the can<->finger contact
        matrix, so a finger (esp. the thumb) braced against the SHELF is not in
        contact with the CAN and cannot fake a grasp."""
        mag = self._item_contact_matrix()[:, 1:6]
        return mag > self.cfg.contact_force_threshold

    def _held(self, contacts: torch.Tensor, obj_hand_dist: torch.Tensor,
              min_contacts: int = 2) -> torch.Tensor:
        return (contacts.sum(dim=-1) >= min_contacts) & (obj_hand_dist < 0.20)

    def _valid_grasp(self, contacts: torch.Tensor) -> torch.Tensor:
        """A real grip needs the thumb + at least two opposing fingers, i.e. >=3
        fingers total. This is the minimum force-closure grasp; adding a 4th/5th
        finger is rewarded further via finger_mult and rew_fifth_finger, so a
        fuller grip is still strictly better -- but lift/hold can now START from a
        3-finger pinch instead of the old thumb+4 exploration cliff."""
        thumb = contacts[:, 0]
        n = contacts.sum(dim=-1)
        return thumb & (n >= 3)

    def _shelf_contact(self) -> torch.Tensor:
        """(num_envs,) contact-force magnitude between the can and the shelf.
        ~0 => the can is in the air (not resting on / touching any board). Used
        instead of a height threshold, which was noisy near the settle plane."""
        m = self._item_contact_matrix()
        # опора на упор считается так же, как опора на доску: иначе появился бы
        # эксплойт "прижал банку к стенке и висишь" -- формально in_air, а на
        # деле банка держится упором, а не хватом
        if m.shape[1] > 6:
            return torch.maximum(m[:, 0], m[:, 6])
        return m[:, 0]

    def _arm_shelf_force(self) -> torch.Tensor:
        """(num_envs,) total net contact-force magnitude on the ARM links
        (shoulder/elbow/wrist, NOT the hand/fingers). In the grasp scene the only
        thing near these is the shelf, so this is effectively arm<->shelf."""
        f = torch.nan_to_num(self._arm_contact_sensor.data.net_forces_w, nan=0.0)
        return f.norm(dim=-1).sum(dim=-1)              # (N,B,3)->(N,B)->(N,)

    def _can_points_rel(self, pq: torch.Tensor, hand_pos: torch.Tensor
                        ) -> torch.Tensor:
        """(num_envs, 11*3) sampled can-surface points expressed in the PALM frame:
        5 around the top rim, 5 around the bottom rim, and the center. For the
        cylindrical cans this is derivable from pose+size, but it hands the model
        explicit geometry (and generalizes to complex objects later)."""
        quat = self._obj_quat()                         # (N,4)
        R = self._obj_R.unsqueeze(-1)                   # (N,1)
        H = self._obj_H.unsqueeze(-1)                   # (N,1)
        ex = torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 3)
        ey = torch.tensor([0.0, 1.0, 0.0], device=self.device).expand(self.num_envs, 3)
        ez = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3)
        axis = quat_apply(quat, ez)                     # can symmetry axis (world)
        e1 = quat_apply(quat, ex)
        e2 = quat_apply(quat, ey)
        # shift the ROOT to the geometric center (base-origin cans: +half_height;
        # center-origin mustard: ~0), then place the rims +-H along the axis
        c = self._obj_pos() + self._obj_center_off.unsqueeze(-1) * axis
        ang = torch.linspace(0.0, 2.0 * torch.pi, 6, device=self.device)[:5]
        cos, sin = torch.cos(ang), torch.sin(ang)       # (5,)
        pts = [c]                                       # center first
        for sign in (1.0, -1.0):
            base = c + sign * H * axis                  # (N,3) rim center
            for k in range(5):
                pts.append(base + R * (cos[k] * e1 + sin[k] * e2))
        pts = torch.stack(pts, dim=1)                   # (N,11,3)
        rel = quat_rotate_inverse(
            pq.unsqueeze(1).expand(-1, 11, -1).reshape(-1, 4),
            (pts - hand_pos.unsqueeze(1)).reshape(-1, 3),
        ).reshape(self.num_envs, 33)
        return rel

    def _finger_forces(self) -> torch.Tensor:
        """(num_envs, 5) can<->finger contact-force magnitude per finger (N)."""
        return self._item_contact_matrix()[:, 1:6]

    def _max_finger_force(self) -> torch.Tensor:
        """(num_envs,) max can-contact force magnitude over the fingers."""
        return self._finger_forces().max(dim=-1).values

    def _obj_tilt(self) -> torch.Tensor:
        """(num_envs,) tilt angle (rad) of the object's z-axis vs world up."""
        q = self._obj_quat()  # (N, 4) wxyz
        # third row/column element R33 = 1 - 2*(qx^2 + qy^2)
        r33 = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
        return torch.acos(r33.clamp(-1.0, 1.0))

    @staticmethod
    def _quat_to_rpy(q: torch.Tensor) -> torch.Tensor:
        """(N,3) roll,pitch,yaw from wxyz quaternion (XYZ intrinsic / extrinsic ZYX)."""
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        # roll (x)
        sinr = 2.0 * (w * x + y * z)
        cosr = 1.0 - 2.0 * (x * x + y * y)
        roll = torch.atan2(sinr, cosr)
        # pitch (y)
        sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0)
        pitch = torch.asin(sinp)
        # yaw (z)
        siny = 2.0 * (w * z + x * y)
        cosy = 1.0 - 2.0 * (y * y + z * z)
        yaw = torch.atan2(siny, cosy)
        return torch.stack([roll, pitch, yaw], dim=-1)

    def _neighbor_obs(self) -> torch.Tensor:
        """(N, K*4) nearest clutter feats; default pad when no clutter (sparse)."""
        k = int(getattr(self.cfg, "neighbor_k", NEIGHBOR_K))
        n = self.num_envs
        feat = torch.zeros(n, k, NEIGHBOR_FEAT, device=self.device)
        feat[:, :, 0] = NEIGHBOR_DIST_PAD
        return feat.reshape(n, k * NEIGHBOR_FEAT)

    def _neighbor_penalty(self) -> torch.Tensor:
        """(N,) extra reward from clutter tilt/motion; 0 in sparse base env."""
        return torch.zeros(self.num_envs, device=self.device)

    def _palm_quat(self) -> torch.Tensor:
        """(num_envs, 4) world orientation of the palm (wxyz)."""
        return self.robot.data.body_quat_w[:, self._hand_body_id]

    def _finger_positions(self) -> torch.Tensor:
        """(num_envs, 5, 3) world fingertip positions (env-local), FINGER_ORDER.
        Mean of the bodies matched by each finger's regex."""
        pos_w = self.robot.data.body_pos_w - self.scene.env_origins.unsqueeze(1)
        cols = [pos_w[:, ids].mean(dim=1) for ids in self._finger_body_ids]
        return torch.stack(cols, dim=1)

    def _finger_force_vecs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(vecs (N,5,3), mags (N,5)): the strongest-contact force vector per
        finger (world frame) and its magnitude."""
        vecs, mags = [], []
        for sensor in self._contact_sensors:
            f = torch.nan_to_num(sensor.data.net_forces_w,
                                 nan=0.0, posinf=0.0, neginf=0.0)
            f = f.view(f.shape[0], -1, 3)             # (N, B, 3)
            norm = f.norm(dim=-1)                      # (N, B)
            idx = norm.argmax(dim=-1)                  # (N,)
            rows = torch.arange(f.shape[0], device=f.device)
            vecs.append(f[rows, idx])                  # (N, 3)
            mags.append(norm[rows, idx])               # (N,)
        return torch.stack(vecs, dim=1), torch.stack(mags, dim=1)

    def _obj_center(self) -> torch.Tensor:
        """(num_envs, 3) geometric CENTER of the can. The USD origin is at the
        can's base, so the center is root + half_height along the symmetry axis."""
        c = self._obj_pos().clone()
        axis = quat_apply(
            self._obj_quat(),
            torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3))
        return c + self._obj_center_off.unsqueeze(-1) * axis

    def _finger_surface_dist(self, finger_pos: torch.Tensor) -> torch.Tensor:
        """(num_envs, 5) approx distance from each fingertip to the object
        surface, modelling the object as an upright cylinder."""
        obj = self._obj_center().unsqueeze(1)         # (N,1,3) true center
        d = finger_pos - obj                          # (N,5,3)
        radial = d[..., :2].norm(dim=-1) - self._obj_R.unsqueeze(1)
        axial = d[..., 2].abs() - self._obj_H.unsqueeze(1)
        radial = radial.clamp(min=0.0)
        axial = axial.clamp(min=0.0)
        return torch.sqrt(radial ** 2 + axial ** 2)

    # ------------------------------------------------------------------
    # MDP hooks
    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor):
        self._prev_action = self.actions.clone()
        self.actions = actions.clamp(-1.0, 1.0)

        # integrate delta-actions into PD targets, clamp to joint limits
        self._joint_targets += self.actions * self._action_scale
        self._joint_targets = self._joint_targets.clamp(self._ctrl_lo, self._ctrl_hi)

        # The policy now controls ALL 19 joints in BOTH phases: the shoulder
        # retract is NO LONGER scripted -- the policy must learn to pull the can
        # toward the chest itself (approach -> grasp -> careful lift -> careful
        # pull-in -> done). retract_t is kept only as a phase-1 timer feeding the
        # `progress` observation and the dawdle timeout in _get_dones.
        self._retract_t[self._phase == 1] += 1.0

    def _apply_action(self):
        self.robot.set_joint_position_target(
            self._joint_targets, joint_ids=self._act_ids)

    def _get_observations(self) -> dict:
        pq = self._palm_quat()                                  # (N,4) palm world
        pq_inv = quat_conjugate(pq)

        q = self.robot.data.joint_pos[:, self._act_ids]
        dq = self.robot.data.joint_vel[:, self._act_ids]

        # --- object state, all relative to and expressed in the PALM frame ---
        hand_pos = self._hand_pos()
        hand_lin = self.robot.data.body_lin_vel_w[:, self._hand_body_id]
        hand_ang = self.robot.data.body_ang_vel_w[:, self._hand_body_id]
        obj_rel = quat_rotate_inverse(pq, self._obj_pos() - hand_pos)
        obj_vel = quat_rotate_inverse(
            pq, self._obj_lin_vel() - hand_lin) * 0.1
        obj_ang = quat_rotate_inverse(
            pq, self._obj_ang_vel() - hand_ang) * 0.1
        obj_quat_rel = quat_mul(pq_inv, self._obj_quat())  # (N,4)
        # gravity direction seen from the palm: the only world-up cue left after
        # dropping world coordinates (needed to hold upright against gravity)
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(
            self.num_envs, 3)
        grav_palm = quat_rotate_inverse(pq, grav_w)

        # --- fingertips relative to the object, in the palm frame ---
        ftip = self._finger_positions()                        # (N,5,3) world-local
        ftip_rel = quat_rotate_inverse(
            pq.unsqueeze(1).expand(-1, 5, -1).reshape(-1, 4),
            (ftip - self._obj_pos().unsqueeze(1)).reshape(-1, 3),
        ).reshape(self.num_envs, 15)
        surf = self._finger_surface_dist(ftip)                 # (N,5)

        # --- contacts: flags, magnitudes, and directions in the palm frame ---
        contacts = self._finger_contacts().float()
        fvecs, fmags = self._finger_force_vecs()               # (N,5,3),(N,5)
        fdir = quat_rotate_inverse(
            pq.unsqueeze(1).expand(-1, 5, -1).reshape(-1, 4),
            fvecs.reshape(-1, 3),
        ).reshape(self.num_envs, 15) * 0.1
        fmag = (fmags * 0.1).clamp(max=5.0)

        # sampled can-surface points (geometry cue) in the palm frame
        can_pts = self._can_points_rel(pq, hand_pos)           # (N,33)

        height = (self._obj_pos()[:, 2] - self._settle_z).unsqueeze(-1)
        phase = self._phase.float().unsqueeze(-1)
        progress = (self._retract_t / self.cfg.retract_steps).clamp(max=1.0).unsqueeze(-1)

        obs = torch.cat([
            q, dq * 0.1,
            obj_rel, obj_vel, obj_quat_rel, obj_ang, grav_palm,
            ftip_rel, surf,
            contacts, fmag, fdir,
            can_pts,
            height, phase, progress, self.actions,
        ], dim=-1)
        if getattr(self.cfg, "obs_variant", "classic") == "neighbors":
            obs = torch.cat([obs, self._neighbor_obs()], dim=-1)

        # privileged (critic + system-ID target): true state the actor can't see
        privileged = torch.cat([
            self._obj_mass.unsqueeze(-1),
            self._obj_friction.unsqueeze(-1),
            (self._obj_lin_vel() - hand_lin) * 0.1,
            (self._obj_ang_vel() - hand_ang) * 0.1,
            self._obj_tilt().unsqueeze(-1),
            surf,
        ], dim=-1)

        # forward-model target: quantities whose NEXT-step value the LSTM predicts
        aux_target = torch.cat([obj_rel, fmag], dim=-1)

        clean = lambda t: torch.nan_to_num(t, nan=0.0, posinf=10.0, neginf=-10.0)
        return {
            "policy": clean(obs),
            "privileged": clean(privileged),
            "aux_target": clean(aux_target),
        }

    def _get_rewards(self) -> torch.Tensor:
        cfg = self.cfg
        obj = self._obj_pos()
        hand = self._hand_pos()
        obj_hand_dist = (obj - hand).norm(dim=-1)
        contacts = self._finger_contacts()
        n_contacts = contacts.sum(dim=-1).float()
        held = self._held(contacts, obj_hand_dist)
        valid_grasp = self._valid_grasp(contacts)
        lift = obj[:, 2] - self._settle_z
        tilt = self._obj_tilt()
        lin_vel = self._obj_lin_vel().norm(dim=-1)
        ang_vel = self._obj_ang_vel().norm(dim=-1)

        # geometry / force quantities shared by the new shaping terms
        finger_pos = self._finger_positions()              # (N,5,3)
        fvecs, fmags = self._finger_force_vecs()           # (N,5,3),(N,5)
        surf = self._finger_surface_dist(finger_pos)       # (N,5)

        # ---- grasp security: require thumb + >=2 opposing (>=3 fingers) ----
        # per-finger multiplier: 3 fingers -> x1, 4 -> x2, 5 -> x3
        finger_mult = (n_contacts - 2.0).clamp(min=1.0, max=cfg.grip_mult_max)
        # spin about the can's OWN symmetry axis (world) -> want it small
        can_axis = quat_apply(
            self._obj_quat(),
            torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3))
        spin = (self._obj_ang_vel() * can_axis).sum(dim=-1).abs()
        # tilt factor in [tilt_min_factor, 1]: full reward upright, floor (0.5)
        # when fully horizontal -- a rescued flat can still pays, just half.
        tilt_factor = 1.0 - (1.0 - cfg.tilt_min_factor) \
            * (tilt / cfg.tilt_full).clamp(max=1.0)
        spin_factor = torch.exp(-cfg.spin_stab_scale * spin)
        stability = spin_factor * tilt_factor
        # combined multiplier applied to the lift / hold / retract rewards so a
        # steady, many-fingered grasp is worth far more than a shaky pinch
        secure_mult = valid_grasp.float() * finger_mult * stability

        # ---- IN-AIR via can<->shelf contact (NOT height) + uprightness ----
        shelf_f = self._shelf_contact()
        in_air = shelf_f < cfg.shelf_contact_force
        upright = tilt < cfg.upright_tilt
        # a genuine hold: >=3-finger grasp AND the can is off the shelf AND
        # поднята выше рампового гейта. Без требования высоты самым дешёвым
        # оказалось зависание с банкой в 2-5 мм над доской (см. cfg.hold_gate_*):
        # гейт стартует на 3 мм и ползёт к lift_threshold, ведя политику вверх.
        ramp_frac = min(1.0, float(self.common_step_counter)
                        / max(1, cfg.hold_gate_ramp_steps))
        lift_gate_m = cfg.hold_gate_start \
            + (cfg.lift_threshold - cfg.hold_gate_start) * ramp_frac
        secure_hold = valid_grasp & in_air & (lift >= lift_gate_m)

        # track the strongest grasp held while the can is off the board (used to
        # make dropping AFTER a good multi-finger grasp hurt proportionally more)
        lifted_now = in_air
        self._grip_peak = torch.maximum(
            self._grip_peak,
            torch.where(secure_hold, n_contacts, torch.zeros_like(n_contacts)))

        # ---- careful upright hold: big, ramps over ticks, angle-gated ----
        # Capture a reference orientation when a hold starts, or re-capture once a
        # disturbed can has SETTLED at a new pose (low angular velocity). Reward
        # only while secure, upright, settled, and within careful_angle of the
        # reference; ramps with consecutive still ticks. Rotating -> brief penalty.
        curr_q = self._obj_quat()
        moving = ang_vel > cfg.careful_ang_vel
        rising = secure_hold & ~self._was_secure
        dq = quat_mul(curr_q, quat_conjugate(self._hold_ref_quat))
        drift = 2.0 * torch.acos(dq[:, 0].abs().clamp(max=1.0))
        resettle = secure_hold & ~moving & (drift >= cfg.careful_angle)
        capture = rising | resettle
        if capture.any():
            self._hold_ref_quat[capture] = curr_q[capture]
            dq = quat_mul(curr_q, quat_conjugate(self._hold_ref_quat))
            drift = 2.0 * torch.acos(dq[:, 0].abs().clamp(max=1.0))
        still = secure_hold & upright & ~moving & (drift < cfg.careful_angle)
        self._hold_t = torch.where(still, self._hold_t + 1.0,
                                   torch.zeros_like(self._hold_t))
        ramp = (self._hold_t / cfg.careful_ramp).clamp(max=1.0)
        r_careful = cfg.rew_careful_hold * still.float() * ramp
        disturbed = secure_hold & moving       # holding but rotating -> brief pen
        r_careful_pen = cfg.pen_careful * disturbed.float()
        self._was_secure = secure_hold
        # bonus for engaging ALL five fingers on the airborne can (тот же
        # рамповый гейт по высоте, чтобы бонус не собирался зависанием у доски)
        all_five = contacts.all(dim=-1) & in_air & (lift >= lift_gate_m)
        r_fifth = cfg.rew_fifth_finger * all_five.float()

        # ---- stable hold: airborne, upright, slow, valid (>=4) grasp ----
        # Uses in-air contact + uprightness (no height band). This also gates the
        # transition into the retract phase, so retract only starts from a proper,
        # steady, upright grip.
        stable = (secure_hold & upright
                  & (lin_vel < cfg.stable_lin_vel)
                  & (ang_vel < cfg.stable_ang_vel))
        self._stable_t = torch.where(
            stable & (self._phase == 0), self._stable_t + 1.0,
            torch.where(self._phase == 0, torch.zeros_like(self._stable_t),
                        self._stable_t))

        # phase transition: held stably for N consecutive steps -> retract
        can_transition = (self._phase == 0) & (self._stable_t >= self._stable_req)
        self._phase[can_transition] = 1
        self._shoulder_start[can_transition] = self.robot.data.joint_pos[
            can_transition][:, self._shoulder_ids]
        self._was_lifted |= secure_hold

        # Success = extract-demo trigger: valid grasp + can lifted off the shelf,
        # stable enough for success_ready_ticks. NO retract / pull-toward-robot
        # phase (that was the old success_pull_dx + phase==1 gate).
        extract_ready = (
            valid_grasp & in_air
            & (lift >= cfg.lift_threshold)
            & (lift <= cfg.success_lift_hi)
            & (lin_vel < cfg.success_lin_vel_max)
            & (ang_vel < cfg.success_ang_vel_max)
            & (tilt < cfg.success_tilt)
        )
        self._success_ready_t = torch.where(
            extract_ready,
            self._success_ready_t + 1.0,
            torch.zeros_like(self._success_ready_t),
        )
        new_success = (
            (self._success_ready_t >= float(cfg.success_ready_ticks))
            & ~self._success
        )
        self._success |= new_success
        # Legacy signal (still used by some shaping / logging paths).
        pulled = (self._spawn_x - obj[:, 0]) > cfg.success_pull_dx

        # drop: was lifted, then lost (object fell back / left the hand)
        dropped_now = (
            self._was_lifted & ~self._success
            & ((obj_hand_dist > cfg.drop_hand_dist) | (lift < -cfg.fell_below)))
        new_drop = dropped_now & ~self._dropped
        self._dropped |= dropped_now
        fell_off = lift < -cfg.fell_below

        # ---- reward terms ----
        r_reach = cfg.rew_reach * torch.exp(-5.0 * obj_hand_dist)

        # ---- progress-based approach + one-time first-contact bonus ----
        # Approach pays for CLOSING the MEAN fingertip->surface gap (all five
        # fingers, not just the nearest), symmetric (retreat is charged the same)
        # so it telescopes to the total distance closed and canNOT be farmed by
        # touch-and-retreat. It stays on until a real (valid) grasp forms -- so it
        # rewards the full wrap, not just poking with one finger. first_contact is
        # a genuine one-time bonus (no mid-episode reset that could re-trigger it).
        surf_mean = surf.mean(dim=-1)
        new_touch = (n_contacts > 0) & ~self._touched
        self._touched |= (n_contacts > 0)
        approach_gate = (~self._grasped_ever).float()
        r_approach = cfg.rew_approach \
            * ((self._prev_surf - surf_mean) / 0.01).clamp(-1.0, 1.0) * approach_gate
        r_first = cfg.rew_first_contact * new_touch.float()
        self._prev_surf = surf_mean.detach().clone()
        self._grasped_ever |= valid_grasp
        # budgeted: paid only for the first N valid-grasp steps per episode,
        # otherwise "hold the can and never lift" becomes a farm
        # contact/grasp shaping shares one anti-farm budget: pays only for the
        # first N contact steps per episode, after that only lifting pays
        in_budget = self._grasp_paid < cfg.grasp_reward_budget
        self._grasp_paid += ((n_contacts > 0) & in_budget).float()
        r_grasp = cfg.rew_valid_grasp * (valid_grasp & in_budget).float()
        r_contact = cfg.rew_contact * n_contacts * in_budget.float()
        # graded closure bridge (thumb-gated, progressive): rewards adding each
        # opposing finger while the thumb is on the can, so touch -> wrap is a
        # smooth ramp instead of a thumb+N cliff. Shares the anti-farm budget.
        r_wrap = cfg.rew_wrap * contacts[:, 0].float() \
            * (n_contacts - 1.0).clamp(min=0.0) * in_budget.float()
        # lift PROGRESS (height delta), not absolute height: no farming by
        # hovering at a fixed height
        # lift PROGRESS gated on a valid grasp, scaled by finger count AND by how
        # still the can is (no spin about its own axis, no tipping). Only paid up
        # to the small target band, so there is no point lifting high.
        dz = ((obj[:, 2] - self._prev_obj_z) / 0.01).clamp(-1.0, 1.0)
        r_lift = cfg.rew_lift_progress * secure_mult * dz \
            * (lift < cfg.lift_band_hi).float()
        self._prev_obj_z = obj[:, 2].clone()
        # плотный доход от высоты: каждый шаг хвата в воздухе, растёт до 3 см,
        # домножен на спокойствие банки (иначе трясти на 6 мм так же выгодно,
        # как держать ровно -- см. altitude_calm_scale)
        calm = torch.exp(-ang_vel / cfg.altitude_calm_scale)
        r_altitude = cfg.rew_altitude \
            * (lift.clamp(min=0.0, max=0.03) / 0.03) \
            * (valid_grasp & in_air).float() * calm
        # stable hold + retract holding also scale with fingers and stillness
        r_stable = cfg.rew_stable_hold * stable.float() * finger_mult * stability
        # partial settle reward (smooth, not gated): while holding the lifted can,
        # reward being SLOW *and* UPRIGHT -> a smooth gradient to both steady the arm
        # and straighten the can, instead of jittering it sideways at a ~55 deg lean.
        # Both factors are exponential (not binary), so there is a signal even far
        # from upright. Phase 0 only (before retract) so it can't farm during pull.
        r_settle = cfg.rew_settle * (secure_hold & (self._phase == 0)).float() \
            * torch.exp(-lin_vel / cfg.settle_vel_scale) \
            * torch.exp(-tilt / cfg.settle_tilt_scale) * finger_mult
        r_phase = cfg.rew_phase_bonus * can_transition.float()
        r_hold = cfg.rew_hold_retract * (self._phase == 1).float() * secure_mult
        # success bonus: full reward (success already requires upright + in-air)
        r_success = cfg.rew_success * new_success.float()
        # dropping after a strong multi-finger grasp hurts proportionally more
        grip_pen_mult = (self._grip_peak - 2.0).clamp(min=1.0, max=cfg.grip_mult_max)
        r_drop = cfg.pen_drop * new_drop.float() * grip_pen_mult
        r_fell = cfg.pen_fell * (fell_off & ~self._was_lifted).float()
        # разовый штраф за опрокидывание (см. cfg.pen_tip): без него терминация
        # работала как бесплатный рестарт для фарма approach
        r_tip = cfg.pen_tip * self._tipped.float()
        # pushing the can around horizontally before it is grasped
        r_push = cfg.pen_push * (
            (self._phase == 0) & ~valid_grasp).float() * lin_vel.clamp(max=1.0)
        # knocking the can over before a grasp -> charge only the INCREASE in tilt
        # (the tipping event), not the persistent fallen state. A per-step drain on
        # a fallen can would just teach the policy to stay away and never commit.
        d_tilt = (tilt - self._prev_tilt).clamp(min=0.0)
        r_pretip = cfg.pen_pretip * d_tilt * (~valid_grasp).float()
        self._prev_tilt = tilt.detach().clone()
        # crushing-level grip force
        r_squeeze = cfg.pen_squeeze * (
            self._max_finger_force() > cfg.squeeze_force_limit).float()
        # прямой штраф за кручение удерживаемой банки (см. cfg.pen_obj_spin)
        r_objspin = cfg.pen_obj_spin * ang_vel.clamp(max=cfg.obj_spin_clip) \
            * valid_grasp.float()

        # ---- approach shaping (envelop / straddle / palm-align), BUDGETED ----
        # One shared per-episode budget so none of these can be farmed by
        # hovering; after it runs out only real progress (grasp/lift/retract)
        # pays. reach (unbudgeted, small) still guides a re-approach after a fall.
        approach_on = (self._envelop_paid < cfg.envelop_budget).float()
        self._envelop_paid += approach_on
        r_envelop = cfg.rew_envelop * torch.exp(-8.0 * surf.mean(dim=-1)) * approach_on
        # straddle: reward EVERY fingertip hugging the surface (mean of per-finger
        # closeness), so all fingers come onto the can, not just the closest one
        r_straddle = cfg.rew_straddle * torch.exp(-12.0 * surf).mean(dim=-1) \
            * approach_on

        # ---- opposition quality: thumb vs each opposing finger, forces along
        # the contact-to-contact axis, opposed and balanced (force-closure).
        # geometric mean rewards opposed direction AND matched magnitude; only
        # the normal projection counts (friction/tangential ignored) ----
        thumb_p = finger_pos[:, 0:1]                        # (N,1,3)
        others_p = finger_pos[:, 1:]                        # (N,4,3)
        axis = thumb_p - others_p                           # finger -> thumb
        axis = axis / (axis.norm(dim=-1, keepdim=True) + 1e-6)
        finger_comp = (fvecs[:, 1:] * axis).sum(-1).clamp(min=0.0)   # (N,4)
        thumb_comp = (fvecs[:, 0:1] * (-axis)).sum(-1).clamp(min=0.0)
        gate = contacts[:, 0:1].float() * contacts[:, 1:].float()
        opp = torch.sqrt(finger_comp * thumb_comp + 1e-8) * gate
        r_opposition = cfg.rew_opposition * (
            opp.sum(dim=-1) / cfg.opposition_force_ref).clamp(max=3.0)

        # ---- slip: object moving relative to the palm while held (small) ----
        hand_lin = self.robot.data.body_lin_vel_w[:, self._hand_body_id]
        rel_speed = (self._obj_lin_vel() - hand_lin).norm(dim=-1)
        r_slip = cfg.pen_slip * held.float() * rel_speed.clamp(max=1.0)

        # ---- force uniformity across the fingers actually in contact ----
        cmask = contacts.float()
        nc = cmask.sum(dim=-1).clamp(min=1.0)
        fmean = (fmags * cmask).sum(dim=-1) / nc
        fvar = (((fmags - fmean.unsqueeze(-1)) * cmask) ** 2).sum(dim=-1) / nc
        r_force_var = cfg.pen_force_var * torch.sqrt(fvar + 1e-8) \
            * (n_contacts >= 2).float()

        # ---- tilt penalty: proportional to the can's tilt angle, applied whenever
        # it is grasped or lifted (deadband keeps small tilts free) ----
        # Гейт по ЧЕСТНОМУ «в воздухе» (сила контакта с полкой), а не по высоте
        # корня: у ЛЕЖАЩЕЙ банки корень на settle_z + R (~3.3 см > lift_threshold),
        # и старый гейт превращал каждый опрокинутый на ресете/разведке эпизод в
        # постоянную утечку до конца эпизода -> политика училась избегать банку
        # (механизм коллапса R8b). Лежащая на полке банка теперь не течёт: за сам
        # факт опрокидывания уже заплатил событийный pretip.
        r_tilt = cfg.pen_tilt_lift * (tilt - cfg.tilt_deadband).clamp(min=0.0) \
            * (valid_grasp | in_air).float()

        # ---- contact churn: contacts flickering on/off while grasping ----
        churn = (contacts != self._prev_contacts.bool()).float().sum(dim=-1)
        r_churn = cfg.pen_contact_churn * churn * (n_contacts > 0).float()
        self._prev_contacts = contacts.float()

        # ---- retract progress: object pulled toward the robot while holding a
        # valid grasp (scaled by finger count so it must keep a real grip) ----
        dx_toward = ((self._prev_obj_x - obj[:, 0]) / 0.01).clamp(-1.0, 1.0)
        r_retract = cfg.rew_retract_progress * (self._phase == 1).float() \
            * valid_grasp.float() * finger_mult * dx_toward
        self._prev_obj_x = obj[:, 0].clone()

        # ---- palm height alignment: discourage reaching over the top ----
        palm_z = hand[:, 2]
        target_z = self._settle_z + cfg.object_half_height
        r_palm_align = cfg.rew_palm_align \
            * torch.exp(-10.0 * (palm_z - target_z).abs()) \
            * (self._phase == 0).float() * approach_on

        # ---- posture: controlled joints pushed against their limits ----
        qc = self.robot.data.joint_pos[:, self._act_ids]
        d_lo = (cfg.posture_margin - (qc - self._ctrl_lo)).clamp(min=0.0)
        d_hi = (cfg.posture_margin - (self._ctrl_hi - qc)).clamp(min=0.0)
        r_posture = cfg.pen_posture * (d_lo + d_hi).sum(dim=-1)

        r_act = cfg.pen_action_rate * (
            (self.actions - self._prev_action) ** 2).sum(dim=-1)
        r_time = torch.full_like(r_act, cfg.pen_time)

        # ---- smooth hold: no swinging / shaking / banging a held can ----
        # Only active once a valid grasp is holding an already-lifted can, so the
        # approach & close phases are untouched. Splits the can velocity into a
        # horizontal part (sideways swing) and a vertical part (up/down shake),
        # penalizes sudden velocity CHANGES (jerk / sharp moves), and directly
        # punishes the held can touching the shelf (the "bang it on the board").
        vel = self._obj_lin_vel()
        hold_gate = (valid_grasp & self._was_lifted).float()
        # phase-0 gate: swing / jerk / height-band shaping applies only DURING THE
        # HOLD, not during the retract pull (phase 1) -- the pull-in is horizontal
        # too, so an always-on swing penalty would fight the very motion we want.
        hold0_gate = hold_gate * (self._phase == 0).float()
        horiz_speed = vel[:, :2].norm(dim=-1)
        vert_speed = vel[:, 2].abs()
        sink_speed = (-vel[:, 2]).clamp(min=0.0)          # downward only
        r_swing = cfg.pen_swing * horiz_speed * hold0_gate
        # vertical: symmetric shake + an EXTRA, harder penalty for sinking (lowering
        # the can), both phases -- the can must not bob down at all while held.
        r_shake = cfg.pen_shake * vert_speed * hold_gate
        r_sink = cfg.pen_sink * sink_speed * hold_gate
        # jerk penalty applies in BOTH phases (hold_gate): the pull-in toward the
        # chest must be SMOOTH, but steady horizontal speed itself is not punished
        # in phase 1 (swing is phase-0 only), so it doesn't block the retract.
        can_accel = (vel - self._prev_obj_vel).norm(dim=-1).clamp(max=cfg.can_accel_clip)
        r_can_accel = cfg.pen_can_accel * can_accel * hold_gate
        self._prev_obj_vel = vel.detach().clone()
        r_can_shelf = cfg.pen_can_shelf \
            * (shelf_f > cfg.shelf_contact_force).float() * hold_gate
        # hard height band: lift to 1-3 cm and hold there (phase-0 only, so it does
        # not fight the initial lift up nor the retract, where height may shift)
        over = (lift - cfg.height_target_hi).clamp(min=0.0)
        under = (cfg.height_target_lo - lift).clamp(min=0.0)
        r_height = cfg.pen_height * (over + under) \
            * (secure_hold & (self._phase == 0)).float()

        # ---- direct anti-jamming: arm (not hand/fingers) touching the shelf ----
        arm_force = self._arm_shelf_force()
        arm_hit = arm_force > cfg.arm_shelf_force
        r_arm_shelf = cfg.pen_arm_shelf * arm_hit.float()
        r_neighbor = self._neighbor_penalty()

        # Per-term clip (±reward_term_clip). NaN/Inf is NOT mapped to +clip
        # (that created a free +314k return farm); mark those envs bad and
        # truncate the trajectory in `_get_dones` with zero reward this step.
        terms = (
            r_reach, r_approach, r_first, r_contact, r_wrap, r_grasp, r_lift,
            r_altitude,
            r_stable, r_settle, r_phase, r_hold, r_success, r_drop, r_fell,
            r_tip, r_push, r_squeeze, r_objspin, r_envelop, r_opposition, r_slip, r_force_var,
            r_tilt, r_churn, r_retract, r_posture, r_palm_align, r_straddle,
            r_careful, r_careful_pen, r_fifth, r_act, r_time, r_arm_shelf,
            r_pretip, r_swing, r_shake, r_sink, r_can_accel, r_can_shelf,
            r_height, r_neighbor,
        )
        bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for t in terms:
            bad = bad | torch.isnan(t) | torch.isinf(t)
        # Key state used by rewards/obs — physics blow-ups show up here first.
        for t in (obj, hand, surf, obj_hand_dist, lift, tilt):
            if t.ndim > 1:
                bad = bad | torch.isnan(t).any(dim=-1) | torch.isinf(t).any(dim=-1)
            else:
                bad = bad | torch.isnan(t) | torch.isinf(t)
        self._bad_physics = bad

        clip = float(getattr(cfg, "reward_term_clip", 100.0))

        def _finite_clip(t: torch.Tensor) -> torch.Tensor:
            t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
            return t.clamp(-clip, clip) if clip > 0.0 else t

        (
            r_reach, r_approach, r_first, r_contact, r_wrap, r_grasp, r_lift,
            r_altitude,
            r_stable, r_settle, r_phase, r_hold, r_success, r_drop, r_fell,
            r_tip, r_push, r_squeeze, r_objspin, r_envelop, r_opposition, r_slip, r_force_var,
            r_tilt, r_churn, r_retract, r_posture, r_palm_align, r_straddle,
            r_careful, r_careful_pen, r_fifth, r_act, r_time, r_arm_shelf,
            r_pretip, r_swing, r_shake, r_sink, r_can_accel, r_can_shelf,
            r_height, r_neighbor,
        ) = [_finite_clip(t) for t in terms]

        reward = (r_reach + r_approach + r_first
                  + r_contact + r_wrap + r_grasp + r_lift + r_altitude + r_stable + r_settle + r_phase + r_hold
                  + r_success + r_drop + r_fell + r_tip + r_push + r_squeeze + r_objspin
                  + r_envelop + r_opposition + r_slip + r_force_var + r_tilt
                  + r_churn + r_retract + r_posture + r_palm_align + r_straddle
                  + r_careful + r_careful_pen + r_fifth
                  + r_act + r_time + r_arm_shelf + r_pretip
                  + r_swing + r_shake + r_sink + r_can_accel + r_can_shelf + r_height
                  + r_neighbor)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)
        if clip > 0.0:
            reward = reward.clamp(-clip * 40.0, clip * 40.0)
        # Truncated bad-physics step contributes nothing (no free reward).
        reward = torch.where(bad, torch.zeros_like(reward), reward)
        # Surface flags for GraspPPO lookback scrub of prior transitions.
        self.extras["bad_physics"] = bad
        self.extras["nan_truncate_lookback"] = int(
            getattr(cfg, "nan_truncate_lookback", 12))

        # per-component logging (means over all envs; values are post-clip)
        self.extras["log"] = {
            "Reward/reach": r_reach.mean(),
            "Reward/approach": r_approach.mean(),
            "Reward/first_contact": r_first.mean(),
            "Reward/contact": r_contact.mean(),
            "Reward/wrap": r_wrap.mean(),
            "Reward/valid_grasp": r_grasp.mean(),
            "Reward/lift_progress": r_lift.mean(),
            "Reward/altitude": r_altitude.mean(),
            "Reward/stable_hold": r_stable.mean(),
            "Reward/settle": r_settle.mean(),
            "Reward/hold_retract": r_hold.mean(),
            "Reward/envelop": r_envelop.mean(),
            "Reward/opposition": r_opposition.mean(),
            "Reward/retract_progress": r_retract.mean(),
            "Reward/slip_pen": r_slip.mean(),
            "Reward/force_var_pen": r_force_var.mean(),
            "Reward/tilt_pen": r_tilt.mean(),
            "Reward/neighbor_pen": r_neighbor.mean(),
            "Reward/churn_pen": r_churn.mean(),
            "Reward/posture_pen": r_posture.mean(),
            "Reward/palm_align": r_palm_align.mean(),
            "Reward/straddle": r_straddle.mean(),
            "Reward/careful_hold": r_careful.mean(),
            "Reward/careful_pen": r_careful_pen.mean(),
            "Reward/fifth_finger": r_fifth.mean(),
            "Reward/push_pen": r_push.mean(),
            "Reward/pretip_pen": r_pretip.mean(),
            "Reward/squeeze_pen": r_squeeze.mean(),
            "Reward/obj_spin_pen": r_objspin.mean(),
            "Reward/tip_pen": r_tip.mean(),
            "Reward/action_rate": r_act.mean(),
            "Reward/arm_shelf_pen": r_arm_shelf.mean(),
            "Reward/swing_pen": r_swing.mean(),
            "Reward/shake_pen": r_shake.mean(),
            "Reward/sink_pen": r_sink.mean(),
            "Reward/can_accel_pen": r_can_accel.mean(),
            "Reward/can_shelf_pen": r_can_shelf.mean(),
            "Reward/height_band_pen": r_height.mean(),
            "Metrics/arm_shelf_contact_frac": arm_hit.float().mean(),
            "Metrics/fingertip_surf_m": surf.mean(),
            "Metrics/num_contacts": n_contacts.mean(),
            "Metrics/valid_grasp_frac": valid_grasp.float().mean(),
            "Metrics/lift_height_m": lift.clamp(min=0.0).mean(),
            "Metrics/obj_tilt_rad": tilt.mean(),
            "Metrics/obj_spin_rad_s": spin.mean(),
            "Metrics/obj_angvel_rad_s": ang_vel.mean(),
            "Metrics/calm_in_air": (calm * (valid_grasp & in_air).float()).sum()
                / (valid_grasp & in_air).float().sum().clamp(min=1.0),
            "Metrics/grip_fingers_when_lifted": (
                n_contacts * lifted_now.float()).sum() / lifted_now.float().sum().clamp(min=1.0),
            "Metrics/in_retract_frac": (self._phase == 1).float().mean(),
            "Metrics/in_air_frac": in_air.float().mean(),
            "Metrics/hold_gate_m": lift_gate_m,
            "Metrics/secure_hold_frac": secure_hold.float().mean(),
            "Metrics/careful_hold_frac": still.float().mean(),
            "Metrics/careful_hold_ticks": self._hold_t.mean(),
            "Metrics/all_five_frac": all_five.float().mean(),
            "Metrics/touched_frac": self._touched.float().mean(),
            "Metrics/bad_physics_frac": bad.float().mean(),
            "Metrics/tipped_frac": self._tipped.float().mean(),
        }
        if self._ep_outcomes:
            import numpy as _np
            arr = _np.array(self._ep_outcomes, dtype=_np.float32)
            self.extras["log"]["Metrics/success_rate"] = float(arr[:, 0].mean())
            self.extras["log"]["Metrics/drop_rate"] = float(arr[:, 1].mean())
            self.extras["log"]["Metrics/lifted_rate"] = float(arr[:, 2].mean())
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        obj = self._obj_pos()
        obj_hand_dist = (obj - self._hand_pos()).norm(dim=-1)
        lift = obj[:, 2] - self._settle_z
        # опрокинул и не держит -> эпизод окончен (см. cfg.tip_terminate_tilt).
        # Считается здесь, а не в _get_rewards: DirectRLEnv зовёт _get_dones
        # раньше наград, так что переиспользовать их флаги нельзя.
        self._tipped = ((self._obj_tilt() > self.cfg.tip_terminate_tilt)
                        & ~self._valid_grasp(self._finger_contacts()))
        dropped = self._was_lifted & (
            (obj_hand_dist > self.cfg.drop_hand_dist) | (lift < -self.cfg.fell_below))
        fell_off = lift < -self.cfg.fell_below
        retract_done = self._retract_t > self.cfg.retract_steps + 60
        # NaN/Inf physics: truncate (time-limit style) so GAE does not bootstrap
        # through a corrupted state; reward for that step is already zeroed.
        bad = getattr(self, "_bad_physics", None)
        if bad is None:
            bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            bad = bad | torch.isnan(obj).any(dim=-1) | torch.isinf(obj).any(dim=-1)
            bad = bad | torch.isnan(obj_hand_dist) | torch.isinf(obj_hand_dist)
        terminated = self._success | dropped | fell_off | retract_done | self._tipped
        truncated = (
            (self.episode_length_buf >= self.max_episode_length - 1) | bad)
        return terminated, truncated

    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = env_ids.to(self.device)

        # record per-episode outcomes (before clearing the flags)
        n = len(env_ids)
        if hasattr(self, "_ep_outcomes"):
            s = self._success[env_ids].cpu()
            d = self._dropped[env_ids].cpu()
            lf = self._was_lifted[env_ids].cpu()
            for i in range(n):
                self._ep_outcomes.append(
                    (float(s[i]), float(d[i]), float(lf[i])))

        super()._reset_idx(env_ids)

        dev = self.device
        # ---- sample object pose: random shelf level, random lateral y ----
        shelf_idx = torch.randint(0, self._n_shelves, (n,), device=dev)
        lo = self._shelf_y_lo[shelf_idx]
        hi = self._shelf_y_hi[shelf_idx]
        y = torch.rand(n, device=dev) * (hi - lo) + lo

        # interpolate the grid along y (per sampled shelf row)
        gy = self._grid_ys
        yc = y.clamp(gy[0], gy[-1])
        step = gy[1] - gy[0]
        i0 = ((yc - gy[0]) / step).floor().long().clamp(0, len(gy) - 2)
        w = ((yc - gy[i0]) / step).unsqueeze(-1)
        q_arm = (self._grid_arm_qpos[shelf_idx, i0] * (1 - w)
                 + self._grid_arm_qpos[shelf_idx, i0 + 1] * w)      # (n, 7)
        settle_z = self._grid_row_z[shelf_idx]

        spawn_x = torch.full((n,), SHELF_DISTANCE - RL_ITEM_SETBACK, device=dev)
        item_pose = torch.zeros(n, 7, device=dev)
        item_pose[:, 0] = spawn_x
        item_pose[:, 1] = y
        item_pose[:, 2] = settle_z + 0.001
        item_pose[:, 3] = 1.0
        item_pose[:, :3] += self.scene.env_origins[env_ids]
        self.item.write_root_pose_to_sim(item_pose, env_ids=env_ids)
        self.item.write_root_velocity_to_sim(
            torch.zeros(n, 6, device=dev), env_ids=env_ids)

        # ---- arm joints from grid + noise ----
        q_sh = (q_arm[:, self._grid_shoulder_cols]
                + (torch.rand(n, 3, device=dev) * 2 - 1) * self.cfg.shoulder_noise)
        q_ctrl_arm = (q_arm[:, self._grid_ctrl_cols]
                      + (torch.rand(n, 4, device=dev) * 2 - 1) * self.cfg.arm_noise)

        # ---- fingers: mostly OPEN +- noise; sometimes wildly random ----
        # The hand now spawns right next to the can (small backoff), so fingers
        # start open (the can sits in the open hand) and the policy learns to
        # close them. Half-closed fingers this close would interpenetrate/shove.
        open_pose = self.cfg.finger_open_frac \
            * self._closed_pose.unsqueeze(0).expand(n, -1).clone()
        q_hand = open_pose + (torch.rand(n, open_pose.shape[1], device=dev) * 2 - 1) \
            * self.cfg.finger_noise
        crazy_env = torch.rand(n, device=dev) < self.cfg.crazy_finger_prob
        if crazy_env.any():
            for f_idx, cols in enumerate(self._finger_joint_cols):
                pick = crazy_env & (torch.rand(n, device=dev) < 0.4)
                if pick.any():
                    rnd = torch.rand(int(pick.sum()), len(cols), device=dev) \
                        * self._closed_pose[cols]
                    rows = torch.nonzero(pick).flatten()
                    q_hand[rows.unsqueeze(-1), cols.unsqueeze(0)] = rnd
        q_hand = q_hand.clamp(self._ctrl_lo[env_ids][:, self._hand_cols0:],
                              self._ctrl_hi[env_ids][:, self._hand_cols0:])

        # write joint state + matching PD targets (no jerk at t=0)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_pos[:, self._shoulder_ids] = q_sh
        joint_pos[:, self._ctrl_arm_ids] = q_ctrl_arm
        joint_pos[:, self._hand_ids] = q_hand
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)

        # ---- reset per-env buffers ----
        self._joint_targets[env_ids] = torch.cat([q_sh, q_ctrl_arm, q_hand], dim=-1)
        self._shoulder_start[env_ids] = q_sh
        self._shoulder_targets[env_ids] = q_sh
        self._phase[env_ids] = 0
        self._retract_t[env_ids] = 0.0
        self._stable_t[env_ids] = 0.0
        # resample the randomized retract trigger for these episodes
        req = torch.normal(self.cfg.stable_req_mean, self.cfg.stable_req_std,
                           (len(env_ids),), device=self.device).round()
        self._stable_req[env_ids] = req.clamp(self.cfg.stable_req_min,
                                              self.cfg.stable_req_max)
        self._prev_obj_z[env_ids] = settle_z + 0.001
        self._grasp_paid[env_ids] = 0.0
        self._envelop_paid[env_ids] = 0.0
        self._touched[env_ids] = False
        self._grasped_ever[env_ids] = False
        self._prev_surf[env_ids] = 0.1
        self._prev_tilt[env_ids] = 0.0
        self._grip_peak[env_ids] = 0.0
        self._hold_ref_quat[env_ids] = 0.0
        self._hold_ref_quat[env_ids, 0] = 1.0
        self._hold_t[env_ids] = 0.0
        self._was_secure[env_ids] = False
        self._prev_contacts[env_ids] = 0.0
        self._prev_obj_x[env_ids] = spawn_x
        self._prev_obj_vel[env_ids] = 0.0
        self._settle_z[env_ids] = settle_z
        self._spawn_x[env_ids] = spawn_x
        self._spawn_y[env_ids] = y
        self._was_lifted[env_ids] = False
        self._success[env_ids] = False
        self._dropped[env_ids] = False
        self._success_ready_t[env_ids] = 0.0
        self._bad_physics[env_ids] = False
        self._tipped[env_ids] = False
        self._prev_action[env_ids] = 0.0
        self.actions[env_ids] = 0.0
