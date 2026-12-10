"""RL-среда на ФИКСИРОВАННОЙ сцене из манифеста (решения гриль-сессии 2026-08-17).

Правила:
  * одна модель = одна сцена: целевой объект один, соседи фиксированы,
    физика фиксирована; единственный рандом — лёгкий шум стартовой позы кисти;
  * валидация 1в1: канонические позы объектов снимаются ОДИН раз после
    settle-прогона и телепортируются на каждом ресете; манифест сцены — файл;
  * политика видит соседей: K=3 ближайших к ладони, по 9 чисел
    (rel_pos в ладони 3 + габариты 3 + лин. скорость в ладони 3);
  * чистый вектор наблюдений (146): без мёртвых phase/progress, без 33 точек
    цилиндра — геометрия цели уже есть в obj_rel/quat + габаритах соседей;
  * чистый набор ревардов (16 термов вместо 40);
  * терминация с штрафом: цель опрокинута (>45 град без хвата) -10;
    сосед опрокинут (>30 град) или сдвинут (>5 см) -6.

Наследует хелперы G1GraspEnv (контакты, наклоны, кинематика пальцев),
но собирает сцену, наблюдения, награды и терминации заново.
"""

import grasp_paths as _GP  # noqa: E402
import json
from pathlib import Path

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_conjugate, quat_mul, quat_apply, quat_rotate_inverse

from grasp_env import (
    FINGER_ORDER,
    G1GraspEnv,
    G1GraspEnvCfg,
    ROBOT_INIT_POS,
)
from robot_cfg import RIGHT_ARM_JOINT_NAMES, make_g1_inspire_cfg

# --- вектор наблюдений -----------------------------------------------------
NBR_K = 3
HAND_NBR_BODIES = ["right_hand_base_link", "R_thumb_proximal_base", "R_thumb_proximal", "R_thumb_intermediate", "R_thumb_distal",
                   "R_index_proximal", "R_index_intermediate", "R_middle_proximal", "R_middle_intermediate",
                   "R_ring_proximal", "R_ring_intermediate", "R_pinky_proximal", "R_pinky_intermediate"]
# «двойники» цели (перенесено из ~/grasp_repo 28.10): банки другого вида, масштабируемые до габаритов цели
# (visual_twin). Подменяется только USD цели и товаров того же вида в ряду; dims/масса/трение остаются как у цели.
_TWIN_ROOT = "${RBM_ROOT}/assets_usd/preprocessed/"
TWINS = {
    "monster": (_TWIN_ROOT + "monster_energy_drink_rotated/monster_energy_drink_rotated.usd", (0.0707, 0.0707, 0.176)),
    "shock": (_TWIN_ROOT + "shock_energy_drink/shock_energy_drink.usd", (0.0673, 0.0673, 0.168)),
    "genshin": (_TWIN_ROOT + "guoba_chili_energy_drink_rotated/guoba_chili_energy_drink_rotated.usd", (0.0642, 0.0642, 0.160)),
    "colazero": (_TWIN_ROOT + "coca-coka_can_rotated/coca-coka_can_rotated.usd", (0.0567, 0.0567, 0.145)),
    "mountaindew": (_TWIN_ROOT + "mountainDew/mountainDew.usd", (0.0862, 0.0862, 0.150)),
}
NBR_FEAT = 9          # rel_pos(3) + dims(3) + lin_vel(3)
# q19 + dq19 + obj_rel3 + obj_vel3 + obj_quat4 + obj_ang3 + grav3
# + ftip15 + surf5 + contact5 + fmag5 + fdir15 + height1 + nbr27 + act19
NUM_OBS_SCENE = 19 + 19 + 3 + 3 + 4 + 3 + 3 + 15 + 5 + 5 + 5 + 15 + 1 \
    + NBR_K * NBR_FEAT + 19
PRIV_DIM_SCENE = 12   # true obj lin vel3 + ang vel3 + tilt1 + surf5 (без mass/fric)


@configclass
class SceneGraspEnvCfg(G1GraspEnvCfg):
    """Фикс-сцена из манифеста. Наследует физ-константы и веса, но сцену,
    наблюдения и часть логики переопределяет SceneGraspEnv."""

    scene_manifest: str = ""          # путь к scene_seedNNN.json (обязателен)
    start_pose: str = ""              # путь к start_pose JSON (7 суставов руки)
    # старт-куррикулум: доля эпизодов стартует на CEM-дуге к якорю-хвату,
    # чтобы разведка увидела окрестность обхвата (для широких объектов)
    curr_anchor: str = ""             # путь к grasp_anchor JSON; "" = выкл
    curr_frac: float = 0.0            # доля эпизодов на дуге
    curr_alpha_max: float = 0.9       # макс. продвижение к якорю (1 = сам якорь)
    # куррикулум ОТРЫВА: доля эпизодов стартует из якоря, первые шаги ведёт
    # скрипт (смыкание пальцев -> подъём плеча), затем управление у политики
    # с объектом уже в воздухе — чтобы разведка увидела оплачиваемую зону
    lift_curr_frac: float = 0.0
    lift_curr_close: int = 30         # шагов на смыкание
    lift_curr_lift: int = 20          # шагов на подъём
    lift_curr_delta: float = 0.15     # рад; подъём плеча (минус = вверх)
    anchor_arm_noise: float = 0.02    # шум руки для якорных стартов (малый:
                                      # большой промахивается мимо объекта)
    # Парковка робота: как R1 в demo, база встаёт НАПРОТИВ целевого товара.
    # Правое плечо G1 на y ~ -0.16 от торса, поэтому торс = target_y + 0.16.
    # Часть фикс-сцены (не рандом). None = вычислить из манифеста.
    robot_y: float | None = None
    # рандомизация позы робота (реализм: в жизни он не стоит идеально):
    # поворот корпуса (всего робота, с ногами) вокруг вертикали и сдвиг базы
    robot_yaw_range: float = 0.0      # рад; ±диапазон (0.52 = ±30°)
    robot_pos_range: float = 0.0      # м;   ±сдвиг базы по x/y (0.05 = ±5 см)
    robot_pose_fixed: str = ""        # "yaw,dx,dy": фиксированная поза базы (таблица поз), вместо случайной
    shoulder_y_offset: float = 0.16
    use_backstop: bool = False        # в фикс-сцене упора нет (соседи и есть упор)

    # --- стартовый шум (гриль Q9/Q10): лёгкий, crazy-пальцев нет ---
    shoulder_noise = 0.02
    arm_noise = 0.08
    finger_open_frac = 0.1
    finger_noise = 0.05
    crazy_finger_prob = 0.0

    # --- SUCCESS v4 (замечание Макса 2026-08-18: щипок/прижатие к соседям
    # проходило v3 как успех). Банку надо СХВАТИТЬ И УДЕРЖАТЬ В ВОЗДУХЕ:
    # явный отрыв >= 4 см, дольше держать, и никакой опоры на соседей ---
    success_lift_lo: float = 0.04     # м; было lift_threshold=0.01
    success_lift_hi: float = 0.12     # м; базовые 0.06 калибровались под банку
                                      # 15 см; крупным объектам нужен свой
                                      # потолок (переопределять на запуске)
    success_nbr_force: float = 0.5    # Н; контакт банка-сосед аннулирует "в воздухе"
    nbr_contact_radius: float = 0.35  # м; по центрам, с запасом на крупные объекты
    # скорость: в сцену попадают только соседи ближе этого радиуса к цели (минимум NBR_K ближайших);
    # 0 = все из манифеста. Каждый сосед -- отдельный RigidObject, и его поза/скорость пишутся и читаются
    # отдельными вызовами PhysX: при 50 соседях это ~60% времени шага (профиль 24.09)
    nbr_spawn_radius: float = 0.0
    table_z: float = 0.0               # высота столешницы в режиме стола (0 = высота рабочей доски)
    visual_twin: str = ""             # имя из TWINS: цель и товары того же вида -- банка другого вида в габаритах цели
    table_mode: int = 0                 # 1: стол вместо стеллажа (столешница на высоте доски, сверху свободно, соседи отодвинуты)
    contact_history: int = 3          # кадров истории у датчиков контакта (история нигде не читается; 1 = быстрее)
    # сцена во всех средах одинаковая -> физику можно клонировать, а не строить 4096 раз:
    # при False процесс на 4096 сред держит 75-100 ГБ RAM и стартует 6+ минут (25.09)
    replicate_physics: int = 0

    # --- МОСТ к v4 (включается оверрайдами при resume, дефолт выкл):
    # ловушка gen3: hold-пакет оплачивает удержание банки В КОНТАКТЕ с рядом
    # на ~2 см, free падает, ready=0 сотни итераций. Мост даёт плотный
    # градиент в v4-зону и/или перестаёт оплачивать удержание в контакте ---
    # v4-исправление: 30 тиков (0.6 с) удержания; ранее наследовалось 10 из
    # базового cfg — правка заменой строки молча не применилась (урок: replace
    # только с assert)
    success_ready_ticks = 30
    # качество хвата большим пальцем: успех засчитывается, только если thumb
    # в контакте (входит в valid_grasp) И не подогнут сверх этой доли диапазона
    success_thumb_curl = 0.85
    rew_freehold: float = 0.0         # >0: +за (хват & воздух & СВОБОДНА & lift>=порога)
    freehold_lift: float = 0.03       # м; порог моста (ниже v4-порога 4 см)
    hold_gate_free: int = 0           # 1: hold-пакет платит ТОЛЬКО свободной банке
    freehold_calm: int = 0            # 1: мост платит только при ang_vel<порога
                                      # успеха (проба: банка вращается 1.4 рад/с,
                                      # angvel-гейт рвёт 71% серий)

    # --- терминации (гриль Q16/Q17) ---
    tip_terminate_tilt = 0.79         # цель: 45 град без хвата
    pen_tip = -10.0
    nbr_tilt_max = 0.52               # сосед: 30 град
    nbr_shift_max = 0.05              # или сдвиг 5 см
    pen_nbr_fail = -6.0
    # деликатный хват (19.10): штрафы за любые касания соседей, по умолчанию выключены
    pen_obj_nbr: float = 0.0          # за Н силы объект<->соседи после захвата (до 5 Н)
    pen_hand_nbr: float = 0.0         # за Н силы кисть/пальцы<->соседи (до 5 Н), включает датчик hand_nbr
    pen_nbr_move: float = 0.0         # за каждый см максимального сдвига соседа от исходной позы (до 5 см)

    # --- чистый набор весов (база C1; C2..C5 меняют их оверрайдами) ---
    rew_approach = 3.0
    rew_first_contact = 2.0
    rew_contact = 0.1
    rew_wrap = 0.3
    rew_valid_grasp = 0.8
    grasp_reward_budget = 80
    rew_lift_progress = 8.0
    rew_stable_hold = 0.6
    rew_settle = 0.5
    rew_careful_hold = 2.0
    rew_success = 100.0
    pen_time = -0.05
    # эстетика хвата: штраф за перегиб большого пальца сверх доли диапазона
    # (загнутый в кулак thumb при удержании). 0 = выключено.
    pen_thumb_curl = 0.0
    thumb_curl_hi = 0.85
    # штраф за раннее смыкание: пальцы держать открытыми, пока ладонь дальше
    # open_dist от цели (подход «клешнёй», а не кулаком). 0 = выключено.
    pen_early_close = 0.0
    open_dist = 0.08
    # обхват: контакты ниже этой высоты от дна объекта не считаются хватом
    # (закрывает «лопату» — подсовывание пальцев под дно). 0 = выкл.
    wrap_min_bottom: float = 0.0
    # трение цели/полки поверх манифеста (0 = брать из манифеста): предмет
    # выскальзывает из хвата — поднимаем сцепление
    friction_override: float = 0.0
    robot_friction: float = 0.0        # трение робота (пальцев) отдельно; 0 = не трогать
    # --- домен-рандомизация физики цели (на каждом ресете), 0 = выключено
    dr_mass_lo: float = 0.0
    dr_mass_hi: float = 0.0            # кг; масса цели ~ U[lo, hi]
    dr_fric_lo: float = 0.0
    dr_fric_hi: float = 0.0            # трение цели ~ U[lo, hi]; полка и пальцы -- из манифеста / robot_friction
    priv_phys: int = 0                 # 1: масса и трение цели -- первые два числа привилегированных наблюдений (критик + system-ID голова)
    # --- расписание ужесточения критерия успеха (итерации от старта прогона; 0 = выключено)
    crit_it0: int = 0
    crit_it1: int = 0
    crit_ang_start: float = 2.0        # рад/с на старте -> success_ang_vel_max к crit_it1
    crit_ticks_start: int = 15         # тиков готовности на старте -> success_ready_ticks к crit_it1
    steps_per_iter: int = 96
    pen_grip_over: float = 0.0        # штраф за суммарную силу сжатия выше grip_max_N: -pen * (F - max)/max
    grip_max_N: float = 40.0
    # ОБХВАТ, а не кулак: кончики должны стоять по РАЗНЫЕ стороны объекта
    # (большой палец против остальных, объект между ними), иначе сжатая в кулак
    # кисть, прижатая к боку, формально проходит как хват
    require_opposition: int = 0
    opp_min_span: float = 0.03        # м; мин. раствор между большим и прочими
    # бонус за полный обхват пятью пальцами (крупным объектам нужен весь хват)
    rew_all_five: float = 0.0
    # --- кисть как у настоящей Inspire (URDF Unitree): 6 моторов, фаланги сцеплены
    couple_fingers: int = 0            # 1: цели пальцев проецируются на сцепку (палец 1:1, большой 1.6/2.4)
    hand_effort: float = 0.0           # Н*м, предел момента суставов кисти в PhysX (URDF: 1.0); 0 = пресет (100)
    # --- хват 5 из 5 по СИЛЕ: valid_grasp только если каждый палец давит > five_force_min
    require_all_five: int = 0
    five_force_min: float = 1.0        # Н на палец (контакт палец<->объект)
    # мягкий вход: сколько пальцев должно давить > five_force_min; от five_need_start
    # к 5 линейно между итерациями five_it0..five_it1 (счётчик шагов среды, как у crit_*)
    five_need_start: int = 5
    # pick с выносом (паритет v1): успех только если объект вынут за край доски
    pick_extract: int = 0
    extract_margin: float = 0.01       # м: центр объекта перед краем доски на R + margin
    rew_extract: float = 0.0           # за каждый см выноса к себе, пока объект в хвате и на весу
    five_it0: int = 0
    five_it1: int = 0
    pen_finger_lost: float = 0.0       # <0: штраф за каждый ненагруженный палец, когда объект на весу
    # штраф за ГОРИЗОНТАЛЬНОЕ волочение объекта в хвате: снимать с полки надо
    # вверх, а не тащить/выковыривать вбок
    pen_horiz_lift: float = 0.0
    pen_drop = -15.0
    pen_push = -0.5
    pen_action_rate = -0.002

    def __post_init__(self):
        # G1GraspEnvCfg.__post_init__ собирает робота, полку, целевой item
        # (тот же USD колы), сенсоры пальцев/цели/руки. Поверх: позиция цели
        # из манифеста + соседи. Упор выключен полем use_backstop.
        super().__post_init__()
        self.observation_space = NUM_OBS_SCENE

        if not self.scene_manifest:
            # конфиг создаётся ДО присвоения полей (паттерн configclass);
            # вызывающий код обязан присвоить manifest и вызвать __post_init__
            # повторно -- проверка наличия сцены живёт в SceneGraspEnv.__init__
            return
        m = _GP.jloads(_GP.resolve_data(self.scene_manifest).read_text())
        if self.nbr_spawn_radius > 0.0:
            _tp = np.array(m["target"]["pos"][:2])
            _d = [float(np.linalg.norm(np.array(r["pos"][:2]) - _tp)) for r in m["neighbors"]]
            _keep = sorted(range(len(_d)), key=lambda i: _d[i])
            _keep = [i for i in _keep if _d[i] < self.nbr_spawn_radius] or _keep[:NBR_K]
            if len(_keep) < NBR_K:
                _keep = sorted(range(len(_d)), key=lambda i: _d[i])[:NBR_K]
            m = dict(m); m["neighbors"] = [m["neighbors"][i] for i in sorted(_keep)]
            print(f"[scene_env] соседей в сцене: {len(m['neighbors'])} из {len(_d)} (радиус {self.nbr_spawn_radius} м)")
        if self.table_mode:
            # стол: 3 ближайших соседа переставлены на 20-32 см от цели (вглубь и в стороны), доступ свободный
            _t = m["target"]; _x0, _y0 = float(_t["pos"][0]), float(_t["pos"][1])
            _nb = sorted(m["neighbors"], key=lambda r: (r["pos"][0] - _x0) ** 2 + (r["pos"][1] - _y0) ** 2)[:NBR_K]
            _off = [(0.20, 0.25), (0.20, -0.25), (0.32, 0.0)]
            _bz0 = float(m.get("board_top_z", 0.978)); _bz = float(self.table_z) if self.table_z > 0 else _bz0; _dz = _bz - _bz0
            m = dict(m); m["neighbors"] = [dict(r, pos=[_x0 + dx, _y0 + dy, float(r["pos"][2]) + _dz]) for r, (dx, dy) in zip(_nb, _off)]
            m["target"] = dict(_t, pos=[float(_t["pos"][0]), float(_t["pos"][1]), float(_t["pos"][2]) + _dz]); m["board_top_z"] = _bz
            _sp = m["shelf"]["pos"]
            self.scene.shelf = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/shelf",
                spawn=sim_utils.CuboidCfg(
                    size=(0.55, 1.55, 0.04),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.30))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(float(_sp[0]), float(_sp[1]), _bz - 0.02)))
            print(f"[scene_env] РЕЖИМ СТОЛА: столешница на {_bz:.3f} м, соседей {len(m['neighbors'])} (отодвинуты на 20-32 см)")
        self._manifest = m

        t = m["target"]
        if self.robot_y is None:
            self.robot_y = float(t["pos"][1]) + self.shoulder_y_offset
        self.scene.robot = make_g1_inspire_cfg(
            init_pos=(ROBOT_INIT_POS[0], self.robot_y, ROBOT_INIT_POS[2]))
        # ЦЕЛЕВОЙ АССЕТ из манифеста — иначе остаётся унаследованный USD колы,
        # и «новый объект» превращается в банку колы на месте цели
        self.scene.item.spawn.usd_path = t["usd"]
        _twin_usd, _twin_scale = None, None
        if self.visual_twin:
            import os as _os
            if self.visual_twin not in TWINS:
                raise ValueError(f"visual_twin={self.visual_twin}: нет в TWINS {sorted(TWINS)}")
            _twin_usd, _tw = TWINS[self.visual_twin]
            _twin_usd = _os.path.expandvars(_twin_usd)
            _tdw = max(float(t["dims"][0]), float(t["dims"][1]))
            _twin_scale = (_tdw / _tw[0], _tdw / _tw[1], float(t["dims"][2]) / _tw[2])
            self.scene.item.spawn.usd_path = _twin_usd
            self.scene.item.spawn.scale = _twin_scale
            print(f"[scene_env] двойник цели: {self.visual_twin}, масштаб {tuple(round(v, 3) for v in _twin_scale)}", flush=True)
        self.scene.item.init_state.pos = tuple(t["pos"])
        # Прокси-геометрия цели (surf-дистанции, центр для approach/CEM) — из
        # габаритов манифеста. Без этого остаются размеры колы из базового cfg,
        # и approach платит за вдавливание пальцев ВНУТРЬ крупного объекта:
        # фиктивная поверхность лежит под его реальными стенками.
        _w, _d, _h = (float(x) for x in t["dims"])
        self.object_radius = max(_w, _d) / 2
        self.object_half_height = _h / 2
        self._target_half_dims = (_w / 2, _d / 2, _h / 2)   # box-SDF цели
        # полоса оплаты подъёма должна покрывать весь коридор успеха
        self.lift_band_hi = 0.13
        # ладонь↔полка отдельным ФИЛЬТРОВАННЫМ сенсором: net-force ладони нельзя
        # использовать напрямую — в него попадает законный контакт с целью
        self.scene.palm_shelf = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/right_hand_base_link",
            update_period=0.0,
            history_length=3,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/shelf"],
        )
        yaw = float(t["yaw"])
        self.scene.item.init_state.rot = (
            float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))

        # ближайшие к цели соседи -> ДОБАВЛЯЮТСЯ в фильтр контакт-сенсора
        # банки (колонки 6+), чтобы "в воздухе" означало "не опирается ни на
        # полку, ни на соседей" (v4). Дальние соседи в сенсор не включаются.
        import numpy as _np
        tp = _np.array(m["target"]["pos"][:2])
        near_ids = [i for i, r in enumerate(m["neighbors"])
                    if _np.linalg.norm(_np.array(r["pos"][:2]) - tp)
                    < self.nbr_contact_radius]
        self._near_nbr_ids = near_ids
        self.scene.item_contacts.filter_prim_paths_expr = (
            self.scene.item_contacts.filter_prim_paths_expr
            + ["{ENV_REGEX_NS}/nbr_" + str(i) for i in near_ids])
        if self.pen_hand_nbr != 0.0 and near_ids:
            # ладонь и каждое звено Inspire <-> ближайшие соседи (фильтр PhysX -- только датчик на одно тело)
            for _k, _b in enumerate(HAND_NBR_BODIES):
                setattr(self.scene, f"hand_nbr_{_k}", ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + _b, update_period=0.0, history_length=3,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/nbr_" + str(i) for i in near_ids]))

        # соседи: индивидуальные rigid objects, позы из манифеста
        for i, r in enumerate(m["neighbors"]):
            yaw = float(r["yaw"])
            _same = _twin_usd is not None and r.get("prefix") == t.get("prefix")   # товар цели -- тоже двойник
            setattr(self.scene, f"nbr_{i}", RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/nbr_" + str(i),
                spawn=sim_utils.UsdFileCfg(
                    usd_path=_twin_usd if _same else r["usd"],
                    scale=_twin_scale if _same else None,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        angular_damping=0.2),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=tuple(r["pos"]),
                    rot=(float(np.cos(yaw / 2)), 0.0, 0.0,
                         float(np.sin(yaw / 2)))),
            ))
        self.scene.replicate_physics = bool(self.replicate_physics)
        for _name in list(vars(self.scene)):
            _sc = getattr(self.scene, _name)
            if isinstance(_sc, ContactSensorCfg):
                _sc.history_length = int(self.contact_history)


class SceneGraspEnv(G1GraspEnv):
    cfg: SceneGraspEnvCfg

    # ------------------------------------------------------------------
    # init helpers (перекрывают грид-логику базовой среды)
    # ------------------------------------------------------------------
    def _load_grid(self):
        """Вместо IK-грида: стартовая поза руки из файла (CEM-калибровка)."""
        cfg = self.cfg
        if not cfg.start_pose:
            raise ValueError("start_pose file is required (run tune_start_pose.py)")
        if cfg.start_pose == "@default":
            # для tune_start_pose.py: старт из дефолтной позы, CEM найдёт лучше
            ids, _ = self.robot.find_joints(RIGHT_ARM_JOINT_NAMES,
                                            preserve_order=True)
            self._start_arm_q = self.robot.data.default_joint_pos[
                0, torch.tensor(ids, device=self.device)].clone()
        else:
            d = _GP.jloads(_GP.resolve_data(cfg.start_pose).read_text())
            assert d["joint_names"] == RIGHT_ARM_JOINT_NAMES, "joint order mismatch"
            self._start_arm_q = torch.tensor(
                d["arm_q"], dtype=torch.float32, device=self.device)   # (7,)
        self._anchor_arm_q = None
        if cfg.curr_anchor:
            a = _GP.jloads(_GP.resolve_data(cfg.curr_anchor).read_text())
            assert a["joint_names"] == RIGHT_ARM_JOINT_NAMES, "anchor joint order mismatch"
            self._anchor_arm_q = torch.tensor(
                a["arm_q"], dtype=torch.float32, device=self.device)   # (7,)
        # порядок колонок: как в базовой среде (shoulder cols / ctrl cols)
        name_to_col = {n: i for i, n in enumerate(RIGHT_ARM_JOINT_NAMES)}
        self._grid_shoulder_cols = torch.tensor(
            [name_to_col[n] for n in
             ("right_shoulder_pitch_joint", "right_shoulder_roll_joint",
              "right_shoulder_yaw_joint")], device=self.device)
        self._grid_ctrl_cols = torch.tensor(
            [name_to_col[n] for n in
             ("right_elbow_joint", "right_wrist_roll_joint",
              "right_wrist_pitch_joint", "right_wrist_yaw_joint")],
            device=self.device)
        # канонический снапшот сцены заполняется в _settle_scene при 1-м reset
        self._canon_ready = False
        self._settle_z = torch.zeros(self.num_envs, device=self.device)

    def _apply_dr(self, env_ids):
        """Домен-рандомизация массы/трения цели для env_ids (на каждом ресете)."""
        cfg = self.cfg
        if cfg.dr_mass_hi <= 0.0 and cfg.dr_fric_hi <= 0.0:
            return
        n = len(env_ids); idx = env_ids.cpu()
        try:
            view = self.item.root_physx_view
            if cfg.dr_mass_hi > 0.0:
                masses = view.get_masses()
                m = torch.rand(n, device=masses.device) * (cfg.dr_mass_hi - cfg.dr_mass_lo) + cfg.dr_mass_lo
                masses[idx] = m.unsqueeze(-1).expand(-1, masses.shape[1]) / masses.shape[1]
                view.set_masses(masses, idx)
                self._obj_mass[env_ids] = m.to(self.device)
            if cfg.dr_fric_hi > 0.0:
                mats = view.get_material_properties()
                f = torch.rand(n, device=mats.device) * (cfg.dr_fric_hi - cfg.dr_fric_lo) + cfg.dr_fric_lo
                mats[idx, :, 0] = f.unsqueeze(-1); mats[idx, :, 1] = f.unsqueeze(-1)
                view.set_material_properties(mats, idx)
                self._obj_friction[env_ids] = f.to(self.device)
        except Exception as e:  # noqa: BLE001
            print(f"[scene_env] DR физики не применилась: {e}")

    def _randomize_dynamics(self):
        """Физика ФИКСИРОВАНА (гриль Q19): масса/трение цели из манифеста."""
        m = self.cfg._manifest["physics"]
        fr = (self.cfg.friction_override if self.cfg.friction_override > 0.0
              else m["target_friction"])
        try:
            view = self.item.root_physx_view
            mats = view.get_material_properties()
            mats[..., 0] = fr
            mats[..., 1] = fr
            view.set_material_properties(mats, torch.arange(view.count))
            masses = view.get_masses()
            masses[:] = m["target_mass"]
            view.set_masses(masses, torch.arange(view.count))
            self._obj_mass = masses.sum(dim=-1).to(self.device)
            self._obj_friction = torch.full(
                (self.num_envs,), fr, device=self.device)
        except Exception as e:  # noqa: BLE001
            print(f"[scene_env] could not set target physics: {e}")
        try:
            shelf = self.scene["shelf"]
            sview = shelf.root_physx_view
            smats = sview.get_material_properties()
            sfr = (self.cfg.friction_override if self.cfg.friction_override > 0.0
                   else m["shelf_friction"])
            smats[..., 0] = sfr
            smats[..., 1] = sfr
            sview.set_material_properties(smats, torch.arange(sview.count))
        except Exception as e:  # noqa: BLE001
            print(f"[scene_env] could not set shelf friction: {e}")

    def __init__(self, cfg: SceneGraspEnvCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev = self.device
        n = self.num_envs
        if not hasattr(cfg, "_manifest"):
            raise ValueError("scene_manifest not applied: set cfg.scene_manifest "
                             "and call cfg.__post_init__() before env creation")
        m = cfg._manifest

        self._palm_shelf_sensor = self.scene.sensors["palm_shelf"]
        self._hand_nbr_sensors = [self.scene.sensors[k] for k in sorted(self.scene.sensors.keys()) if k.startswith("hand_nbr_")]
        _rf = cfg.friction_override if cfg.friction_override > 0.0 else cfg.robot_friction
        if _rf > 0.0:
            try:  # сцепление ПАЛЬЦЕВ: предмет выскальзывает именно из кисти
                rv = self.robot.root_physx_view
                rm = rv.get_material_properties()
                rm[..., 0] = _rf
                rm[..., 1] = _rf
                rv.set_material_properties(rm, torch.arange(rv.count))
                print(f"[scene_env] трение робота = {_rf}; цель/полка из манифеста: {cfg._manifest['physics']}")
            except Exception as e:  # noqa: BLE001
                print(f"[scene_env] не удалось поднять трение робота: {e}")
        if cfg.hand_effort > 0.0:
            lim = torch.full((self.num_envs, len(self._hand_ids)), float(cfg.hand_effort),
                             device=self.device)
            self.robot.write_joint_effort_limit_to_sim(lim, joint_ids=self._hand_ids)
            print(f"[scene_env] предел момента кисти = {cfg.hand_effort} Н*м")
        if cfg.couple_fingers:
            names = [self.robot.joint_names[i] for i in self._hand_ids]
            col = {n: k for k, n in enumerate(names)}
            self._couple_fingers = [(col[f"R_{f}_proximal_joint"], col[f"R_{f}_intermediate_joint"])
                                    for f in ("index", "middle", "ring", "pinky")]
            self._couple_thumb = (col["R_thumb_proximal_pitch_joint"],
                                  col["R_thumb_intermediate_joint"], col["R_thumb_distal_joint"])
            print(f"[scene_env] сцепка пальцев Inspire: {self._couple_fingers}, большой {self._couple_thumb}")
        hd = getattr(cfg, "_target_half_dims", None) or \
            (cfg.object_radius, cfg.object_radius, cfg.object_half_height)
        self._half_dims_t = torch.tensor(hd, dtype=torch.float32, device=dev)
        self._shelf_front_x = float(m["shelf"]["pos"][0]) - 0.275     # передний край полки (глубина 0.55)
        self._obj_R = float(max(hd[0], hd[1]))
        # фейковый lift от наклона: подъём центра основания при опрокидывании
        self._tilt_lift_arm = float((hd[0] ** 2 + hd[1] ** 2) ** 0.5)

        self._neighbors: list[RigidObject] = [
            self.scene[f"nbr_{i}"] for i in range(len(m["neighbors"]))]
        self._nbr_dims = torch.tensor(
            [r["dims"] for r in m["neighbors"]],
            dtype=torch.float32, device=dev).reshape(-1,3)        # (M,3)
        # включаем разумную массу/трение соседям (однократно)
        for nb in self._neighbors:
            try:
                v = nb.root_physx_view
                mats = v.get_material_properties()
                mats[..., :2] = 1.5
                v.set_material_properties(mats, torch.arange(v.count))
            except Exception:  # noqa: BLE001
                pass

        # канонические позы (заполняются после settle в первом reset)
        M = len(self._neighbors)
        self._canon_item = torch.zeros(n, 7, device=dev)
        self._canon_nbr = torch.zeros(n, M, 7, device=dev)
        self._nbr_failed = torch.zeros(n, dtype=torch.bool, device=dev)
        self._nbr_failed_new = torch.zeros(n, dtype=torch.bool, device=dev)

        # состояние эпизода, которого нет в базе / нужно заново
        self._success_ready_t = torch.zeros(n, device=dev)
        self._lift_best = torch.zeros(n, device=dev)

    # ------------------------------------------------------------------
    # settle: один раз уложить сцену физикой, снять канонический снапшот
    # ------------------------------------------------------------------
    def _settle_scene(self):
        n, dev = self.num_envs, self.device
        # рука вниз (дефолтная поза), чтобы не мешать укладке
        jp = self.robot.data.default_joint_pos.clone()
        self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
        self.robot.set_joint_position_target(jp)
        for _ in range(60):   # ~0.3 с физики
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)
        org = self.scene.env_origins
        self._canon_item[:, :3] = self.item.data.root_pos_w - org
        self._canon_item[:, 3:] = self.item.data.root_quat_w
        for k, nb in enumerate(self._neighbors):
            self._canon_nbr[:, k, :3] = nb.data.root_pos_w - org
            self._canon_nbr[:, k, 3:] = nb.data.root_quat_w
        self._settle_z[:] = self._canon_item[:, 2]
        self._canon_ready = True
        drop = 0.0 if not self._neighbors else float((torch.tensor(
            [r["pos"][2] for r in self.cfg._manifest["neighbors"]],
            device=dev) - self._canon_nbr[0, :, 2]).abs().max())
        print(f"[scene_env] settled: target z={self._settle_z[0]:.3f}, "
              f"max neighbor settle drop={drop * 1000:.1f} mm")
        _dr = (torch.tensor([r["pos"][2] for r in self.cfg._manifest["neighbors"]], device=dev) - self._canon_nbr[0, :, 2])
        _bad = [(i, round(float(d) * 1000)) for i, d in enumerate(_dr) if abs(float(d)) > 0.09]
        if _bad:
            print(f"[scene_env] соседи, просевшие > 9 см при осадке (индекс, мм): {_bad}; "
                  + "; ".join(f"nbr_{i}={self.cfg._manifest['neighbors'][i]['entity']}@({self.cfg._manifest['neighbors'][i]['pos'][0]:.2f},{self.cfg._manifest['neighbors'][i]['pos'][1]:.2f})" for i, _ in _bad[:6]), flush=True)

    # ------------------------------------------------------------------
    # reset: телепорт сцены в канон + рука в стартовую позу с шумом
    # ------------------------------------------------------------------
    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = env_ids.to(self.device)
        n = len(env_ids)
        dev = self.device

        if hasattr(self, "_ep_outcomes"):
            s = self._success[env_ids].cpu()
            d = self._dropped[env_ids].cpu()
            lf = self._was_lifted[env_ids].cpu()
            st = self._success_strict[env_ids].cpu() if hasattr(self, "_success_strict") else s
            for i in range(n):
                self._ep_outcomes.append((float(s[i]), float(d[i]), float(lf[i]), float(st[i])))
        if hasattr(self, "_success_strict"):
            self._success_strict[env_ids] = False; self._strict_t[env_ids] = 0.0
        self._apply_dr(env_ids)

        # НЕ вызываем G1GraspEnv._reset_idx (грид-логика); зовём деда
        super(G1GraspEnv, self)._reset_idx(env_ids)

        if not self._canon_ready:
            self._settle_scene()

        org = self.scene.env_origins[env_ids]
        pose = self._canon_item[env_ids].clone()
        pose[:, :3] += org
        self.item.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.item.write_root_velocity_to_sim(
            torch.zeros(n, 6, device=dev), env_ids=env_ids)
        for k, nb in enumerate(self._neighbors):
            po = self._canon_nbr[env_ids, k].clone()
            po[:, :3] += org
            nb.write_root_pose_to_sim(po, env_ids=env_ids)
            nb.write_root_velocity_to_sim(
                torch.zeros(n, 6, device=dev), env_ids=env_ids)

        # кто стартует из якоря — решаем ДО рандомизации базы: якорь задан в
        # СУСТАВАХ, при повёрнутой базе кисть промахивается мимо цели на ~25 см
        lift_m = torch.zeros(n, dtype=torch.bool, device=dev)
        if self._anchor_arm_q is not None and self.cfg.lift_curr_frac > 0:
            lift_m = torch.rand(n, device=dev) < self.cfg.lift_curr_frac
        on_arc = lift_m.clone()
        if self._anchor_arm_q is not None and self.cfg.curr_frac > 0:
            on_arc = on_arc | (torch.rand(n, device=dev) < self.cfg.curr_frac)

        # поза робота: поворот корпуса (целиком, с ногами) и сдвиг базы —
        # в реальности робот не стоит идеально перпендикулярно полке
        _fix = str(self.cfg.robot_pose_fixed or "")
        if _fix or self.cfg.robot_yaw_range > 0.0 or self.cfg.robot_pos_range > 0.0:
            base = self.robot.data.default_root_state[env_ids].clone()
            free = (~on_arc).float()          # якорным базу не крутим
            yaw = (torch.rand(n, device=dev) * 2 - 1) \
                * self.cfg.robot_yaw_range * free
            if _fix:
                _fy, _fdx, _fdy = (float(v) for v in _fix.split(","))
                yaw = torch.full((n,), _fy, device=dev) * free
            half = yaw * 0.5
            qz = torch.stack([torch.cos(half), torch.zeros_like(half),
                              torch.zeros_like(half), torch.sin(half)], dim=-1)
            new_q = quat_mul(qz, base[:, 3:7])
            pos = base[:, :3]
            pos[:, :2] += (torch.rand(n, 2, device=dev) * 2 - 1) \
                * self.cfg.robot_pos_range * free.unsqueeze(1)
            if _fix:
                pos[:, 0] += _fdx * free; pos[:, 1] += _fdy * free
            self.robot.write_root_pose_to_sim(
                torch.cat([pos + org, new_q], dim=-1), env_ids=env_ids)
            self.robot.write_root_velocity_to_sim(
                torch.zeros(n, 6, device=dev), env_ids=env_ids)

        # рука: стартовая поза + лёгкий шум; пальцы открыты + мелкий шум
        q_arm = self._start_arm_q.unsqueeze(0).expand(n, -1).clone()
        if self._anchor_arm_q is not None and on_arc.any():
            # старт-куррикулум: часть эпизодов — на CEM-дуге к якорю;
            # lift-куррикулум стартует ровно из якоря (alpha=1)
            al = torch.rand(n, device=dev) * self.cfg.curr_alpha_max
            al = torch.where(lift_m, torch.ones_like(al), al)
            al = al * on_arc.float()
            qa = ((1 - al).unsqueeze(1) * q_arm
                  + al.unsqueeze(1) * self._anchor_arm_q.unsqueeze(0))
            # дуга как в CEM-доезде (плечо вверх), ARC_AMP=0.22
            qa[:, 0] = qa[:, 0] - 0.22 * torch.sin(np.pi * al)
            q_arm = torch.where(on_arc.unsqueeze(1), qa, q_arm)
        q_sh = (q_arm[:, self._grid_shoulder_cols]
                + (torch.rand(n, 3, device=dev) * 2 - 1) * self.cfg.shoulder_noise)
        _an = torch.where(on_arc, self.cfg.anchor_arm_noise,
                          self.cfg.arm_noise).unsqueeze(1)
        q_ctrl = (q_arm[:, self._grid_ctrl_cols]
                  + (torch.rand(n, 4, device=dev) * 2 - 1) * _an)
        open_pose = self.cfg.finger_open_frac \
            * self._closed_pose.unsqueeze(0).expand(n, -1).clone()
        q_hand = open_pose + (torch.rand(n, open_pose.shape[1], device=dev) * 2
                              - 1) * self.cfg.finger_noise
        q_hand = q_hand.clamp(self._ctrl_lo[env_ids][:, self._hand_cols0:],
                              self._ctrl_hi[env_ids][:, self._hand_cols0:])

        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_pos[:, self._shoulder_ids] = q_sh
        joint_pos[:, self._ctrl_arm_ids] = q_ctrl
        joint_pos[:, self._hand_ids] = q_hand
        self.robot.write_joint_state_to_sim(
            joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)

        # --- сброс буферов эпизода ---
        self._joint_targets[env_ids] = torch.cat([q_sh, q_ctrl, q_hand], dim=-1)
        if not hasattr(self, "_script_t"):
            self._script_t = torch.zeros(self.num_envs, device=dev)
            self._lift_curr = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
            self._script_base0 = torch.zeros(self.num_envs, device=dev)
        self._script_t[env_ids] = 0.0
        self._lift_curr[env_ids] = lift_m
        self._script_base0[env_ids] = q_sh[:, 0]
        self._phase[env_ids] = 0
        self._retract_t[env_ids] = 0.0
        self._stable_t[env_ids] = 0.0
        self._prev_obj_z[env_ids] = self._canon_item[env_ids, 2]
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
        self._prev_obj_x[env_ids] = self._canon_item[env_ids, 0]
        self._prev_obj_vel[env_ids] = 0.0
        self._spawn_x[env_ids] = self._canon_item[env_ids, 0]
        self._spawn_y[env_ids] = self._canon_item[env_ids, 1]
        self._was_lifted[env_ids] = False
        self._success[env_ids] = False
        self._dropped[env_ids] = False
        self._success_ready_t[env_ids] = 0.0
        self._lift_best[env_ids] = 0.0
        self._bad_physics[env_ids] = False
        self._tipped[env_ids] = False
        self._nbr_failed[env_ids] = False
        self._prev_action[env_ids] = 0.0
        self.actions[env_ids] = 0.0

    # ------------------------------------------------------------------
    # соседи
    # ------------------------------------------------------------------
    def _arm_shelf_force(self) -> torch.Tensor:
        """База (плечо/локоть/запястье о полку) + ладонь о полку (фильтрованная
        пара — контакт ладони с целью сюда не попадает)."""
        base = super()._arm_shelf_force()
        fm = self._palm_shelf_sensor.data.force_matrix_w
        palm = torch.nan_to_num(fm, nan=0.0).norm(dim=-1)
        palm = palm.reshape(self.num_envs, -1).sum(dim=-1)
        return base + palm

    def _shelf_contact(self) -> torch.Tensor:
        """Только колонка полки: в фикс-сцене backstop нет, и колонка 6 — это
        первый сосед; базовый max(полка, кол.6) ломал in_air (сосед «как полка»)."""
        return self._item_contact_matrix()[:, 0]

    def _finger_surface_dist(self, finger_pos: torch.Tensor) -> torch.Tensor:
        """Box-SDF в фрейме цели (габариты из манифеста): у коробки фиктивный
        цилиндр лежал на 4 см СНАРУЖИ узких стенок — approach замолкал до
        касания, а surf-обсы были нулём у поверхности."""
        n = self.num_envs
        q = self._obj_quat()
        c = self._obj_center()
        p = quat_rotate_inverse(
            q.unsqueeze(1).expand(-1, 5, -1).reshape(-1, 4),
            (finger_pos - c.unsqueeze(1)).reshape(-1, 3)).reshape(n, 5, 3)
        d = p.abs() - self._half_dims_t
        return d.clamp(min=0.0).norm(dim=-1)

    def _nbr_support(self) -> torch.Tensor:
        """Вертикальная (несущая) компонента силы соседей: гейт «в воздухе»
        должен ловить ОПОРУ на соседа, а не касание боком при выезде из ряда
        (у коробки мешающая сила горизонтальная — упор в задний ряд)."""
        f = getattr(self._item_contact_sensor.data, "force_matrix_w", None)
        if f is None:
            return torch.zeros(self.num_envs, device=self.device)
        f = torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
        f = f.view(f.shape[0], -1, 3)
        if f.shape[1] <= 6:
            return torch.zeros(self.num_envs, device=self.device)
        return f[:, 6:, 2].clamp(min=0.0).sum(dim=-1)

    def _nbr_contact_force(self):
        """(N,) суммарная сила контакта банка<->ближайшие соседи (колонки 6+)."""
        m = self._item_contact_matrix()
        if m.shape[1] <= 6:
            return torch.zeros(self.num_envs, device=self.device)
        return m[:, 6:].sum(dim=-1)

    def _nbr_state(self):
        """(pos (N,M,3) env-локально, quat (N,M,4), lin_vel (N,M,3))."""
        org = self.scene.env_origins.unsqueeze(1)
        if not self._neighbors:
            empty = org[:, :0]
            return empty, org.new_empty((self.num_envs,0,4)), empty
        pos = torch.stack([nb.data.root_pos_w for nb in self._neighbors], 1) - org
        quat = torch.stack([nb.data.root_quat_w for nb in self._neighbors], 1)
        vel = torch.stack([nb.data.root_lin_vel_w for nb in self._neighbors], 1)
        return pos, quat, vel

    def _nbr_obs_block(self, pq: torch.Tensor, hand_pos: torch.Tensor):
        """K=3 ближайших к ладони: rel_pos + dims + lin_vel (в ладони)."""
        n, dev = self.num_envs, self.device
        if not self._neighbors:
            return pq.new_zeros((n,NBR_K*NBR_FEAT))
        pos, _, vel = self._nbr_state()
        dist = (pos - hand_pos.unsqueeze(1)).norm(dim=-1)          # (N,M)
        _, idx = dist.topk(NBR_K, dim=1, largest=False)            # (N,K)
        idx3 = idx.unsqueeze(-1).expand(-1, -1, 3)
        p_sel = torch.gather(pos, 1, idx3)                          # (N,K,3)
        v_sel = torch.gather(vel, 1, idx3)
        d_sel = self._nbr_dims[idx]                                 # (N,K,3)
        pq_e = pq.unsqueeze(1).expand(-1, NBR_K, -1).reshape(-1, 4)
        rel = quat_rotate_inverse(
            pq_e, (p_sel - hand_pos.unsqueeze(1)).reshape(-1, 3)
        ).reshape(n, NBR_K, 3)
        vrel = quat_rotate_inverse(
            pq_e, v_sel.reshape(-1, 3)).reshape(n, NBR_K, 3) * 0.1
        return torch.cat([rel, d_sel, vrel], dim=-1).reshape(n, NBR_K * NBR_FEAT)

    def _nbr_violation(self):
        """(N,) bool: любой сосед наклонён > порога или сдвинут > порога."""
        pos, quat, _ = self._nbr_state()
        r33 = 1.0 - 2.0 * (quat[..., 1] ** 2 + quat[..., 2] ** 2)
        tilt = torch.acos(r33.clamp(-1.0, 1.0))                    # (N,M)
        shift = (pos[..., :2] - self._canon_nbr[:, :, :2]).norm(dim=-1)
        return ((tilt > self.cfg.nbr_tilt_max)
                | (shift > self.cfg.nbr_shift_max)).any(dim=1)

    # ------------------------------------------------------------------
    # наблюдения (чистые, 146)
    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        pq = self._palm_quat()
        pq_inv = quat_conjugate(pq)
        q = self.robot.data.joint_pos[:, self._act_ids]
        dq = self.robot.data.joint_vel[:, self._act_ids]

        hand_pos = self._hand_pos()
        hand_lin = self.robot.data.body_lin_vel_w[:, self._hand_body_id]
        hand_ang = self.robot.data.body_ang_vel_w[:, self._hand_body_id]
        obj_rel = quat_rotate_inverse(pq, self._obj_pos() - hand_pos)
        obj_vel = quat_rotate_inverse(pq, self._obj_lin_vel() - hand_lin) * 0.1
        obj_ang = quat_rotate_inverse(pq, self._obj_ang_vel() - hand_ang) * 0.1
        obj_quat_rel = quat_mul(pq_inv, self._obj_quat())
        grav = quat_rotate_inverse(
            pq, torch.tensor([0.0, 0.0, -1.0],
                             device=self.device).expand(self.num_envs, 3))

        ftip = self._finger_positions()
        ftip_rel = quat_rotate_inverse(
            pq.unsqueeze(1).expand(-1, 5, -1).reshape(-1, 4),
            (ftip - self._obj_pos().unsqueeze(1)).reshape(-1, 3),
        ).reshape(self.num_envs, 15)
        surf = self._finger_surface_dist(ftip)

        contacts = self._finger_contacts().float()
        fvecs, fmags = self._finger_force_vecs()
        fdir = quat_rotate_inverse(
            pq.unsqueeze(1).expand(-1, 5, -1).reshape(-1, 4),
            fvecs.reshape(-1, 3),
        ).reshape(self.num_envs, 15) * 0.1
        fmag = (fmags * 0.1).clamp(max=5.0)

        height = (self._obj_pos()[:, 2] - self._settle_z).unsqueeze(-1)
        nbr = self._nbr_obs_block(pq, hand_pos)

        obs = torch.cat([
            q, dq * 0.1,
            obj_rel, obj_vel, obj_quat_rel, obj_ang, grav,
            ftip_rel, surf,
            contacts, fmag, fdir,
            height, nbr, self.actions,
        ], dim=-1)

        privileged = torch.cat(([self._obj_mass.unsqueeze(-1), self._obj_friction.unsqueeze(-1)] if self.cfg.priv_phys else []) + [
            (self._obj_lin_vel() - hand_lin) * 0.1,
            (self._obj_ang_vel() - hand_ang) * 0.1,
            self._obj_tilt().unsqueeze(-1),
            surf,
        ], dim=-1)
        aux_target = torch.cat([obj_rel, fmag], dim=-1)

        clean = lambda t: torch.nan_to_num(t, nan=0.0, posinf=10.0, neginf=-10.0)
        return {"policy": clean(obs), "privileged": clean(privileged),
                "aux_target": clean(aux_target)}

    # ------------------------------------------------------------------
    # награды (чистый набор, 16 термов)
    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor):
        super()._pre_physics_step(actions)
        cfg = self.cfg
        if cfg.lift_curr_frac > 0.0 and hasattr(self, "_script_t"):
            total = cfg.lift_curr_close + cfg.lift_curr_lift
            m = self._lift_curr & (self._script_t < total)
            if m.any():
                t = self._script_t[m]
                jt = self._joint_targets[m]
                # 1) смыкание пальцев: линейно к сжатой позе
                a = (t / cfg.lift_curr_close).clamp(max=1.0).unsqueeze(1)
                open_pose = cfg.finger_open_frac * self._closed_pose.unsqueeze(0)
                jt[:, self._hand_cols0:] = open_pose * (1 - a) \
                    + self._closed_pose.unsqueeze(0) * a
                # 2) подъём: плечо (col 0) уходит вверх на lift_curr_delta
                b = ((t - cfg.lift_curr_close) / cfg.lift_curr_lift).clamp(0.0, 1.0)
                jt[:, 0] = self._script_base0[m] - cfg.lift_curr_delta * b
                self._joint_targets[m] = jt.clamp(self._ctrl_lo[m], self._ctrl_hi[m])
            self._script_t += 1.0
        if cfg.couple_fingers:
            # один мотор на палец: средняя фаланга = основная (1:1); большой:
            # средняя = 1.6*сгиб, дистальная = 2.4*сгиб (mimic из URDF Unitree)
            h0 = self._hand_cols0
            jt = self._joint_targets
            for a, b in self._couple_fingers:
                v = 0.5 * (jt[:, h0 + a] + jt[:, h0 + b])
                jt[:, h0 + a] = v
                jt[:, h0 + b] = v
            pa, pb, pc = self._couple_thumb
            v = (jt[:, h0 + pa] + jt[:, h0 + pb] / 1.6 + jt[:, h0 + pc] / 2.4) / 3.0
            jt[:, h0 + pa] = v
            jt[:, h0 + pb] = 1.6 * v
            jt[:, h0 + pc] = 2.4 * v
            self._joint_targets = jt.clamp(self._ctrl_lo, self._ctrl_hi)

    def _get_rewards(self) -> torch.Tensor:
        cfg = self.cfg
        obj = self._obj_pos()
        hand = self._hand_pos()
        obj_hand_dist = (obj - hand).norm(dim=-1)
        contacts = self._finger_contacts()
        _, _fm = self._finger_force_vecs(); self._grip_force = _fm.sum(dim=-1)      # Н, сумма по 5 кончикам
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
        valid_grasp = self._valid_grasp(contacts)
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
        strong = self._item_contact_matrix()[:, 1:6] > cfg.five_force_min
        n_strong = strong.sum(dim=-1).float()
        if cfg.require_all_five:
            need = 5.0
            if cfg.five_it1 > cfg.five_it0:
                it = self.common_step_counter / max(cfg.steps_per_iter, 1)
                fr = min(1.0, max(0.0, (it - cfg.five_it0) / (cfg.five_it1 - cfg.five_it0)))
                need = float(int(cfg.five_need_start + fr * (5 - cfg.five_need_start) + 1e-6))
            self._five_need = need
            valid_grasp = valid_grasp & (n_strong >= need)
        if getattr(self, '_record_box_gates', False):
            # The same item-filtered forces and height-filtered contacts used by the task.
            forces = self._item_contact_matrix()[:, 1:6]
            self._box_gate_sample = torch.cat((forces, contacts.float(),
                opp_thumb[:, None].float(), opp_palm[:, None].float(), valid_grasp[:, None].float()), dim=1)
        self._valid_grasp_f = valid_grasp
        lift = obj[:, 2] - self._settle_z
        tilt = self._obj_tilt()
        lin_vel = self._obj_lin_vel().norm(dim=-1)
        ang_vel = self._obj_ang_vel().norm(dim=-1)
        finger_pos = self._finger_positions()
        surf = self._finger_surface_dist(finger_pos)

        # secure-мультипликатор: пальцы + стабильность (как в базе, компактно)
        finger_mult = (n_contacts - 2.0).clamp(min=1.0, max=cfg.grip_mult_max)
        can_axis = quat_apply(
            self._obj_quat(),
            torch.tensor([0.0, 0.0, 1.0],
                         device=self.device).expand(self.num_envs, 3))
        spin = (self._obj_ang_vel() * can_axis).sum(dim=-1).abs()
        tilt_factor = 1.0 - (1.0 - cfg.tilt_min_factor) \
            * (tilt / cfg.tilt_full).clamp(max=1.0)
        stability = torch.exp(-cfg.spin_stab_scale * spin) * tilt_factor
        secure_mult = valid_grasp.float() * finger_mult * stability

        shelf_f = self._shelf_contact()
        in_air = shelf_f < cfg.shelf_contact_force
        # честный отрыв: вычитаем подъём центра основания от наклона (широкая
        # коробка «поднимала» корень на 1.7 см простым опрокидыванием)
        # плечо опрокидывания — по НАПРАВЛЕНИЮ наклона (полудиагональ завышала
        # вычет вдвое при наклоне через ребро)
        _up = quat_rotate_inverse(self._obj_quat(), torch.tensor(
            [0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3))
        _wn = _up[:, :2] / _up[:, :2].norm(dim=-1, keepdim=True).clamp(min=1e-6)
        _arm = (self._half_dims_t[0] * _wn[:, 0].abs()
                + self._half_dims_t[1] * _wn[:, 1].abs())
        lift_eff = lift - _arm * torch.sin(tilt)
        upright = tilt < cfg.upright_tilt
        free_of_nbrs = self._nbr_support() < cfg.success_nbr_force
        secure_hold = valid_grasp & in_air & (lift_eff >= cfg.lift_threshold)
        if cfg.hold_gate_free:
            # мост-гейт: удержание в контакте с соседями не оплачивается
            secure_hold = secure_hold & free_of_nbrs \
                & (lift_eff >= cfg.freehold_lift)
        self._grip_peak = torch.maximum(
            self._grip_peak,
            torch.where(secure_hold, n_contacts, torch.zeros_like(n_contacts)))
        self._was_lifted |= secure_hold

        # careful hold (упрощённый: без re-capture ориентации)
        moving = ang_vel > cfg.careful_ang_vel
        still = secure_hold & upright & ~moving
        self._hold_t = torch.where(still, self._hold_t + 1.0,
                                   torch.zeros_like(self._hold_t))
        ramp = (self._hold_t / cfg.careful_ramp).clamp(max=1.0)
        r_careful = cfg.rew_careful_hold * still.float() * ramp

        stable = (secure_hold & upright
                  & (lin_vel < cfg.stable_lin_vel)
                  & (ang_vel < cfg.stable_ang_vel))
        r_stable = cfg.rew_stable_hold * stable.float() * finger_mult * stability
        r_settle = cfg.rew_settle * secure_hold.float() \
            * torch.exp(-lin_vel / cfg.settle_vel_scale) \
            * torch.exp(-tilt / cfg.settle_tilt_scale) * finger_mult

        # качество большого пальца: контакт уже в valid_grasp, здесь — «не кулак»
        _tc = self._finger_joint_cols[0]
        if cfg.couple_fingers:
            # при сцепке средняя/дистальная фаланги ходят в 1.6/2.4 раза больше сгиба и сами по себе
            # превышают эталон CLOSED_POSE -- подгиб меряем только по моторам (поворот, сгиб)
            _tc = _tc[:2]
        _qt = self.robot.data.joint_pos[:, self._hand_ids][:, _tc]
        thumb_curl = (_qt.abs()
                      / self._closed_pose[_tc].abs().clamp(min=1e-6)).mean(dim=-1)
        thumb_ok = thumb_curl < cfg.success_thumb_curl
        # рука (плечо/локоть/запястье) не опирается на полку — держим на весу
        arm_touch = self._arm_shelf_force() > cfg.arm_shelf_force

        # SUCCESS v4.1: явный отрыв, без опоры на соседей И БЕЗ опоры руки на
        # полку, большой палец прижат (не подогнут), долгое удержание
        nbr_ok = ~self._nbr_failed
        ang_max, ticks_need = cfg.success_ang_vel_max, float(cfg.success_ready_ticks)
        if cfg.crit_it1 > cfg.crit_it0:
            it = self.common_step_counter / max(cfg.steps_per_iter, 1)
            fr = min(1.0, max(0.0, (it - cfg.crit_it0) / (cfg.crit_it1 - cfg.crit_it0)))
            ang_max = cfg.crit_ang_start + fr * (cfg.success_ang_vel_max - cfg.crit_ang_start)
            ticks_need = cfg.crit_ticks_start + fr * (cfg.success_ready_ticks - cfg.crit_ticks_start)
        extract_ready = (
            valid_grasp & in_air & nbr_ok & free_of_nbrs
            & thumb_ok & ~arm_touch
            & (lift_eff >= cfg.success_lift_lo)
            & (lift_eff <= cfg.success_lift_hi)
            & (lin_vel < cfg.success_lin_vel_max)
            & (ang_vel < ang_max)
            & (tilt < cfg.success_tilt)
        )
        extracted = obj[:, 0] < self._shelf_front_x - self._obj_R - cfg.extract_margin
        if cfg.pick_extract:
            extract_ready = extract_ready & extracted
        r_extract = cfg.rew_extract * ((self._prev_obj_x - obj[:, 0]) / 0.01).clamp(-1.0, 1.0) \
            * (secure_hold & ~extracted).float()
        self._prev_obj_x = obj[:, 0].clone()
        # строгий критерий (целевые пороги) считается всегда -- для сравнимости отчётов
        strict_ready = extract_ready & (ang_vel < cfg.success_ang_vel_max)
        if not hasattr(self, "_strict_t"):
            self._strict_t = torch.zeros(self.num_envs, device=self.device)
            self._success_strict = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._strict_t = torch.where(strict_ready, self._strict_t + 1.0, torch.zeros_like(self._strict_t))
        self._success_strict |= self._strict_t >= float(cfg.success_ready_ticks)
        # --- диагностика ворот успеха (только логи, поведение не меняет) ---
        self._gate_bool = {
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
            "extract_ready": extract_ready,
        }
        self._gate_num = {"lift_eff": lift_eff, "lift_raw": lift, "tilt": tilt}
        self._gate_diag = {("Gate/" + k): v.float().mean()
                           for k, v in self._gate_bool.items()}
        self._gate_diag["Gate/lift_eff_mean"] = lift_eff.mean()
        self._gate_diag["Gate/ang_max_sched"] = torch.tensor(float(ang_max), device=self.device)
        self._gate_diag["Gate/ticks_sched"] = torch.tensor(float(ticks_need), device=self.device)
        self._gate_diag["Gate/ang_vel_ok_strict"] = (ang_vel < cfg.success_ang_vel_max).float().mean()
        self._success_ready_t = torch.where(
            extract_ready, self._success_ready_t + 1.0,
            torch.zeros_like(self._success_ready_t))
        new_success = ((self._success_ready_t >= ticks_need) & ~self._success)
        self._success |= new_success

        dropped_now = (self._was_lifted & ~self._success
                       & ((obj_hand_dist > cfg.drop_hand_dist)
                          | (lift < -cfg.fell_below)))
        new_drop = dropped_now & ~self._dropped
        self._dropped |= dropped_now

        # --- термы ---
        surf_mean = surf.mean(dim=-1)
        new_touch = (n_contacts > 0) & ~self._touched
        self._touched |= (n_contacts > 0)
        approach_gate = (~self._grasped_ever).float()
        # платим только когда РУКА идёт к объекту, а не объект толкается к руке:
        # у толкаемого объекта lin_vel заметна, у стоящего — нулевая
        r_approach = cfg.rew_approach \
            * ((self._prev_surf - surf_mean) / 0.01).clamp(-1.0, 1.0) \
            * approach_gate * (lin_vel < 0.05).float()
        self._prev_surf = surf_mean.detach().clone()
        self._grasped_ever |= valid_grasp
        r_first = cfg.rew_first_contact * new_touch.float()

        in_budget = self._grasp_paid < cfg.grasp_reward_budget
        self._grasp_paid += ((n_contacts > 0) & in_budget).float()
        r_contact = cfg.rew_contact * n_contacts * in_budget.float()
        r_wrap = cfg.rew_wrap * contacts[:, 0].float() \
            * (n_contacts - 1.0).clamp(min=0.0) * in_budget.float()
        r_grasp = cfg.rew_valid_grasp * (valid_grasp & in_budget).float()

        # храповик по ЧЕСТНОЙ высоте: платим только за новый максимум подъёма.
        # Старый вариант (сырое dz корня) оплачивал опрокидывание назад (+2 см
        # «подъёма» при наклоне 13°) и не штрафовал падение (secure_mult=0)
        gain = ((lift_eff - self._lift_best) / 0.01).clamp(min=0.0, max=1.0)
        self._lift_best = torch.maximum(self._lift_best, lift_eff)
        r_lift = cfg.rew_lift_progress * secure_mult * gain \
            * (lift_eff < cfg.lift_band_hi).float()
        self._prev_obj_z = obj[:, 2].clone()

        # мост: плотный доход за "поднята И свободна от всех" (дефолт 0)
        fh_ok = (valid_grasp & in_air & free_of_nbrs
                 & (lift_eff >= cfg.freehold_lift)
                 & (lift_eff <= cfg.success_lift_hi)  # доход ТОЛЬКО в коридоре
                 # успеха: выше 12 см не платим — иначе тянет под потолок
                 & (tilt < cfg.success_tilt))  # только СТОЯ: лежащая в руке
                                               # коробка мостом не оплачивается
        if cfg.freehold_calm:
            fh_ok = fh_ok & (ang_vel < cfg.success_ang_vel_max)
        r_freehold = cfg.rew_freehold * fh_ok.float()
        r_success = cfg.rew_success * new_success.float()
        grip_pen = (self._grip_peak - 2.0).clamp(min=1.0, max=cfg.grip_mult_max)
        r_drop = cfg.pen_drop * new_drop.float() * grip_pen
        r_push = cfg.pen_push * ((self._phase == 0) & ~valid_grasp).float() \
            * lin_vel.clamp(max=1.0)
        r_act = cfg.pen_action_rate * (
            (self.actions - self._prev_action) ** 2).sum(dim=-1)
        r_time = torch.full_like(r_act, cfg.pen_time)
        # терминационные штрафы: флаги посчитаны в _get_dones (он зовётся раньше)
        r_tip = cfg.pen_tip * self._tipped.float()
        r_nbr = cfg.pen_nbr_fail * self._nbr_failed_new.float()

        if cfg.pen_thumb_curl != 0.0:
            r_thumb = cfg.pen_thumb_curl \
                * (thumb_curl - cfg.thumb_curl_hi).clamp(min=0.0)
        else:
            r_thumb = torch.zeros_like(r_time)
        # опора руки о полку: штраф всегда активен (держим на весу)
        r_armshelf = cfg.pen_arm_shelf * arm_touch.float()

        # бонус за полный обхват пятью пальцами (фильтрованные контакты)
        r_five = cfg.rew_all_five * (contacts.all(dim=-1) & valid_grasp).float()

        # штраф за горизонтальное волочение: в хвате объект должен идти ВВЕРХ.
        # Считаем избыток горизонтальной скорости над вертикальной.
        if cfg.pen_horiz_lift != 0.0:
            v = self._obj_lin_vel()
            v_xy = v[:, :2].norm(dim=-1)
            v_up = v[:, 2].clamp(min=0.0)
            r_horiz = cfg.pen_horiz_lift * valid_grasp.float() \
                * (v_xy - v_up).clamp(min=0.0).clamp(max=1.0)
        else:
            r_horiz = torch.zeros_like(r_armshelf)

        if cfg.pen_finger_lost != 0.0:
            r_lost = cfg.pen_finger_lost * (5.0 - n_strong) / 5.0 \
                * (self._grasped_ever & in_air).float()
        else:
            r_lost = torch.zeros_like(r_act)

        if cfg.pen_early_close != 0.0:
            qh = self.robot.data.joint_pos[:, self._hand_ids]
            closure = (qh.abs().sum(dim=-1)
                       / self._closed_pose.abs().sum().clamp(min=1e-6))
            r_early = (cfg.pen_early_close * closure.clamp(max=1.2)
                       * (obj_hand_dist > cfg.open_dist).float())
        else:
            r_early = torch.zeros_like(r_act)

        # деликатность: касания соседей объектом (после захвата), кистью и любой сдвиг соседей
        r_delic = torch.zeros_like(r_act)
        if cfg.pen_obj_nbr != 0.0 or cfg.pen_hand_nbr != 0.0 or cfg.pen_nbr_move != 0.0:
            _fo = torch.nan_to_num(self._nbr_contact_force(), nan=0.0, posinf=0.0).clamp(0.0, 5.0) * self._grasped_ever.float()
            _fh = torch.zeros_like(_fo)
            for _sn in self._hand_nbr_sensors:
                _fm = getattr(_sn.data, "force_matrix_w", None)
                if _fm is not None:
                    _fh = _fh + torch.nan_to_num(_fm, nan=0.0, posinf=0.0, neginf=0.0).norm(dim=-1).sum(dim=(1, 2))
            _fh = _fh.clamp(0.0, 5.0)
            _pos, _, _ = self._nbr_state()
            _sh = _pos.new_zeros(self.num_envs) if not self._neighbors else (_pos[..., :2] - self._canon_nbr[:, :, :2]).norm(dim=-1).max(dim=1).values
            _shc = (_sh / 0.01).clamp(0.0, 5.0)
            r_delic = cfg.pen_obj_nbr * _fo + cfg.pen_hand_nbr * _fh + cfg.pen_nbr_move * _shc
            self._delic_diag = {"Metrics/obj_nbr_force_N": _fo.mean(), "Metrics/hand_nbr_force_N": _fh.mean(),
                                "Metrics/nbr_shift_cm": (_sh * 100).mean(), "Reward/delicate": r_delic.mean()}
        terms = (r_approach, r_first, r_contact, r_wrap, r_grasp, r_lift,
                 r_stable, r_settle, r_careful, r_freehold, r_success,
                 r_drop, r_push, r_act, r_time, r_tip, r_nbr, r_early, r_thumb,
                 r_armshelf, r_five, r_horiz, r_lost, r_extract, r_delic)
        bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for t in terms:
            bad = bad | torch.isnan(t) | torch.isinf(t)
        for t in (obj, hand, surf, lift, tilt):
            if t.ndim > 1:
                bad = bad | torch.isnan(t).any(dim=-1) | torch.isinf(t).any(dim=-1)
            else:
                bad = bad | torch.isnan(t) | torch.isinf(t)
        self._bad_physics = bad
        clip = float(cfg.reward_term_clip)
        fin = lambda t: torch.nan_to_num(
            t, nan=0.0, posinf=0.0, neginf=0.0).clamp(-clip, clip)
        reward = sum(fin(t) for t in terms)
        reward = torch.where(bad, torch.zeros_like(reward), reward)
        if cfg.pen_grip_over > 0.0:
            _over = ((self._grip_force - cfg.grip_max_N) / cfg.grip_max_N).clamp(min=0.0)
            r_grip = -cfg.pen_grip_over * _over
            reward = reward + r_grip
        else:
            r_grip = torch.zeros_like(reward)
        self.extras["bad_physics"] = bad
        self.extras["nan_truncate_lookback"] = int(cfg.nan_truncate_lookback)

        self.extras["log"] = {
            "Reward/approach": fin(r_approach).mean(),
            "Reward/early_close": fin(r_early).mean(),
            "Reward/all_five": fin(r_five).mean(),
            "Reward/finger_lost": fin(r_lost).mean(),
            "Reward/extract": fin(r_extract).mean(),
            "Metrics/extracted_frac": extracted.float().mean(),
            "Metrics/five_strong_frac": strong.all(dim=-1).float().mean(),
            "Metrics/n_strong": n_strong.mean(),
            "Gate/five_need": torch.tensor(float(getattr(self, "_five_need", 5.0))),
            "Reward/horiz_lift": fin(r_horiz).mean(),
            "Reward/first_contact": fin(r_first).mean(),
            "Reward/contact": fin(r_contact).mean(),
            "Reward/wrap": fin(r_wrap).mean(),
            "Reward/valid_grasp": fin(r_grasp).mean(),
            "Reward/lift_progress": fin(r_lift).mean(),
            "Reward/stable_hold": fin(r_stable).mean(),
            "Reward/settle": fin(r_settle).mean(),
            "Reward/careful_hold": fin(r_careful).mean(),
            "Reward/freehold": fin(r_freehold).mean(),
            "Reward/success": fin(r_success).mean(),
            "Reward/drop_pen": fin(r_drop).mean(),
            "Reward/push_pen": fin(r_push).mean(),
            "Reward/tip_pen": fin(r_tip).mean(),
            "Reward/nbr_pen": fin(r_nbr).mean(),
            "Metrics/num_contacts": n_contacts.mean(),
            "Metrics/thumb_ok_frac": thumb_ok.float().mean(),
            "Metrics/opposition_frac": opposition.float().mean(),
            "Metrics/arm_touch_frac": arm_touch.float().mean(),
            "Metrics/valid_grasp_frac": valid_grasp.float().mean(),
            "Metrics/all_five_frac": contacts.all(dim=-1).float().mean(),
            "Metrics/in_air_frac": in_air.float().mean(),
            "Metrics/secure_hold_frac": secure_hold.float().mean(),
            "Metrics/careful_hold_frac": still.float().mean(),
            "Metrics/lift_height_m": lift.clamp(min=0.0).mean(),
            "Metrics/obj_tilt_rad": tilt.mean(),
            "Metrics/tipped_frac": self._tipped.float().mean(),
            "Metrics/free_of_nbrs_frac": free_of_nbrs.float().mean(),
            "Metrics/ready_ticks": self._success_ready_t.mean(),
            "Metrics/nbr_failed_frac": self._nbr_failed.float().mean(),
            "Metrics/touched_frac": self._touched.float().mean(),
            "Metrics/bad_physics_frac": bad.float().mean(),
            "Metrics/grip_force_N": (self._grip_force * valid_grasp.float()).sum() / valid_grasp.float().sum().clamp(min=1.0),
            "Reward/grip_pen": r_grip.mean(),
            "Metrics/obj_mass_mean": self._obj_mass.mean(),
            "Metrics/obj_friction_mean": self._obj_friction.mean(),
        }
        self.extras["log"].update(getattr(self, "_gate_diag", {}))
        self.extras["log"].update(getattr(self, "_delic_diag", {}))
        if self._ep_outcomes:
            arr = np.array(self._ep_outcomes, dtype=np.float32)
            self.extras["log"]["Metrics/success_rate"] = float(arr[:, 0].mean())
            self.extras["log"]["Metrics/drop_rate"] = float(arr[:, 1].mean())
            self.extras["log"]["Metrics/lifted_rate"] = float(arr[:, 2].mean())
            if arr.shape[1] > 3:
                self.extras["log"]["Metrics/success_rate_strict"] = float(arr[:, 3].mean())
        return reward

    # ------------------------------------------------------------------
    # terminations
    # ------------------------------------------------------------------
    def _get_dones(self):
        obj = self._obj_pos()
        obj_hand_dist = (obj - self._hand_pos()).norm(dim=-1)
        lift = obj[:, 2] - self._settle_z
        dropped = self._was_lifted & (
            (obj_hand_dist > self.cfg.drop_hand_dist)
            | (lift < -self.cfg.fell_below))
        fell_off = lift < -self.cfg.fell_below
        # те же фильтрованные контакты, что в наградах: иначе «лопата» под дном
        # блокирует терминацию по опрокидыванию
        self._tipped = ((self._obj_tilt() > self.cfg.tip_terminate_tilt)
                        & ~getattr(self, "_valid_grasp_f",
                                   self._valid_grasp(self._finger_contacts())))
        nbr_bad = self._nbr_violation()
        self._nbr_failed_new = nbr_bad & ~self._nbr_failed
        self._nbr_failed |= nbr_bad

        bad = getattr(self, "_bad_physics", None)
        if bad is None:
            bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        bad = bad | torch.isnan(obj).any(dim=-1) | torch.isinf(obj).any(dim=-1)

        terminated = (self._success | dropped | fell_off
                      | self._tipped | self._nbr_failed_new)
        truncated = (self.episode_length_buf >= self.max_episode_length - 1) | bad
        return terminated, truncated
