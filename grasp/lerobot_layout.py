"""Раскладка state/action G1 + Inspire для датасетов LeRobot (SmolVLA, pi0.5, GR00T) -- чистый numpy.

Один модуль используют три процесса в разных окружениях:
  * tools/record_lerobot.py (robobench, NumPy 1) -- пишет сырые эпизоды и собирает запрос по контракту;
  * tools/raw_to_lerobot.py (vla, NumPy 2) -- собирает из сырых эпизодов LeRobotDataset;
  * vla/smolvla_server.py (vla) -- собирает state из proprio контракта и раскладывает чанк действий.
Поэтому порядок измерений задаётся только здесь.

Действие (13): абсолютные цели 7 суставов правой руки (рад, порядок robot_cfg.RIGHT_ARM_JOINT_NAMES)
+ раскрытость правой кисти fig6d (0..1, 1 = открыто, порядок WBT). Это ровно ключи контракта
``right_arm_q`` и ``fig6d_right``: исполняется без IK, совпадает с тем, чем управляет RL-учитель
(19 целей среды при couple_fingers=1 имеют 6 степеней свободы кисти, перевод 12 -> fig6d без потерь),
и с 6-D кистью Unitree WBT/Dex-датасетов, на которых предобучены GR00T и pi0.5-дообучения G1.

State (22): текущие суставы правой руки 7 + fig6d правой кисти 6 + точка инструмента правой руки
в системе таза: xyz 3 + rot6d 6 (первые два столбца матрицы поворота, как в WLA).
"""

from __future__ import annotations

import numpy as np

try:  # vla/ как пакет или как каталог в sys.path
    from .unifolm_bridge import fig6d_to_inspire12, inspire12_to_fig6d, quat_wxyz_to_rotmat, rotmat_to_6d
except ImportError:  # pragma: no cover
    from unifolm_bridge import fig6d_to_inspire12, inspire12_to_fig6d, quat_wxyz_to_rotmat, rotmat_to_6d


RIGHT_ARM_JOINT_NAMES = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
FIG6D_NAMES = ["thumb_occlusion", "thumb_lateral", "index", "middle", "ring", "little"]

# 29 суставов G1 в порядке URDF (g1_29dof_rev_1_0): ноги, талия, левая рука, правая рука
G1_BODY_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
] + RIGHT_ARM_JOINT_NAMES
RIGHT_ARM_IN_BODY = slice(22, 29)

STATE_NAMES = ([f"q.{n}" for n in RIGHT_ARM_JOINT_NAMES]
               + [f"fig6d_right.{n}" for n in FIG6D_NAMES]
               + [f"ee_right_pelvis.{a}" for a in ("x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21")])
ACTION_NAMES = ([f"target_q.{n}" for n in RIGHT_ARM_JOINT_NAMES]
                + [f"target_fig6d_right.{n}" for n in FIG6D_NAMES])
STATE_DIM = len(STATE_NAMES)    # 22
ACTION_DIM = len(ACTION_NAMES)  # 13
ARM = slice(0, 7)
HAND = slice(7, 13)

# роли камер контракта -> ключи LeRobot
CAMERA_ROLES = ("head", "wrist_left", "wrist_right")
CAMERA_KEYS = {role: f"observation.images.{role}" for role in CAMERA_ROLES}
# smolvla_base обучалась на camera1..camera3; порядок «общий вид, наручная рабочей руки, вторая наручная»
SMOLVLA_RENAME = {CAMERA_KEYS["head"]: "observation.images.camera1",
                  CAMERA_KEYS["wrist_right"]: "observation.images.camera2",
                  CAMERA_KEYS["wrist_left"]: "observation.images.camera3"}


def pose_to_xyz_rot6d(pose_xyz_wxyz) -> np.ndarray:
    """[..., 7] (xyz + quat wxyz) -> [..., 9] (xyz + rot6d)."""
    pose = np.asarray(pose_xyz_wxyz, np.float32)
    rot6d = rotmat_to_6d(quat_wxyz_to_rotmat(pose[..., 3:7]))
    return np.concatenate((pose[..., :3], rot6d), axis=-1).astype(np.float32)


def state_from_arrays(right_arm_q, fig6d_right, ee_right_pelvis) -> np.ndarray:
    """[..., 7], [..., 6], [..., 7 = xyz + quat wxyz] -> [..., 22]."""
    arm = np.asarray(right_arm_q, np.float32)
    fig = np.asarray(fig6d_right, np.float32)
    ee = pose_to_xyz_rot6d(ee_right_pelvis)
    return np.concatenate((arm, fig, ee), axis=-1).astype(np.float32)


def state_from_proprio(proprio: dict) -> np.ndarray:
    """Proprio запроса контракта -> state (22,)."""
    body_q = np.asarray(proprio["body_q"], np.float32)
    names = list(proprio.get("body_joint_names") or G1_BODY_JOINT_NAMES)
    arm = body_q[[names.index(n) for n in RIGHT_ARM_JOINT_NAMES]]
    if "fig6d_right" in proprio:
        fig = np.asarray(proprio["fig6d_right"], np.float32)
    else:
        fig = inspire12_to_fig6d(np.asarray(proprio["hand_q_right"], np.float32))
    return state_from_arrays(arm, fig, proprio["ee_right_pelvis"])


def action_from_targets19(targets19) -> np.ndarray:
    """Цели среды [..., 19] (3 плеча + 4 локоть/запястье = порядок RIGHT_ARM_JOINT_NAMES, затем 12 Inspire)
    -> действие [..., 13]."""
    t = np.asarray(targets19, np.float32)
    return np.concatenate((t[..., :7], inspire12_to_fig6d(t[..., 7:19])), axis=-1).astype(np.float32)


def targets19_from_action(action13) -> np.ndarray:
    a = np.asarray(action13, np.float32)
    return np.concatenate((a[..., :7], fig6d_to_inspire12(a[..., 7:13])), axis=-1).astype(np.float32)


def chunk_from_actions(actions) -> dict:
    """[T, 13] -> ключи чанка контракта (Python-списки, без ndarray)."""
    a = np.asarray(actions, np.float32).reshape(-1, ACTION_DIM)
    return {"right_arm_q": a[:, ARM].astype(float).tolist(),
            "fig6d_right": np.clip(a[:, HAND], 0.0, 1.0).astype(float).tolist()}
