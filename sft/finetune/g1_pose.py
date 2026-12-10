"""Позы G1 для конвейеров дообучения: FK точки инструмента, системы отсчёта WLA, численная IK руки (numpy + scipy).

Точка инструмента = *_wrist_yaw_link + смещение из vla/wbt_tool_frames.json (как WBT gripper_base и ee_*_pelvis
контракта). FK -- vla/groot_g1_kin.py (цепочка таз -> талия -> рука из URDF g1_29dof_rev_1_0).

Системы отсчёта поз для WLA (frame):
  "world"   -- мировая система сцены (ee_*_world контракта; так работает zero-shot сервер wla_contract_server.py);
  "heading" -- «одометрия» эпизода: начало на полу под тазом, ось x -- курс таза (только рыскание), как стартовая
               система WBT (state_base_pose в начале эпизода = (0, 0, высота таза)). Не зависит от случайного
               поворота/сдвига робота в сцене. Поза таза для системы: proprio pelvis_start_* если есть
               (подвижная база), иначе текущая (наша sim -- база закреплена, это одно и то же).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_VLA = Path(__file__).resolve().parents[1]
if str(_VLA) not in sys.path:
    sys.path.insert(0, str(_VLA))
import groot_g1_kin as K  # noqa: E402

_TF = json.loads((_VLA / "wbt_tool_frames.json").read_text())
TOOL_OFF = {s: np.asarray(_TF[s]["offset_m"], np.float64) for s in ("left", "right")}
TOOL_ROT = {s: Rotation.from_quat(np.roll(np.asarray(_TF[s]["quat_wxyz"], np.float64), -1)).as_matrix()
            for s in ("left", "right")}

# пределы суставов руки G1 (URDF g1_29dof_rev_1_0), порядок K.ARM
ARM_LIMITS = {
    "left": np.array([[-3.0892, 2.6704], [-1.5882, 2.2515], [-2.618, 2.618], [-1.0472, 2.0944],
                      [-1.9722, 1.9722], [-1.6144, 1.6144], [-1.6144, 1.6144]]),
    "right": np.array([[-3.0892, 2.6704], [-2.2515, 1.5882], [-2.618, 2.618], [-1.0472, 2.0944],
                       [-1.9722, 1.9722], [-1.6144, 1.6144], [-1.6144, 1.6144]]),
}


# ------------------------------------------------------------------------------------------------ кватернионы
def quat_wxyz_to_R(q):
    q = np.asarray(q, np.float64)
    return Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(q.shape[:-1] + (3, 3))


def R_to_quat_wxyz(R):
    R = np.asarray(R, np.float64)
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
    return q.reshape(R.shape[:-2] + (4,))


def R_to_quat_xyzw(R):
    R = np.asarray(R, np.float64)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(R.shape[:-2] + (4,))


def R_to_rpy(R):
    """WLA/WBT xyz_rpy: R = Rz(yaw) Ry(pitch) Rx(roll) = scipy from_euler("xyz")."""
    R = np.asarray(R, np.float64)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_euler("xyz").reshape(R.shape[:-2] + (3,))


def rot6d_to_R(r6):
    """WLA rot6d (первые два СТОЛБЦА) -> R (Грам-Шмидт)."""
    r6 = np.asarray(r6, np.float64)
    a, b = r6[..., :3], r6[..., 3:6]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - np.sum(a * b, -1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)


def nlerp_rows(q, src_idx):
    """Интерполяция кватернионов [T, 4] по дробным индексам (знак соседних выравнивается)."""
    q = np.asarray(q, np.float64).copy()
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    i0 = np.clip(np.floor(src_idx).astype(np.int64), 0, len(q) - 1)
    i1 = np.clip(i0 + 1, 0, len(q) - 1)
    w = (src_idx - i0)[:, None]
    out = (1 - w) * q[i0] + w * q[i1]
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


# ------------------------------------------------------------------------------------------------ FK / системы
def fk_tool_pelvis(side, arm_q, waist_q):
    """Суставы руки [..., 7] + талии [..., 3] -> (xyz [..., 3], R [..., 3, 3]) точки инструмента в системе таза."""
    T = K.wrist_pose_pelvis(side, arm_q, waist_q)
    R = T[..., :3, :3]
    return T[..., :3, 3] + R @ TOOL_OFF[side], R @ TOOL_ROT[side]


def heading_frame(pelvis_pos, pelvis_quat_wxyz):
    """Система «курс таза на полу»: (начало [..., 3], R [..., 3, 3])."""
    Rp = quat_wxyz_to_R(pelvis_quat_wxyz)
    yaw = np.arctan2(Rp[..., 1, 0], Rp[..., 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.zeros(yaw.shape + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1.0
    o = np.asarray(pelvis_pos, np.float64).copy()
    o[..., 2] = 0.0
    return o, R


def frame_of(kind, pelvis_pos, pelvis_quat_wxyz):
    if kind == "world":
        shp = np.asarray(pelvis_pos).shape[:-1]
        return np.zeros(shp + (3,)), np.broadcast_to(np.eye(3), shp + (3, 3)).copy()
    if kind == "heading":
        return heading_frame(pelvis_pos, pelvis_quat_wxyz)
    raise ValueError(kind)


def pelvis_to_frame(p, R, pelvis_pos, pelvis_quat_wxyz, frame_o, frame_R):
    """Поза в системе таза -> в системе frame (всё батчами по первой оси или скаляры)."""
    Rp = quat_wxyz_to_R(pelvis_quat_wxyz)
    pw = np.asarray(pelvis_pos, np.float64) + np.einsum("...ij,...j->...i", Rp, p)
    Rw = Rp @ R
    FRt = np.swapaxes(frame_R, -1, -2)
    return np.einsum("...ij,...j->...i", FRt, pw - frame_o), FRt @ Rw


def frame_to_pelvis(p, R, pelvis_pos, pelvis_quat_wxyz, frame_o, frame_R):
    pw = frame_o + np.einsum("...ij,...j->...i", frame_R, p)
    Rw = frame_R @ R
    Rp = quat_wxyz_to_R(pelvis_quat_wxyz)
    Rpt = np.swapaxes(Rp, -1, -2)
    return np.einsum("...ij,...j->...i", Rpt, pw - np.asarray(pelvis_pos, np.float64)), Rpt @ Rw


# ------------------------------------------------------------------------------------------------ IK
def _err(p, R, pt, Rt):
    """[..., 6]: ошибка позиции (цель - текущее) и ориентации 0.5 * sum_i r_i x rt_i (~ вектор поворота при малых)."""
    eo = 0.5 * (np.cross(R[..., :, 0], Rt[..., :, 0]) + np.cross(R[..., :, 1], Rt[..., :, 1])
                + np.cross(R[..., :, 2], Rt[..., :, 2]))
    return np.concatenate([pt - p, eo], -1)


def ik_tool(side, targets_p, targets_R, q0, waist_q, iters=40, damping=0.03, rot_w=0.3, step_max=0.2, tol=2e-4):
    """Численная DLS-IK по точке инструмента в системе таза; цепочка целей (чанк) с тёплым стартом.

    targets_p [N, 3], targets_R [N, 3, 3], q0 [7] -> q [N, 7], остаток позиции [N] (м)."""
    lim = ARM_LIMITS[side]
    q = np.clip(np.asarray(q0, np.float64), lim[:, 0], lim[:, 1])
    waist_q = np.asarray(waist_q, np.float64)
    W = np.array([1, 1, 1, rot_w, rot_w, rot_w])
    eps = 1e-5
    I7 = np.eye(7) * eps
    out, res = [], []
    for pt, Rt in zip(np.asarray(targets_p, np.float64), np.asarray(targets_R, np.float64)):
        for _ in range(iters):
            Q = np.concatenate([q[None], q[None] + I7], 0)                  # текущее + 7 возмущений одним батчем
            pp, RR = fk_tool_pelvis(side, Q, np.broadcast_to(waist_q, (8, 3)))
            E = _err(pp, RR, pt[None], Rt[None])                              # [8, 6]
            e = E[0]
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 5 * tol:
                break
            J = ((E[0][None] - E[1:]) / eps).T * W[:, None]                   # d(поза)/dq, [6, 7]
            ew = e * W
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), ew)
            n = np.abs(dq).max()
            if n > step_max:
                dq *= step_max / n
            q = np.clip(q + dq, lim[:, 0], lim[:, 1])
        p, _ = fk_tool_pelvis(side, q, waist_q)
        out.append(q.copy())
        res.append(float(np.linalg.norm(pt - p)))
    return np.asarray(out), np.asarray(res)
