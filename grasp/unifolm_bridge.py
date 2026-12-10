"""Pure-numpy mapping between G1+Inspire and UnifoLM-WLA unified tensors.

UnifoLM-WLA uses a 60-D state and a 54-D action.  Inspire hands have 12
actuated joints in this benchmark but WBT data stores six closure values per
hand.  Keeping these conversions independent of IsaacLab makes them testable
on a laptop and prevents silent joint-order mistakes in GPU validation jobs.
"""

from __future__ import annotations

import numpy as np


ACTION_DIM = 54
STATE_DIM = 60


def jacobian_indices(body_id: int, joint_ids: list[int], fixed_base: bool):
    """PhysX Jacobian row/columns for the controlled end-effector."""
    if fixed_base:
        if body_id < 1:
            raise ValueError("A fixed-root body has no Jacobian row")
        return body_id - 1, list(joint_ids)
    return body_id, [i + 6 for i in joint_ids]


def execute_target_steps(action_factory, step, repeats: int):
    """Execute one Cartesian/joint target through a delta-action environment.

    ``action_factory`` converts the target to the environment's delta action.
    It must use the latest integrated joint targets on every simulator step.
    """
    for _ in range(repeats):
        yield step(action_factory())

# Official unified layouts (docs/robot_action_state_processing_en.md).
ACTION = {
    "left_ee": slice(0, 6),
    "left_gripper": slice(6, 7),
    "left_fig6d": slice(7, 13),
    "right_ee": slice(13, 19),
    "right_gripper": slice(19, 20),
    "right_fig6d": slice(20, 26),
    "waist": slice(26, 29),
    "torso": slice(29, 32),
    "base_vx_vy": slice(32, 34),
    "base_vw": slice(34, 35),
    "base_pose": slice(35, 41),
    "height": slice(41, 42),
    "left_leg": slice(42, 48),
    "right_leg": slice(48, 54),
}
STATE = {
    "left_ee": slice(0, 9),
    "left_gripper": slice(9, 10),
    "left_fig6d": slice(10, 16),
    "right_ee": slice(16, 25),
    "right_gripper": slice(25, 26),
    "right_fig6d": slice(26, 32),
    "waist": slice(32, 35),
    "torso": slice(35, 38),
    "base_velocity": slice(38, 41),
    "base_rotation": slice(41, 47),
    "height": slice(47, 48),
    "left_leg": slice(48, 54),
    "right_leg": slice(54, 60),
}


def inspire12_to_fig6d(q: np.ndarray) -> np.ndarray:
    """Map Inspire [thumb4,index2,middle2,ring2,pinky2] to WBT fig6d.

    WBT order is [thumb_occlusion, thumb_lateral, index, middle, ring, little].
    The hardware/vendor convention is OPENNESS: 0 closed, 1 open, not closure.
    Read primary motor angles, as the official Inspire DDS publisher does.
    """
    q = np.asarray(q, dtype=np.float32)
    if q.shape[-1] != 12:
        raise ValueError(f"Expected 12 Inspire joints, got {q.shape}")
    out = np.stack((
        1.0 - q[..., 1] / 0.5,
        (1.3 - q[..., 0]) / 1.4,
        1.0 - q[..., 4] / 1.7,
        1.0 - q[..., 6] / 1.7,
        1.0 - q[..., 8] / 1.7,
        1.0 - q[..., 10] / 1.7,
    ), axis=-1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def fig6d_to_inspire12(fig: np.ndarray) -> np.ndarray:
    """Vendor Inspire openness -> primary motor targets plus URDF coupling.

    Mirrors unitree_sim_isaaclab@e30c25b/dds/inspire_dds.py: main fingers
    [0,1.7], thumb flex [0,0.5], thumb lateral [-0.1,1.3]. Distal targets
    follow the 1.6/2.4 mimic ratios, not additional closure normalization.
    """
    fig = np.clip(np.asarray(fig, dtype=np.float32), 0.0, 1.0)
    if fig.shape[-1] != 6:
        raise ValueError(f"Expected six WBT fingers, got {fig.shape}")
    p = (1.0 - fig[..., 0]) * 0.5
    lat = (1.0 - fig[..., 1]) * 1.4 - 0.1
    vals = [lat, p, 1.6 * p, 2.4 * p]
    for i in range(2, 6):
        flex = (1.0 - fig[..., i]) * 1.7
        vals.extend((flex, flex))
    return np.stack(vals, axis=-1).astype(np.float32)


def rotmat_to_6d(matrix: np.ndarray) -> np.ndarray:
    """First two rotation-matrix columns, in the convention used by WLA."""
    m = np.asarray(matrix, dtype=np.float32)
    return np.concatenate((m[..., :, 0], m[..., :, 1]), axis=-1)


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), axis=-1).reshape(q.shape[:-1] + (3, 3)).astype(np.float32)


def rotvec_to_quat_wxyz(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.where(angle > 1e-7, np.sin(half) / np.maximum(angle, 1e-8),
                     0.5 - angle * angle / 48.0)
    return np.concatenate((np.cos(half), v * scale), axis=-1).astype(np.float32)


def quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(np.asarray(a), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), axis=-1).astype(np.float32)


def compose_relative_ee(anchor_pos: np.ndarray, anchor_quat: np.ndarray,
                        rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compose UnifoLM relative xyz+rotvec actions onto an EE anchor."""
    rel = np.asarray(rel, dtype=np.float32)
    rot = quat_wxyz_to_rotmat(anchor_quat)
    pos = np.asarray(anchor_pos, dtype=np.float32) + rel[..., :3] @ rot.T
    quat = quat_mul_wxyz(np.broadcast_to(anchor_quat, rel.shape[:-1] + (4,)),
                         rotvec_to_quat_wxyz(rel[..., 3:6]))
    quat /= np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)
    return pos.astype(np.float32), quat.astype(np.float32)


def compose_pose_wxyz(position, quaternion, local_position, local_quaternion):
    """Rigid frame composition; accepts a batch of absolute target poses."""
    rotation = quat_wxyz_to_rotmat(quaternion)
    result_position = np.asarray(position) + np.einsum('...ij,...j->...i', rotation, local_position)
    result_quaternion = quat_mul_wxyz(quaternion, local_quaternion)
    result_quaternion /= np.maximum(np.linalg.norm(result_quaternion,axis=-1,keepdims=True),1e-8)
    return result_position.astype(np.float32), result_quaternion.astype(np.float32)


def relative_pose_wxyz(parent_position, parent_quaternion, child_position, child_quaternion):
    """Express a child pose in a parent frame (world -> local extrinsics)."""
    inverse_quaternion = np.asarray(parent_quaternion,dtype=np.float32).copy()
    inverse_quaternion[...,1:] *= -1
    inverse_rotation = quat_wxyz_to_rotmat(inverse_quaternion)
    position = np.einsum('...ij,...j->...i',inverse_rotation,
                         np.asarray(child_position)-np.asarray(parent_position))
    quaternion = quat_mul_wxyz(inverse_quaternion,child_quaternion)
    return position.astype(np.float32), quaternion.astype(np.float32)


def action_mask(whole_body: bool) -> np.ndarray:
    """Advertise only targets consumed by the current joint-PD adapter.

    The adapter has no base-velocity/SE(3)/height controller. Those slots must
    remain unavailable, rather than ask WLA for commands and silently drop them.
    This mask does not claim to implement the native WBT balance controller.
    """
    mask = np.zeros(ACTION_DIM, dtype=bool)
    mask[ACTION["right_ee"]] = True
    mask[ACTION["right_fig6d"]] = True
    if whole_body:
        for key in ("waist", "left_leg", "right_leg"):
            mask[ACTION[key]] = True
    return mask


def native_action_mask() -> np.ndarray:
    """Mask the WBT data was trained with (configs/unitree.yaml, unitree_fullbody_base):
    both arms, both Inspire hands (fig6d), waist, base command, base pose, legs --
    everything except the 1-D grippers and the torso slot (49 of 54 dims).
    Open-loop check on real G1_WBT_Inspire frames: this mask + 336x448 images reproduce
    the recorded right-EE chunk to 1-2 cm; partial masks are out of distribution."""
    mask = np.ones(ACTION_DIM, dtype=bool)
    for key in ("left_gripper", "right_gripper", "torso"):
        mask[ACTION[key]] = False
    return mask


def legs_to_interleaved(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """[L6,R6] -> env order Lpitch,Rpitch,Lroll,Rroll,..."""
    left, right = np.asarray(left), np.asarray(right)
    return np.stack((left[..., 0], right[..., 0], left[..., 1], right[..., 1],
                     left[..., 2], right[..., 2], left[..., 3], right[..., 3],
                     left[..., 4], right[..., 4], left[..., 5], right[..., 5]), axis=-1)


def interleaved_to_legs(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(q)
    return q[..., 0:12:2], q[..., 1:12:2]
