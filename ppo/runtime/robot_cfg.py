"""Robot configuration for the G1 + Inspire hand shelf-grasp benchmark.

Thin wrapper around unitree_sim_isaaclab's G1RobotPresets. Both source repos
(RoboBenchMart-Isaac-Private and unitree_sim_isaaclab) are installed into the
`isaac` conda env via .pth files and are NOT modified.

IMPORTANT import notes (why the stub below exists):
  * unitree_sim_isaaclab/tasks/__init__.py eagerly walks and imports EVERY
    pre-built task package just to gym.register() them. Some of those tasks
    (dex1 wholebody) need `pink`/pinocchio, which requires numpy>=2 and
    conflicts with isaaclab's numpy<2 pin. We only need the config-only
    submodule tasks.common_config, so we stub the parent package to skip
    the eager walk (no source files are touched).
  * robots/unitree.py resolves USD paths via the PROJECT_ROOT env var
    (set by their sim_main.py normally); we set it here before importing.
"""

import grasp_paths as _GP  # noqa: E402
import os
import sys
import types

UNITREE_SIM_ROOT = str(_GP.UNITREE_SIM_ROOT)
ROBOBENCHMART_ROOT = str(_GP.RBM_ROOT)

# robots/unitree.py builds usd_path from PROJECT_ROOT at import time.
os.environ.setdefault("PROJECT_ROOT", UNITREE_SIM_ROOT)

if "tasks" not in sys.modules:
    _tasks_stub = types.ModuleType("tasks")
    _tasks_stub.__path__ = [os.path.join(UNITREE_SIM_ROOT, "tasks")]
    sys.modules["tasks"] = _tasks_stub

from tasks.common_config import G1RobotPresets  # noqa: E402

# ---------------------------------------------------------------------------
# Joint groups (right arm does the reaching, right Inspire hand grasps).
# ---------------------------------------------------------------------------
RIGHT_ARM_JOINT_NAMES = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Order matters: policies emit targets in this exact order.
RIGHT_HAND_JOINT_NAMES = [
    "R_thumb_proximal_yaw_joint",
    "R_thumb_proximal_pitch_joint",
    "R_thumb_intermediate_joint",
    "R_thumb_distal_joint",
    "R_index_proximal_joint",
    "R_index_intermediate_joint",
    "R_middle_proximal_joint",
    "R_middle_intermediate_joint",
    "R_ring_proximal_joint",
    "R_ring_intermediate_joint",
    "R_pinky_proximal_joint",
    "R_pinky_intermediate_joint",
]

# Finger -> joints mapping used by the scripted grasp policy for per-finger
# contact freezing.
RIGHT_HAND_FINGERS = {
    "thumb": [
        "R_thumb_proximal_yaw_joint",
        "R_thumb_proximal_pitch_joint",
        "R_thumb_intermediate_joint",
        "R_thumb_distal_joint",
    ],
    "index": ["R_index_proximal_joint", "R_index_intermediate_joint"],
    "middle": ["R_middle_proximal_joint", "R_middle_intermediate_joint"],
    "ring": ["R_ring_proximal_joint", "R_ring_intermediate_joint"],
    "pinky": ["R_pinky_proximal_joint", "R_pinky_intermediate_joint"],
}

# Hand base body used as IK end-effector frame (verified via probe_bodies.py
# against the actual fixed-base USD; differs from the raw URDF naming).
HAND_BASE_BODY_NAME = "right_hand_base_link"

# Distal finger bodies used for contact sensing / distance checks. The USD has
# no dedicated force-sensor links, so the distal phalanx bodies are used.
RIGHT_FINGERTIP_BODIES = {
    "thumb": "R_thumb_distal",
    "index": "R_index_intermediate",
    "middle": "R_middle_intermediate",
    "ring": "R_ring_intermediate",
    "pinky": "R_pinky_intermediate",
}


def make_g1_inspire_cfg(prim_path: str = "{ENV_REGEX_NS}/Robot",
                        init_pos=(0.0, 0.0, 0.76),
                        init_rot=(1.0, 0.0, 0.0, 0.0),
                        right_arm_q=None):
    """Fixed-base G1 with Inspire hands facing +X (toward the shelves)."""
    cfg = G1RobotPresets.g1_29dof_inspire_base_fix(init_pos=init_pos, init_rot=init_rot)
    cfg = cfg.replace(prim_path=prim_path)
    if right_arm_q is not None:
        if len(right_arm_q) != len(RIGHT_ARM_JOINT_NAMES):
            raise ValueError("right_arm_q must contain seven joint positions")
        cfg.init_state.joint_pos.update(dict(zip(
            RIGHT_ARM_JOINT_NAMES, map(float, right_arm_q))))
        # The benchmark starts with the palm open.
        cfg.init_state.joint_pos.update({
            joint_name: 0.0 for joint_name in RIGHT_HAND_JOINT_NAMES
        })
    # The preset ships with self-collisions OFF, letting the arm sweep through
    # the torso. Enable them: the base stays welded (fixed-base preset), so
    # the robot reacts to contact forces through its actuated joints but
    # cannot fall over.
    # NOTE on self-collisions: the G1 USD ships with overlapping collision
    # meshes on adjacent links (upper arm/torso, finger phalanges), which is
    # why every vendor preset disables articulation self-collisions. Turning
    # them on makes PhysX resolve those permanent interpenetrations: the arm
    # jams mid-air and the fingertip contact sensors read false positives
    # from the hand touching itself (verified experimentally). We therefore
    # keep them off and instead guarantee torso clearance by trajectory
    # design in the controller. Robot<->shelf and robot<->item collisions
    # are between different bodies and are always active.
    # The preset's arm gains (kp=25/50/40, kd=2) are tuned for their DDS
    # teleop loop and sag badly under gravity, which stalls small
    # differential-IK increments. Stiffen the arms for position tracking.
    # At full forward extension the arm droops ~8 cm under gravity even at
    # kp=2500 because the preset's low effort limit saturates the holding
    # torque. Raise both the gains and the effort ceiling so the wrist tracks
    # the calibrated grasp pose instead of undershooting it.
    cfg.actuators["arms"].effort_limit = 800.0
    cfg.actuators["arms"].stiffness = {
        ".*_shoulder_.*_joint": 6000.0,
        ".*_elbow_joint": 6000.0,
        ".*_wrist_.*_joint": 2000.0,
    }
    cfg.actuators["arms"].damping = {
        ".*_shoulder_.*_joint": 200.0,
        ".*_elbow_joint": 200.0,
        ".*_wrist_.*_joint": 80.0,
    }
    # The preset locks the waist with kp=kd=10000 and zero velocity limit,
    # making the torso an unmovable wall. Soften it so the body visibly
    # reacts to arm/contact forces (compliant PD around upright), while the
    # welded pelvis of the fixed-base preset guarantees it cannot fall.
    cfg.actuators["waist"].velocity_limit = None
    cfg.actuators["waist"].effort_limit = 500.0
    cfg.actuators["waist"].stiffness = {
        "waist_yaw_joint": 400.0,
        "waist_roll_joint": 400.0,
        "waist_pitch_joint": 400.0,
    }
    cfg.actuators["waist"].damping = {
        "waist_yaw_joint": 40.0,
        "waist_roll_joint": 40.0,
        "waist_pitch_joint": 40.0,
    }
    return cfg
