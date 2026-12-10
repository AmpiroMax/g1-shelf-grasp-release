"""Pluggable hand-grasp policies for phase 2 (grasp).

Interface: HandGraspPolicy.reset() / .step(obs) -> hand joint targets tensor
of shape (num_envs, len(RIGHT_HAND_JOINT_NAMES)), in the joint order defined
by robot_cfg.RIGHT_HAND_JOINT_NAMES.

The `obs` dict provides at least:
    "finger_contacts": dict finger_name -> BoolTensor (num_envs,)
    "hand_joint_pos":  Tensor (num_envs, num_hand_joints) current positions
    "dt":              float, control step in seconds

Future learned policies for the Inspire hand can be added to POLICIES without
touching the entrypoint.
"""

import torch

from robot_cfg import RIGHT_HAND_FINGERS, RIGHT_HAND_JOINT_NAMES

# Closed-hand joint targets (rad) for a power grasp around a can-sized object.
# Inspire finger joints flex in the positive direction; thumb yaw brings the
# thumb in opposition first. Start values, tune after visual runs.
CLOSED_POSE = {
    "R_thumb_proximal_yaw_joint": 0.7,
    "R_thumb_proximal_pitch_joint": 0.6,
    "R_thumb_intermediate_joint": 0.5,
    "R_thumb_distal_joint": 0.4,
    "R_index_proximal_joint": 1.6,
    "R_index_intermediate_joint": 1.4,
    "R_middle_proximal_joint": 1.6,
    "R_middle_intermediate_joint": 1.4,
    "R_ring_proximal_joint": 1.6,
    "R_ring_intermediate_joint": 1.4,
    "R_pinky_proximal_joint": 1.6,
    "R_pinky_intermediate_joint": 1.4,
}

OPEN_POSE = {name: 0.0 for name in RIGHT_HAND_JOINT_NAMES}

_JOINT_IDX = {name: i for i, name in enumerate(RIGHT_HAND_JOINT_NAMES)}
_FINGER_JOINT_IDS = {
    finger: torch.tensor([_JOINT_IDX[j] for j in joints], dtype=torch.long)
    for finger, joints in RIGHT_HAND_FINGERS.items()
}


def open_hand_targets(num_envs: int, device) -> torch.Tensor:
    return torch.zeros(num_envs, len(RIGHT_HAND_JOINT_NAMES), device=device)


def closed_targets(num_envs: int, device) -> torch.Tensor:
    """Fully closed pose (max squeeze) - used to lock the grip during the
    lift/retreat once the grasp is established."""
    return precurl_targets(num_envs, device, frac=1.0, thumb_frac=1.0)


def precurl_targets(num_envs: int, device, frac: float = 0.50,
                    thumb_frac: float = 0.0) -> torch.Tensor:
    """Half-closed "C" pre-shape: long fingers curled to `frac` of the closed
    pose (thumb separately) so an object sliding in from the front enters the
    grasp pocket instead of being batted away by straight fingers."""
    t = torch.zeros(num_envs, len(RIGHT_HAND_JOINT_NAMES), device=device)
    for finger, joints in RIGHT_HAND_FINGERS.items():
        f = thumb_frac if finger == "thumb" else frac
        for j in joints:
            t[:, _JOINT_IDX[j]] = f * CLOSED_POSE[j]
    return t


class HandGraspPolicy:
    """Base class / interface."""

    def __init__(self, num_envs: int, device):
        self.num_envs = num_envs
        self.device = device

    def reset(self):
        pass

    def step(self, obs: dict) -> torch.Tensor:
        raise NotImplementedError


class ScriptedClosePolicy(HandGraspPolicy):
    """Deterministic adaptive close.

    Linearly ramps each finger from open to CLOSED_POSE over `close_time_s`.
    A finger whose contact sensor fires is frozen slightly past its current
    ramp value (keeps pressing gently instead of crushing / stalling).
    Thumb starts closing after `thumb_delay_s` so long fingers wrap first.
    """

    def __init__(self, num_envs: int, device,
                 close_time_s: float = 1.5,
                 thumb_delay_s: float = 0.4,
                 contact_overshoot: float = 0.80,
                 initial_alpha: float = 0.0):
        super().__init__(num_envs, device)
        self.initial_alpha = initial_alpha
        self.close_time_s = close_time_s
        self.thumb_delay_s = thumb_delay_s
        self.contact_overshoot = contact_overshoot
        n_j = len(RIGHT_HAND_JOINT_NAMES)
        self._closed = torch.tensor(
            [CLOSED_POSE[j] for j in RIGHT_HAND_JOINT_NAMES], device=device)
        self._alpha = torch.zeros(num_envs, len(RIGHT_HAND_FINGERS), device=device)
        self._frozen_alpha = torch.full(
            (num_envs, len(RIGHT_HAND_FINGERS)), float("nan"), device=device)
        self._finger_names = list(RIGHT_HAND_FINGERS.keys())
        self._t = 0.0
        self._targets = torch.zeros(num_envs, n_j, device=device)

    def reset(self):
        self._alpha.fill_(self.initial_alpha)
        # thumb starts fully open (it opposes later)
        if "thumb" in self._finger_names:
            self._alpha[:, self._finger_names.index("thumb")] = 0.0
        self._frozen_alpha.fill_(float("nan"))
        self._t = 0.0
        self._targets.zero_()

    def step(self, obs: dict) -> torch.Tensor:
        dt = float(obs.get("dt", 0.02))
        self._t += dt
        rate = dt / self.close_time_s
        contacts = obs.get("finger_contacts", {})

        for f_idx, finger in enumerate(self._finger_names):
            if finger == "thumb" and self._t < self.thumb_delay_s:
                continue
            contact = contacts.get(finger)
            if contact is not None:
                contact = contact.to(self.device).bool()
                newly = contact & torch.isnan(self._frozen_alpha[:, f_idx])
                if newly.any():
                    # Freeze slightly beyond the current ramp for grip pressure.
                    self._frozen_alpha[newly, f_idx] = torch.clamp(
                        self._alpha[newly, f_idx] + self.contact_overshoot,
                        max=1.0)
            self._alpha[:, f_idx] = torch.clamp(
                self._alpha[:, f_idx] + rate, max=1.0)
            frozen = ~torch.isnan(self._frozen_alpha[:, f_idx])
            if frozen.any():
                self._alpha[frozen, f_idx] = self._frozen_alpha[frozen, f_idx]

            joint_ids = _FINGER_JOINT_IDS[finger].to(self.device)
            self._targets[:, joint_ids] = (
                self._alpha[:, f_idx: f_idx + 1] * self._closed[joint_ids])
        return self._targets


POLICIES = {
    "scripted": ScriptedClosePolicy,
}


def make_policy(name: str, num_envs: int, device, **kwargs) -> HandGraspPolicy:
    if name not in POLICIES:
        raise ValueError(f"Unknown hand policy '{name}'. Available: {list(POLICIES)}")
    return POLICIES[name](num_envs, device, **kwargs)
