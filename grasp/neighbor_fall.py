"""Recognize a fallen shelf neighbor from settled poses and product dimensions (SI, wxyz)."""
import math
import torch


def vertical_axes(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), dim=-1)


def bounds(pos, axes, dims, round_body):
    center = pos[..., 2] + .5 * dims[..., 2] * axes[..., 2]
    # The asset origin is at the center of the base. Use an elliptical cross
    # section for bottles and cans so arbitrary yaw does not inflate the radius.
    span = axes.abs() * dims
    radial = torch.where(round_body, torch.linalg.vector_norm(span[..., :2], dim=-1),
                         span[..., 0] + span[..., 1])
    half = .5 * (radial + span[..., 2])
    return center-half, center+half


class NeighborFalls:
    def __init__(self, canonical, dims, prefixes):
        self.dims = dims
        self.round = torch.tensor([any(k in p.lower() for k in ('colacan', 'betaniamilk'))
                                   for p in prefixes], device=dims.device, dtype=torch.bool)
        axes = vertical_axes(canonical[..., 3:])
        self.shelf, _ = bounds(canonical[..., :3], axes, dims, self.round)
        self.face = torch.zeros_like(self.shelf, dtype=torch.long)
        self.side_ticks = torch.zeros_like(self.face)
        self.below_ticks = torch.zeros_like(self.face)

    def reset(self, ids):
        self.face[ids] = 0
        self.side_ticks[ids] = 0
        self.below_ticks[ids] = 0

    def step(self, pos, quat):
        axes = vertical_axes(quat)
        lower, upper = bounds(pos, axes, self.dims, self.round)
        x, y, z = axes.unbind(-1)
        level = math.cos(math.radians(15))
        # Distinguish opposite faces. A cylinder has a continuous side surface.
        face = torch.zeros_like(self.face)
        for label, normal in enumerate((x, -x, y, -y), 1):
            face = torch.where(normal >= level, label, face)
        face = torch.where(self.round, (z.abs() <= math.sin(math.radians(15))).long(), face)
        face = torch.where(-z >= level, 5, face)
        side = (face != 0) & ((lower-self.shelf).abs() <= .015)
        self.side_ticks = torch.where(side, torch.where(face == self.face, self.side_ticks+1, 1), 0)
        self.face = face
        self.below_ticks = torch.where(upper < self.shelf-.01, self.below_ticks+1, 0)
        return (self.side_ticks >= 5).any(-1), (self.below_ticks >= 2).any(-1)
