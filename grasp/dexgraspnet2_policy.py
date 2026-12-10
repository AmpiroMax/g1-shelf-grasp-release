"""DexGraspNet2 integration (Isaac Lab side).

Pipeline:
  1. Sample a point cloud of the target shelf zone straight from the USD
     stage (item meshes + the shelf board plane) — a privileged-information
     stand-in for a depth camera, which keeps the first integration free of
     camera/rendering dependencies.
  2. Convert it into the DexGraspNet2 scene convention: z-up, supporting
     surface at z=0 (their model is trained on tabletop scenes).
  3. Send it to dexgraspnet2_server.py, which runs in the dedicated
     `dexgrasp` conda env and returns scored wrist poses + LEAP joint angles.
  4. Retarget the best wrist pose to the Inspire hand: fixed rotation offset
     LEAP palm frame -> Inspire wrist frame; finger closing stays with the
     scripted policy (LEAP->Inspire joint retargeting is future work).
"""
from __future__ import annotations

import grasp_paths as _GP  # noqa: E402
import json
import os
import subprocess
import tempfile

import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(THIS_DIR, "dexgraspnet2_server.py")
CONDA_ENV = os.environ.get("DEXGRASPNET2_CONDA_ENV", "dexgrasp")

# Rough LEAP->Inspire wrist retarget: rotation applied to the predicted palm
# frame to get the Inspire wrist orientation, and a positional backoff along
# the palm approach axis (the two palms have different origins/sizes).
# Calibrated empirically; see notes in README of g1_shelf_grasp.
LEAP_TO_INSPIRE_ROT = np.eye(3)
LEAP_TO_INSPIRE_POS = np.array([0.0, 0.0, -0.06])  # in the palm frame

# DexGraspNet2 emits LEAP joints in RobotModel DFS order:
# thumb [j12,j13,j14,j15], index [j1,j0,j2,j3],
# outer [j9,j8,j10,j11], middle [j5,j4,j6,j7].
# Inspire has two flexion joints on each long finger and an extra pinky, so
# the LEAP pose is retargeted through one closure value per finger.
_INSPIRE_CLOSED = np.array([
    1.0, 0.9, 0.8, 0.7,  # thumb (Inspire needs more opposition than LEAP)
    1.6, 1.4,            # index
    1.6, 1.4,            # middle
    1.6, 1.4,            # ring
    1.6, 1.4,            # pinky
], dtype=np.float32)


def leap_joints_to_inspire(joints) -> np.ndarray:
    """Retarget a 16-DoF LEAP grasp shape to the 12-DoF Inspire hand.

    This preserves the network's per-finger closure pattern instead of
    replacing it with the old scripted all-fingers-close pose.
    """
    q = np.asarray(joints, dtype=np.float32)
    if q.shape != (16,):
        raise ValueError(f"expected 16 LEAP joints, got {q.shape}")

    def long_alpha(block):
        # DFS block is [MCP flex, MCP spread, PIP flex, DIP flex].
        return float(np.clip(
            (max(q[block], 0.0)
             + max(q[block + 2], 0.0)
             + max(q[block + 3], 0.0)) / 1.5,
            0.25, 1.0))

    thumb = float(np.clip(
        (max(q[0], 0.0) + max(q[2], 0.0) + max(q[3], 0.0)) / 2.4,
        0.35, 1.0))
    index = long_alpha(4)
    outer = long_alpha(8)
    middle = long_alpha(12)
    # LEAP has three long fingers; duplicate its outer-finger closure for the
    # Inspire ring/pinky pair.
    alpha = np.array([
        thumb, thumb, thumb, thumb,
        index, index,
        middle, middle,
        outer, outer,
        outer, outer,
    ], dtype=np.float32)
    return alpha * _INSPIRE_CLOSED


# ---------------------------------------------------------------------------
# point cloud from the USD stage
# ---------------------------------------------------------------------------
def _sample_mesh_prims(prim, n_points: int, rng) -> np.ndarray:
    """Area-weighted surface sampling of all UsdGeom.Mesh prims under `prim`,
    in world coordinates."""
    from pxr import Usd, UsdGeom

    points_out = []
    tris_all = []
    verts_all = []
    offset = 0
    # TraverseInstanceProxies: RoboBenchMart product USDs are instanceable, so
    # a default traversal never reaches their Mesh prims.
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(p)
        xform = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())
        verts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        verts = verts @ np.array(xform)[:3, :3] + np.array(xform)[3, :3]
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        # fan-triangulate polygons
        tris = []
        c = 0
        for n in counts:
            for k in range(1, n - 1):
                tris.append([idx[c], idx[c + k], idx[c + k + 1]])
            c += n
        tris_all.append(np.array(tris) + offset)
        verts_all.append(verts)
        offset += len(verts)
    if not verts_all:
        return np.zeros((0, 3))
    verts = np.concatenate(verts_all)
    tris = np.concatenate(tris_all)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    probs = areas / areas.sum()
    choice = rng.choice(len(tris), size=n_points, p=probs)
    u, v = rng.random((2, n_points))
    swap = u + v > 1
    u[swap], v[swap] = 1 - u[swap], 1 - v[swap]
    pts = (a[choice] + u[:, None] * (b[choice] - a[choice])
           + v[:, None] * (c[choice] - a[choice]))
    return pts


def build_shelf_cloud(env, target_item, board_top_z: float,
                      crop_half_xy: float = 0.12,
                      n_points: int = 40000, seed: int = 0):
    """Point cloud of the target-shelf zone in the DexGraspNet2 convention.

    Returns (cloud (N,3) float32, origin_w (3,)): points are expressed in a
    local frame centered under the target object at the board surface, so
    predicted grasp poses map back to world via `p_w = p_local + origin_w`.
    """
    rng = np.random.default_rng(seed)
    obj_pos = target_item.data.root_pos_w[0].cpu().numpy()
    origin_w = np.array([obj_pos[0], obj_pos[1], board_top_z])

    stage = env.sim.stage
    item_points = []
    # Only the TARGET item goes into the cloud (plus the board plane): with
    # neighbouring products included, the network consistently put all its
    # grasps on the more graspable neighbour (e.g. the mustard bottle) and
    # zero on the requested can.
    target_path = target_item.cfg.prim_path
    for name, item in env.scene.rigid_objects.items():
        if item.cfg.prim_path != target_path:
            continue
        pos = item.data.root_pos_w[0].cpu().numpy()
        # cfg.prim_path is a regex ("/World/envs/env_.*/item_x"); build the
        # concrete env_0 path from the asset name instead.
        prim = stage.GetPrimAtPath(f"/World/envs/env_0/{name}")
        pts = _sample_mesh_prims(prim, n_points // 4, rng)
        if len(pts) == 0:
            continue
        # The USD xform holds the SPAWN pose while physics has moved on;
        # translate the sampled points by the root displacement (items are
        # assumed not to have rotated — they stand still until touched).
        from pxr import Usd, UsdGeom
        xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()))
        pts = pts + (pos - xf[3, :3])
        item_points.append(pts)

    # synthetic board plane ("table" for the model)
    n_plane = n_points - sum(len(p) for p in item_points)
    plane = np.stack([
        rng.uniform(origin_w[0] - crop_half_xy, origin_w[0] + crop_half_xy,
                    n_plane),
        rng.uniform(origin_w[1] - crop_half_xy, origin_w[1] + crop_half_xy,
                    n_plane),
        np.full(n_plane, board_top_z),
    ], axis=1)

    print(f"[dgn2] cloud: {len(item_points)} items, "
          f"{[len(p) for p in item_points]} pts each, plane={n_plane}")
    cloud_w = np.concatenate(item_points + [plane]) if item_points else plane
    # crop and move to the local frame
    m = (np.abs(cloud_w[:, 0] - origin_w[0]) < crop_half_xy) \
        & (np.abs(cloud_w[:, 1] - origin_w[1]) < crop_half_xy) \
        & (cloud_w[:, 2] > board_top_z - 0.01) \
        & (cloud_w[:, 2] < board_top_z + 0.35)
    cloud = (cloud_w[m] - origin_w).astype(np.float32)
    return cloud, origin_w


# ---------------------------------------------------------------------------
# bridge client
# ---------------------------------------------------------------------------
class DexGraspNet2Planner:
    """Launches the inference server in the `dexgrasp` conda env and requests
    grasp poses for point clouds."""

    def __init__(self):
        self._proc = subprocess.Popen(
            ["conda", "run", "--no-capture-output", "-n", CONDA_ENV,
             "python", "-u", SERVER],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        line = self._proc.stdout.readline().strip()
        while line and line != "READY":
            line = self._proc.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError("dexgraspnet2 server failed to start")

    def plan(self, cloud: np.ndarray, k: int = 32,
             seed: int = 0) -> list[dict]:
        with tempfile.TemporaryDirectory() as td:
            pc_path = os.path.join(td, "cloud.npy")
            out_path = os.path.join(td, "grasps.json")
            np.save(pc_path, cloud)
            np.save("/tmp/last_cloud.npy", cloud)  # debug dump
            self._proc.stdin.write(json.dumps(
                {"pc": pc_path, "out": out_path, "k": k,
                 "seed": seed}) + "\n")
            self._proc.stdin.flush()
            resp = self._proc.stdout.readline().strip()
            if not resp.startswith("OK"):
                raise RuntimeError(f"dexgraspnet2 inference failed: {resp}")
            with open(out_path) as f:
                return _GP.jload(f)

    def close(self):
        try:
            self._proc.stdin.write("EXIT\n")
            self._proc.stdin.flush()
            self._proc.wait(timeout=10)
        except Exception:
            self._proc.kill()


def grasp_to_inspire_wrist(grasp: dict, origin_w: np.ndarray):
    """Map a predicted LEAP palm pose (local cloud frame) to an Inspire wrist
    target: (pos_w (3,), rot_w (3,3))."""
    rot = np.array(grasp["rot"])
    trans = np.array(grasp["trans"]) + origin_w
    rot_i = rot @ LEAP_TO_INSPIRE_ROT
    pos_i = trans + rot @ LEAP_TO_INSPIRE_POS
    return pos_i, rot_i
