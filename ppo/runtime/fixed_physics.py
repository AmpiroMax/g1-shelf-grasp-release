"""Install and verify shelf material and product masses in all instantiated environments."""
import json
import os
from pathlib import Path
import torch


def apply(env):
    cfg = env.cfg
    physics = cfg._manifest["physics"]
    mass = float(physics["target_mass"])
    friction = float(cfg.friction_override)
    assert mass == .2 and friction == physics["target_friction"] == physics["shelf_friction"] == 3.
    assert cfg.dr_mass_hi == cfg.dr_fric_hi == 0
    devices = [("target", env.item), *((f"neighbor_{i}", obj) for i, obj in enumerate(env._neighbors))]
    summary = {}
    for label, obj in devices + [("robot", env.robot), ("shelf", env.scene["shelf"])]:
        view = obj.root_physx_view
        assert view.count == env.num_envs
        ids = torch.arange(view.count)
        mats = view.get_material_properties()
        mats[..., :2] = friction
        view.set_material_properties(mats, ids)
        read = view.get_material_properties()[..., :2]
        if not torch.allclose(read, torch.full_like(read, friction), atol=1e-5, rtol=0):
            raise RuntimeError(f"{label} friction readback: {read.amin()} .. {read.amax()}")
        row = dict(count=int(view.count), friction_min=float(read.amin()), friction_max=float(read.amax()))
        if label not in ("robot", "shelf"):
            masses = view.get_masses().reshape(view.count, -1)
            assert masses.shape[1] == 1
            masses.fill_(mass)
            view.set_masses(masses, ids)
            total = view.get_masses().reshape(view.count, -1).sum(dim=1)
            if not torch.allclose(total, torch.full_like(total, mass), atol=1e-5, rtol=0):
                raise RuntimeError(f"{label} mass readback: {total.amin()} .. {total.amax()}")
            row.update(mass_min=float(total.min()), mass_max=float(total.max()))
        summary[label] = row
    if not env.device.startswith("cuda"):
        raise RuntimeError(f"Expected CUDA physics, got {env.device}")
    path = Path(os.environ["PHYSICS_RECEIPT"])
    path.write_text(json.dumps(summary, indent=2))
    print(f"[verified physics] {len(devices)} products x {env.num_envs} environments, {mass} kg, mu={friction}", flush=True)
