"""Read the material coefficients actually installed on the native evaluation scene."""


def extrema(values):
    return [float(values.min()), float(values.max())]


def scene_physics(env):
    actors = [("robot", env.robot), ("shelf", env.scene["shelf"]), ("target", env.item)]
    actors.extend((f"neighbor_{i}", obj) for i, obj in enumerate(env._neighbors))
    readings = {}
    for name, obj in actors:
        view = obj.root_physx_view
        materials = view.get_material_properties()
        item = {
            "environments": int(view.count),
            "static_friction": extrema(materials[..., 0]),
            "dynamic_friction": extrema(materials[..., 1]),
        }
        if name == "target" or name.startswith("neighbor_"):
            item["mass_kg"] = extrema(view.get_masses().reshape(view.count, -1).sum(dim=1))
        readings[name] = item
    return readings
