"""Shelf scene: one RoboBenchMart metal shelf in front of a fixed-base G1.

The shelf_metal unit (1.55 x 0.55 m footprint, 2.0 m tall) has boards at
z ~= 0.15 / 0.55 / 0.95 / 1.35 / 1.75. Three of them are within the arm's
workspace and are used as the three selectable "shelves" (bottom/middle/top),
each stocked identically with three items placed to the robot's left, center
and right. USD paths are resolved via RoboBenchMart's own asset catalog
(load_assets_lib) — no repo files are modified.

Coordinate convention: robot base at origin facing +X; its left is +Y.
"""

import grasp_paths as _GP  # noqa: E402
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

ROBOBENCHMART_ROOT = Path(str(_GP.RBM_ROOT))
ASSETS_YAML = ROBOBENCHMART_ROOT / "conf" / "assets" / "assets_preprocessed_usd.yaml"

# --- scene geometry (calibrated via probe_reach.py) ---
# Items must land well inside the G1 arm workspace (~0.55 m from the
# shoulder): with 0.55 here items sit at x~0.41, i.e. ~0.45 m from the
# shoulder. The shelf front face is then 0.275 m from the robot base.
SHELF_DISTANCE = 0.55      # x: robot base -> shelf center plane
SHELF_YAW_DEG = 90.0       # long side of the shelf faces the robot

# Selectable shelf levels: item drop heights a few cm above each board
# (items settle onto the board during warmup steps).
SHELVES = {
    "bottom": 0.62,   # board top ~0.55
    "middle": 1.02,   # board top ~0.95
    "top": 1.42,      # board top ~1.35
}

# Identical stock on every shelf level:
#   object key -> (catalog name, lateral offset dy on the board).
# dy spreads items to the robot's left (+Y) / center / right (-Y).
OBJECTS = {
    "tuna_can": ("products_hierarchy.food.CANNED.TunaCan", -0.22),
    "cola_can": ("products_hierarchy.food.drinks.cocaColaCan", 0.0),
    "duff_can": ("products_hierarchy.food.BEER.DuffBeerCan", +0.22),
    # Scalable Real2Sim (IROS 2025) asset: real mustard bottle with
    # robot-identified mass/CoM/inertia baked into the USD. Placed between
    # the cola and duff cans.
    "mustard": ("usd:" + str(Path(__file__).resolve().parent.parent
                              / "assets" / "real2sim" / "small_mustard_usd"
                              / "small_mustard.usd"), +0.11),
}

# Items sit this far back from the shelf center toward the robot. 0.14 puts
# them ~0.14 m behind the board's front edge (board half-depth is 0.275) —
# safely ON the board instead of teetering at its edge.
ITEM_SETBACK = 0.26

SHELF_ASSET_KEY = "fixtures.shelf_metal"

_assets_lib_cache = None


def get_assets_lib():
    global _assets_lib_cache
    if _assets_lib_cache is None:
        detached_catalog = ROBOBENCHMART_ROOT / "catalog.json"
        if detached_catalog.is_file():
            assets = json.loads(detached_catalog.read_text())
            _assets_lib_cache = {
                name: SimpleNamespace(asset_file_path=str(ROBOBENCHMART_ROOT / path))
                for name, path in assets.items()
            }
            return _assets_lib_cache
        from dsynth_isaac.core.assets.asset import load_assets_lib
        from dsynth_isaac.core.scene_gen.utils import flatten_dict

        conf = OmegaConf.load(ASSETS_YAML)
        # Resolve ${assets_dir_path} interpolation standalone (outside hydra),
        # with an absolute path so cwd does not matter.
        conf.assets_dir_path = str(ROBOBENCHMART_ROOT / "assets_usd")
        wrapped = OmegaConf.create({"assets": conf})
        _assets_lib_cache = flatten_dict(load_assets_lib(wrapped.assets), sep=".")
    return _assets_lib_cache


def resolve_item_spawn(catalog_key: str):
    """Return (usd_path, mass_props) for an OBJECTS catalog key.

    Keys prefixed with "usd:" point directly to a USD file (e.g. Real2Sim
    assets) whose mass/CoM/inertia are already baked in via UsdPhysics.MassAPI,
    so no mass override is applied. Other keys go through the RoboBenchMart
    catalog and get the default 0.20 kg mass.
    """
    if catalog_key.startswith("usd:"):
        return catalog_key[len("usd:"):], None
    lib = get_assets_lib()
    return lib[catalog_key].asset_file_path, sim_utils.MassPropertiesCfg(mass=0.20)


def yaw_quat(yaw_deg: float):
    half = np.deg2rad(yaw_deg) / 2.0
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


def object_prim_name(shelf: str, obj: str) -> str:
    return f"item_{shelf}_{obj}"


def item_nominal_pos(shelf: str, obj: str):
    """Nominal (pre-settling) item position in the env frame."""
    dy = OBJECTS[obj][1]
    return (SHELF_DISTANCE - ITEM_SETBACK, dy, SHELVES[shelf])


def add_shelf_bench_to_scene(scene_cfg, shelf_distance: float = SHELF_DISTANCE):
    """Attach the shelf and 3 levels x 3 items to an InteractiveSceneCfg.

    Mirrors the dynamic-setattr pattern of RoboBenchMart's scene_loader.
    """
    lib = get_assets_lib()
    shelf_usd = lib[SHELF_ASSET_KEY].asset_file_path

    scene_cfg.shelf = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/shelf",
        spawn=sim_utils.UsdFileCfg(
            usd_path=shelf_usd,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(shelf_distance, 0.0, 0.0), rot=yaw_quat(SHELF_YAW_DEG)),
    )

    for shelf_name, z in SHELVES.items():
        for obj_name, (catalog_key, dy) in OBJECTS.items():
            item_usd, mass_props = resolve_item_spawn(catalog_key)
            if not Path(item_usd).exists():
                print(f"[scene_builder] WARNING: skipping '{obj_name}' — "
                      f"USD not found: {item_usd}")
                continue
            prim = object_prim_name(shelf_name, obj_name)
            setattr(scene_cfg, prim, RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/" + prim,
                spawn=sim_utils.UsdFileCfg(
                    usd_path=item_usd,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    mass_props=mass_props,
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(shelf_distance - ITEM_SETBACK, dy, z),
                    rot=(1.0, 0.0, 0.0, 0.0)),
            ))
    return scene_cfg


def add_single_shelf_object_to_scene(
        scene_cfg, shelf: str = "middle", obj: str = "cola_can",
        shelf_distance: float = SHELF_DISTANCE, item_setback: float = 0.20):
    """Add one RoboBenchMart shelf and one target product.

    This intentionally small scene is used for the first DexGraspNet2
    validation: no neighbouring products can be hit by the arm or preferred
    by the grasp network. With the default geometry the target center is
    x=0.35, leaving about 4 cm between the whole can and the shelf's front
    edge after accounting for its radius.
    """
    lib = get_assets_lib()
    shelf_usd = lib[SHELF_ASSET_KEY].asset_file_path
    scene_cfg.shelf = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/shelf",
        spawn=sim_utils.UsdFileCfg(
            usd_path=shelf_usd,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(shelf_distance, 0.0, 0.0),
            rot=yaw_quat(SHELF_YAW_DEG)),
    )

    catalog_key, dy = OBJECTS[obj]
    item_usd, mass_props = resolve_item_spawn(catalog_key)
    prim = object_prim_name(shelf, obj)
    item_x = shelf_distance - item_setback
    setattr(scene_cfg, prim, RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + prim,
        spawn=sim_utils.UsdFileCfg(
            usd_path=item_usd,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=mass_props,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(item_x, dy, SHELVES[shelf]),
            rot=(1.0, 0.0, 0.0, 0.0)),
    ))

    # Static backstop just behind the target (a thin kinematic wall on the far
    # +X side). At 90% arm reach the fingers cannot travel past a free-standing
    # can to cage it without sweeping it off the shelf; the backstop pins the
    # can so a front approach can press and wrap it instead of shoving it away.
    scene_cfg.backstop = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/backstop",
        spawn=sim_utils.CuboidCfg(
            size=(0.02, 0.24, 0.22),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.4, 0.4, 0.45)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(item_x + 0.055, dy, SHELVES[shelf] + 0.10),
            rot=(1.0, 0.0, 0.0, 0.0)),
    )
    return scene_cfg
