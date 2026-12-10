"""Export the requested USD dependency closure from an authorized RoboBenchMart checkout."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile


CATALOG = {
    "fixtures.shelf_metal": "assets_usd/shelf_metal/shelf_metal.usd",
    "products_hierarchy.food.drinks.cocaColaCan": "assets_usd/preprocessed/cocaColaCan/cocaColaCan.usd",
    "products_hierarchy.food.CANNED.TunaCan": "assets_usd/preprocessed/tuna_can/tuna_can.usd",
    "products_hierarchy.food.BEER.DuffBeerCan": "assets_usd/preprocessed/duff_can_rotated/duff_can_rotated.usd",
}
BUILTIN_MDL = {"gltf/pbr.mdl", "OmniPBR.mdl", "OmniGlass.mdl"}


def manifest_assets(paths):
    for path in paths:
        scene = json.loads(path.read_text())
        for obj in [scene["target"], *scene["neighbors"]]:
            authored = obj["usd"]
            suffix = authored.partition("/assets_usd/")[2]
            asset = PurePosixPath("assets_usd", suffix)
            if not suffix or ".." in asset.parts or len(asset.parts) < 3:
                raise ValueError(f"Expected a relative RoboBenchMart USD path in {path}: {authored}")
            yield Path(asset)


def closure(source, entrypoints):
    from pxr import Sdf, UsdUtils

    files = set()
    errors = {}
    for relative in sorted(entrypoints):
        root = source / relative
        if not root.is_file():
            raise FileNotFoundError(root)
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(root)))
        broken = sorted(set(unresolved) - BUILTIN_MDL)
        if broken:
            errors[str(relative)] = broken
        dependencies = [root, *(Path(layer.realPath) for layer in layers), *(Path(asset) for asset in assets)]
        for path in dependencies:
            if not path.is_relative_to(source) or not path.is_file():
                raise ValueError(f"Dependency outside the asset checkout or absent: {path}")
            files.add(path.relative_to(source))
    if errors:
        raise ValueError(json.dumps({"unresolved_usd_dependencies": errors}, indent=2))
    return files


def export(source, output, manifests=None):
    if output.exists():
        raise FileExistsError(output)
    expected = json.loads(Path(__file__).with_name("robobench-manifest.json").read_text())
    if manifests:
        entrypoints = set(manifest_assets(manifests)) | {Path(path) for path in CATALOG.values()}
        files = closure(source, entrypoints)
    else:
        files = set(map(Path, expected))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        hashes = {}
        for relative in sorted(files):
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target)
            with target.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if not manifests and digest != expected[str(relative)]:
                raise ValueError(f"RoboBenchMart asset differs from the release: {relative}")
            hashes[str(relative)] = digest
        if manifests and closure(bundle, entrypoints) != files:
            raise RuntimeError("The materialized bundle resolves a different USD dependency graph")
        (bundle / "catalog.json").write_text(json.dumps(CATALOG, indent=2) + "\n")
        (bundle / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
        bundle.rename(output)
    print(f"Verified {len(files)} exported files in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append",
                        help="Resolve a custom scene with OpenUSD; default: copy the verified release assets.")
    args = parser.parse_args()
    export(args.source.resolve(), args.output.resolve(), args.manifest)
