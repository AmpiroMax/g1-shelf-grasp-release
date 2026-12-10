"""Verify and extract the published SFT corpus from hydrated shards or Git LFS."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from package_release import LAYOUTS, PRODUCTS, digest, group_files


ROOT = Path(__file__).resolve().parent
VIEWS = {name: {name} for name in LAYOUTS} | {"crowded_single": {"crowded", "single"}, "mix": LAYOUTS}
POINTER = re.compile(r"version https://git-lfs\.github\.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n")


def shard_paths(dataset, selected):
    local_media = None
    for name, metadata in selected.items():
        path = dataset / "shards" / name
        if path.stat().st_size != metadata["bytes"] and path.stat().st_size < 1024:
            match = POINTER.fullmatch(path.read_text(encoding="ascii"))
            if not match or (match[1], int(match[2])) != (metadata["sha256"], metadata["bytes"]):
                raise ValueError(f"Git LFS pointer differs from the release index: {path}")
            if local_media is None:
                lfs_env = subprocess.check_output(["git", "lfs", "env"], cwd=dataset, text=True)
                local_media = Path(next(line.partition("=")[2] for line in lfs_env.splitlines()
                                        if line.startswith("LocalMediaDir=")))
            sha = metadata["sha256"]
            path = local_media / sha[:2] / sha[2:4] / sha
            if not path.is_file():
                raise FileNotFoundError(f"Fetch the LFS object first: git lfs fetch --include='dataset/shards/{name}'")
        if path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Unexpected archive size: {name}")
        yield name, path


def verify_members(path, members, staging):
    seen = set()
    with tarfile.open(path, mode="r:") as archive:
        for member in archive:
            name = member.name
            if name in seen or name not in members or not member.isreg():
                raise ValueError(f"Unexpected archive member: {name}")
            seen.add(name)
            sha = hashlib.sha256()
            destination = staging / Path(name).name if staging else None
            with archive.extractfile(member) as source, (
                destination.open("xb") if destination else nullcontext()
            ) as output:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    sha.update(block)
                    if output is not None:
                        output.write(block)
            if sha.hexdigest() != members[name]:
                raise ValueError(f"Episode checksum mismatch: {name}")
    if seen != members.keys():
        raise ValueError(f"Missing episodes in {path.name}: {sorted(members.keys() - seen)}")


def process_group(path, metadata, entries, destination):
    if len(entries) != metadata["episodes"] or digest(path) != metadata["sha256"]:
        raise ValueError(f"Archive checksum or episode count mismatch: {path}")
    members = {f"data/{relative}": sha for relative, sha in entries}
    if destination is None:
        verify_members(path, members, None)
        return

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=destination) as folder:
        staging = Path(folder)
        verify_members(path, members, staging)
        for relative, sha in entries:
            target = destination / relative.name
            try:
                os.link(staging / target.name, target)
            except FileExistsError:
                if target.is_symlink() or digest(target) != sha:
                    raise ValueError(f"Existing file differs from the release: {target}") from None


def extract(dataset, layout, products, verify_only):
    manifest = dataset / "manifest.jsonl"
    receipt = json.loads((dataset / "complete.json").read_text())
    index = json.loads((dataset / "shards.json").read_text())
    if digest(manifest) != receipt["manifest_sha256"] or digest(manifest) != index["manifest_sha256"]:
        raise ValueError("The manifest differs from the release index")
    groups = group_files(manifest)
    if receipt["files"] != sum(map(len, groups.values())):
        raise ValueError("The episode count differs from the frozen release receipt")
    entries = {f"{sku}-{view}.tar": group for (sku, view), group in sorted(groups.items())
               if sku in products and view in VIEWS[layout]}
    selected = {name: index["shards"][name] for name in entries}
    paths = list(shard_paths(dataset, selected))
    for name, path in paths:
        sku = entries[name][0][0].parts[0]
        destination = None if verify_only else dataset / "data" / sku
        process_group(path, selected[name], entries[name], destination)
        print(f"{'Verified' if verify_only else 'Extracted'} {name}: {len(entries[name])} episodes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=sorted(VIEWS), default="mix")
    parser.add_argument("--product", choices=sorted(PRODUCTS), action="append")
    parser.add_argument("--verify-only", action="store_true", help="Validate archives without writing episode files")
    args = parser.parse_args()
    extract(ROOT, args.layout, set(args.product) if args.product else PRODUCTS, args.verify_only)
