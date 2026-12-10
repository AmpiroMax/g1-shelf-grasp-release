"""Verify the frozen episode files and package them as one tar per product and layout."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile


PRODUCTS = {"barilla", "cola", "havregryn", "milk", "nutella", "oreo"}
LAYOUTS = {"crowded", "loose", "single"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CheckedReader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size):
        chunk = self.stream.read(size)
        self.hash.update(chunk)
        return chunk


def group_files(manifest):
    groups = defaultdict(list)
    starts = set()
    paths = set()
    with manifest.open() as stream:
        for line in stream:
            row = json.loads(line)
            sku = row["product"]
            start = row["start_id"]
            if sku not in PRODUCTS or set(row["views"]) != LAYOUTS or not start or start in starts:
                raise ValueError(f"Invalid matched start {start}")
            starts.add(start)
            for layout, entry in row["views"].items():
                path = PurePosixPath(entry["file"])
                sha256 = entry["sha256"]
                if path.parts != (sku, f"{sha256}.npz") or path in paths:
                    raise ValueError(f"Unexpected or repeated episode path {path}")
                paths.add(path)
                groups[sku, layout].append((path, sha256))
    expected = {(sku, layout) for sku in PRODUCTS for layout in LAYOUTS}
    if set(groups) != expected or any(len(group) != 500 for group in groups.values()):
        raise ValueError("Expected 18 groups of 500 episodes")
    return groups


def pack(source, entries, destination):
    with tarfile.open(destination, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for path, sha256 in sorted(entries):
            with (source / "data" / path).open("rb") as stream:
                reader = CheckedReader(stream)
                info = tarfile.TarInfo(f"data/{path}")
                info.size = (source / "data" / path).stat().st_size
                archive.addfile(info, reader)
                if reader.hash.hexdigest() != sha256:
                    raise ValueError(f"Checksum mismatch: {path}")


def write_shard(repo, source, entries, destination):
    temp = destination.with_suffix(".tar.partial")
    pointer = destination.with_suffix(".pointer.partial")
    try:
        pack(source, entries, temp)
        sha256 = digest(temp)
        size = temp.stat().st_size
        with temp.open("rb") as payload, pointer.open("wb") as target:
            subprocess.run(
                ["git", "lfs", "clean", "--", str(destination.relative_to(repo))],
                cwd=repo, stdin=payload, stdout=target, check=True,
            )
        lines = pointer.read_text().splitlines()
        if lines[1:] != [f"oid sha256:{sha256}", f"size {size}"]:
            raise RuntimeError(f"Git LFS produced an unexpected pointer for {destination.name}")
        local_object = repo / ".git/lfs/objects" / sha256[:2] / sha256[2:4] / sha256
        if local_object.stat().st_size != size:
            raise RuntimeError(f"Git LFS did not store the full archive: {destination.name}")
        pointer.replace(destination)
        return {"sha256": sha256, "bytes": size, "episodes": len(entries)}
    finally:
        temp.unlink(missing_ok=True)
        pointer.unlink(missing_ok=True)


def main(source):
    output = Path(__file__).resolve().parent
    manifest = source / "manifest.jsonl"
    receipt = json.loads((source / "complete.json").read_text())
    if digest(manifest) != receipt["manifest_sha256"] or receipt["files"] != 9000:
        raise ValueError("The manifest does not match the frozen release receipt")
    groups = group_files(manifest)
    shards = output / "shards"
    shards.mkdir(exist_ok=True)
    state = output / "shards.json"
    publication = {"manifest_sha256": receipt["manifest_sha256"], "shards": {}}
    if state.exists():
        publication = json.loads(state.read_text())
        if publication["manifest_sha256"] != receipt["manifest_sha256"]:
            raise ValueError("The existing shard index belongs to a different dataset")
    for (sku, layout), entries in sorted(groups.items()):
        destination = shards / f"{sku}-{layout}.tar"
        previous = publication["shards"].get(destination.name)
        if previous and destination.exists():
            sha256 = previous["sha256"]
            local = output.parent / ".git/lfs/objects" / sha256[:2] / sha256[2:4] / sha256
            if local.is_file() and local.stat().st_size == previous["bytes"]:
                continue
        publication["shards"][destination.name] = write_shard(
            output.parent, source, entries, destination
        )
        temp = state.with_suffix(".json.partial")
        temp.write_text(json.dumps(publication, indent=2) + "\n")
        temp.replace(state)
        print(f"Verified and stored {destination.name}", flush=True)
    shutil.copyfile(manifest, output / "manifest.jsonl")
    shutil.copyfile(source / "complete.json", output / "complete.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory with the frozen manifest and data/")
    main(parser.parse_args().source.resolve())
