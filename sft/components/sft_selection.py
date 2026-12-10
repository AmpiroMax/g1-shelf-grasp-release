"""Select physically validated full attempts for supervised imitation."""
import hashlib
import json
from collections import Counter
from pathlib import Path


from edge_pull import limit


def read_selection(root, products):
    path = root / 'clean_sft' / 'manifest.jsonl'
    if not path.is_file():
        raise ValueError(f'Validate the demonstrations first: {path}')
    selected = {}
    counts = Counter()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if not row['clean'] or any(row[key] for key in ('neighbor', 'tip', 'drop')):
            raise ValueError(f"Invalid strict demonstration: {row['file']}")
        if row['scripted_lift_start']:
            continue
        rel = Path(row['file'])
        if rel.is_absolute() or '..' in rel.parts or rel.parts[:3] != ('clean_sft', 'episodes', row['product']):
            raise ValueError(f'Invalid corpus path: {rel}')
        if rel in selected:
            raise ValueError(f'Duplicate demonstration: {rel}')
        counts[row['product']] += 1
        selected[rel] = row
    selected = {Path(row['file']):row for row in limit(selected.values())}
    counts = Counter(row['product'] for row in selected.values())
    missing = sorted(set(products) - counts.keys())
    if missing or counts.keys() - set(products):
        raise ValueError(f'Incomplete strict SFT corpus. Missing {missing}. Counts {dict(counts)}')
    return selected


def verify_bytes(data, expected, path):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Incorrect demonstration contents: {path}')


def start_fingerprint(data):
    """Identify a physical start, independent of file encoding and camera output."""
    import numpy as np
    # q and -q denote the same orientation. Round below simulation reset tolerance.
    poses = []
    for key in ('init_root', 'init_object'):
        pose = np.asarray(data[key][:7], dtype=np.float64).copy()
        quat = pose[3:]
        if quat[np.argmax(np.abs(quat))] < 0:
            quat *= -1
        poses.append(pose)
    start = np.concatenate([*poses, data['init_q']])
    if not np.isfinite(start).all():
        raise ValueError('Nonfinite reset state')
    return hashlib.sha256(np.rint(start * 1e5).astype('<i8').tobytes()).hexdigest()


def read_matched(root, products, layout, manifest=None, *, partial=False):
    layouts = ('crowded', 'loose', 'single')
    if layout not in (*layouts, 'mix', 'crowded_single'):
        raise ValueError(layout)
    path = manifest if manifest is not None else root/'matched/manifest.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    counts = Counter((r['product'],r['cell']) for r in rows)
    quota = Counter({(p,i):25 for p in products for i in range(20)})
    if partial:
        if set(r['product'] for r in rows) != set(products) or any(n < 1 for n in counts.values()):
            raise ValueError(f'Invalid partial matched corpus: {len(rows)} triples')
    elif counts != quota:
        raise ValueError(f'Matched corpus incomplete: {len(rows)} triples')
    if len({r['sha256'] for r in rows})!=len(rows) or len(limit(rows))!=len(rows):
        raise ValueError('Duplicate trajectories or edge-pull quota exceeded')
    starts = {(r['product'], r.get('start_id')) for r in rows}
    if len(starts) != len(rows) or any(start is None for _, start in starts):
        raise ValueError('Matched corpus has duplicate or unidentified initial states')
    selected={}
    for row in rows:
        if set(row['views'])!={'crowded','loose','single'}:
            raise ValueError('Missing matched view')
        if row['views']['crowded']['sha256']!=row['sha256']:
            raise ValueError('Dense source mismatch')
        for key in (('crowded', 'single') if layout == 'crowded_single' else layouts if layout == 'mix' else (layout,)):
            view = row['views'][key]
            path = Path(view['file'])
            if path.is_absolute() or '..' in path.parts or path in selected or view['frames'] <= 0:
                raise ValueError(f'Invalid matched episode: {path}')
            selected[path] = dict(row, **view, layout=key)
    return selected


def read_release(root, products, layout, manifest):
    with manifest.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "6edf0f72f0c240a9055ade681a7f22cf0d2b642e3d7dac5570a2a5bf2cb6f9dd":
        raise ValueError(f"Unexpected frozen release manifest: {manifest}")
    selected = read_matched(root, products, layout, manifest, partial=True)
    expected = {"crowded": 3000, "loose": 3000, "single": 3000,
                "crowded_single": 6000, "mix": 9000}
    if len(selected) != expected[layout]:
        raise ValueError(f"{layout}: found {len(selected)} episodes, expected {expected[layout]}")
    missing = [path for path in selected if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} episodes missing from {root}; first: {missing[0]}")
    return selected
