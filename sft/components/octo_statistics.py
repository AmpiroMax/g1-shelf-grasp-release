"""Preserve the exact G1 scales from the view consumed by Octo during SFT."""
import hashlib
import json
from pathlib import Path


def snapshot(study, view):
    metadata = json.loads((view / 'queue_data.json').read_bytes())
    stats = (view / 'meta/stats.json').read_bytes()
    scales = json.loads(stats)
    for name, width in [('action', 13), ('observation.state', 22)]:
        for field in ('mean', 'std'):
            values = scales[name][field]
            if len(values) != width:
                raise ValueError(f'{name}.{field} has {len(values)} values, expected {width}')
    path = study / 'sft_normalizer.json'
    if path.exists() and path.read_bytes() != stats:
        raise ValueError(f'Normalization changed for {study}')
    if not path.exists():
        tmp = path.with_suffix('.partial')
        tmp.write_bytes(stats)
        tmp.replace(path)
    return dict(corpus_sha256=metadata['corpus_sha256'], layout=metadata['layout'],
                sha256=hashlib.sha256(stats).hexdigest())


def for_eval(study):
    receipt = json.loads((study / 'complete.json').read_bytes())
    metadata = receipt['normalizer']
    path = study / 'sft_normalizer.json'
    if (metadata['corpus_sha256'] != receipt['corpus_sha256'] or
            metadata['layout'] != receipt['layout'] or
            metadata['sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f'Octo checkpoint and normalizer do not match in {study}')
    return path


def record_completion(study, view_receipt, normalizer, steps):
    output = study / 'octo_weights/dense'
    trained = json.loads((output / 'complete.json').read_bytes())
    weights = output / 'weights.npz'
    if trained['steps'] != steps or trained['episodes'] != view_receipt['episodes'] or not weights.is_file():
        raise ValueError(f'Incomplete Octo checkpoint: {output}')
    if (normalizer['layout'] != view_receipt['layout'] or normalizer['corpus_sha256'] != view_receipt['corpus_sha256']
            or normalizer['sha256'] != hashlib.sha256((study / 'sft_normalizer.json').read_bytes()).hexdigest()):
        raise ValueError(f'Normalization differs from the training view: {study}')
    receipt = dict(view_receipt, model='octo', checkpoint=str(weights), steps=steps, normalizer=normalizer)
    target = study / 'complete.json'
    temporary = target.with_suffix('.partial')
    temporary.write_text(json.dumps(receipt, indent=2) + '\n')
    temporary.replace(target)
