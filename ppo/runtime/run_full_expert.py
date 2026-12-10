"""Train one full-reward shelf expert and score the fixed 11-pose grid."""
import argparse
import os
from pathlib import Path

from dense_experiment import BOHR_GPU1, read, sha, train_and_score, write_status


ROOT = Path(__file__).resolve().parent
UPDATES = 2000
BARILLA_SHA256 = 'c0ee0e496504117757ffef919c3550bd86ed51b58425de774c3ca741b62afd9c'


def train(args, out, status):
    if args.host == 'bohr' and os.environ.get('CUDA_VISIBLE_DEVICES') != BOHR_GPU1:
        raise RuntimeError('Expected physical GPU 1 on Bohr')
    sku = args.product
    spec = read(ROOT / 'plan.json')[sku]
    source = ROOT / spec['manifest']
    scene = read(source)
    assert len(scene['neighbors']) == 3
    for obj in [scene['target'], *scene['neighbors']]:
        assert Path(os.path.expandvars(obj['usd'])).is_file(), obj['usd']
    parent = None
    if sku != 'barilla':
        parent = ROOT / 'parents/barilla_2500.pt'
        assert sha(parent) == BARILLA_SHA256
    train_and_score(sku, spec, out, status, run_name=f'{sku}_full_reward_2000', rewards=spec['full_reward'],
                    updates=UPDATES, num_envs=2048, parent=parent,
                    product=sku, parent_sha256=BARILLA_SHA256 if parent else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host', choices=('descartes','bohr'))
    parser.add_argument('product', choices=('barilla','milk','oreo','havregryn'))
    args = parser.parse_args()
    out = ROOT.parent/'results'/args.product
    out.mkdir(parents=True, exist_ok=True)
    status = out / 'status.json'
    if status.exists():
        raise FileExistsError(status)
    try:
        train(args, out, status)
    except Exception as error:
        write_status(status, stage='error', error=repr(error))
        raise
