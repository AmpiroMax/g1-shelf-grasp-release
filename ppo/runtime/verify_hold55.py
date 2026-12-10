"""Recompute both pose-grid scores from the recorded physical gates."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def longest_run(flags):
    endpoints = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return int(np.max(endpoints[1::2] - endpoints[::2], initial=0))


def score(folder):
    protocol = read(folder / 'protocol.json')
    assert sha(folder / 'evaluate_final_no_grad.py') == protocol['evaluator_sha256']
    assert sha(folder / 'september_gates.py') == protocol['scorer_sha256']
    physics = read(folder / 'physics.json')
    assert set(physics) == {'target', 'neighbor_0', 'neighbor_1', 'neighbor_2', 'robot', 'shelf'}
    with np.load(folder / 'settled.npz') as data:
        actual = hashlib.sha256(data['target'].tobytes() + data['neighbors'].tobytes()).hexdigest()
        assert actual == protocol['settled_sha256'] and data['neighbors'].shape == (1, 3, 7)
    for row in physics.values():
        assert row['count'] == 5 and row['friction_min'] == row['friction_max'] == 3.0
        if 'mass_min' in row:
            assert np.allclose([row['mass_min'], row['mass_max']], .2, rtol=0, atol=1e-6)

    pose_results = []
    reference_joints = None
    keys = 'R G L hold10 clean_hold10 neighbor_violation'.split()
    assert protocol['width'] == 5 and len(protocol['poses']) == 11
    for index, yaw, dx, dy in protocol['poses']:
        result = read(folder / f'pose{index:02}.json')
        assert result['checkpoint_sha256'] == protocol['weights_sha256']
        assert result['layout'] == protocol['settled_sha256']
        assert (result['pose_i'], result['yaw'], result['dx'], result['dy']) == (index, yaw, dx, dy)
        trace = folder / result['trace']
        assert sha(trace) == result['trace_sha256']
        assert len(result['rows']) == 5
        with np.load(trace) as z:
            names = z['names'].tolist()
            if reference_joints is None:
                reference_joints = z['joint_targets']
                assert np.unique(reference_joints, axis=0).shape[0] == 5
            np.testing.assert_array_equal(reference_joints, z['joint_targets'])
            assert np.isfinite(z['initial']).all() and np.isfinite(z['first_action']).all()
            assert z['gates'].shape[1] == 5 and z['gates'].shape[0] <= protocol['max_steps']
            for rep, outcome in enumerate(result['rows'], 1):
                g = z['gates'][:, rep - 1]
                trace = g[g[:, names.index('active')]]
                held = trace[:, [names.index(k) for k in ('valid_grasp', 'in_air', 'lift_above_lo')]].all(axis=1)
                longest = longest_run(held)
                violation = not trace[:, names.index('nbr_not_failed')].all()
                expected = dict(rep=rep, steps=len(trace), R=int(trace[:, names.index('reach')].any()),
                                G=int(trace[:, names.index('valid_grasp')].any()), L=int(held.any()),
                                longest=longest, neighbor_violation=int(violation),
                                hold10=int(longest >= 10), clean_hold10=int(longest >= 10 and not violation))
                assert outcome == expected, (index, rep, outcome, expected)
        pose_results.append(dict(pose=index, yaw_rad=yaw, dx_m=dx, dy_m=dy, n=5,
                                 counts={k: sum(row[k] for row in result['rows']) for k in keys}))
    return dict(n=sum(x['n'] for x in pose_results), protocol=protocol, physics=physics,
                counts={k:sum(x['counts'][k] for x in pose_results) for k in keys},
                poses=pose_results)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    results = {product: score(root/product) for product in ('cola','nutella')}
    assert results['cola']['protocol']['poses'] == results['nutella']['protocol']['poses']
    assert results['cola']['protocol']['evaluator_sha256'] == results['nutella']['protocol']['evaluator_sha256']
    assert results['cola']['protocol']['scorer_sha256'] == results['nutella']['protocol']['scorer_sha256']
    (root/'verified.json').write_text(json.dumps(results, indent=2) + '\n')
    for product,result in results.items():
        print(product,result['n'],result['counts'])
        print([(p['counts']['hold10'],p['counts']['clean_hold10']) for p in result['poses']])
