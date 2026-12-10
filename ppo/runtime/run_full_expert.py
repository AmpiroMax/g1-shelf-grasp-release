"""Train one full-reward shelf expert and score the fixed 11-pose grid."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

from run_night import BOHR_GPU1, read, score, sha, write_status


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
    run_name = f'{sku}_full_reward_2000'
    command = [sys.executable, '-Bu', str(ROOT/'train_scene.py'), '--headless', '--device', 'cuda:0',
               '--object', sku, '--run_name', run_name, '--arch', 'lstm', '--config', 'C1',
               '--rnn', '384', '--seed', '42', '--num_envs', '2048', '--max_iterations', str(UPDATES),
               '--manifest', str(source), '--pose', str(ROOT/spec['pose'])]
    parent = None
    if sku != 'barilla':
        parent = ROOT / 'parents/barilla_2500.pt'
        assert sha(parent) == BARILLA_SHA256
        command.extend(('--init-weights', str(parent)))
    settings = spec['env'] | spec['full_reward']
    for key, value in settings.items():
        command.extend(('--env', f'{key}={ROOT/value if key == "curr_anchor" else value}'))
    for value in ('num_steps_per_env=24', 'save_interval=256', 'aux_fwd_coef=0.0', 'aux_sysid_coef=0.0'):
        command.extend(('--ppo', value))
    env = dict(os.environ, PHYSICS_RECEIPT=str(out/'physics.json'))
    path = out / 'train.log'
    with path.open('x') as log:
        worker = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_status(status, stage='training', pid=worker.pid, command=command, updates=UPDATES,
                     product=sku, initialization='barilla_parameters' if parent else 'random',
                     parent_sha256=BARILLA_SHA256 if parent else None, weights=spec['full_reward'])
        if worker.wait():
            raise RuntimeError(f'Training exited with {worker.returncode}, see {path.name}')
    iterations = [int(x) for x in re.findall(r'Learning iteration (\d+)/', path.read_text())]
    assert iterations == list(range(UPDATES)), iterations[-5:]
    checkpoint, = (ROOT/'logs').glob(f'*_C1_{run_name}/model_1999.pt')
    digest = sha(checkpoint)
    exp = read(checkpoint.parent/'experiment.json')
    assert exp['num_envs'] == 2048 and exp['seed'] == 42
    effective = dict(item.split('=', 1) for item in exp['env_overrides'])
    assert {k:float(effective[k]) for k in spec['full_reward']} == spec['full_reward']

    evaluation = out / 'evaluation'
    evaluation.mkdir()
    for name in ('evaluate_final_no_grad.py', 'september_gates.py'):
        (evaluation/name).symlink_to(ROOT/name)
    env['PHYSICS_RECEIPT'] = str(evaluation/'physics.json')
    call = [sys.executable, '-Bu', str(ROOT/'evaluate_final_no_grad.py'), '--object', sku,
            '--checkpoint', str(checkpoint), '--out', str(evaluation), '--device', 'cuda:0', '--headless']
    with (evaluation/'eval.log').open('x') as log:
        worker = subprocess.Popen(call, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_status(status, stage='evaluating', pid=worker.pid, completed_updates=UPDATES,
                     checkpoint=str(checkpoint), checkpoint_sha256=digest)
        if worker.wait():
            raise RuntimeError(f'Evaluation exited with {worker.returncode}, see evaluation/eval.log')
    result = score(evaluation)
    assert result['n'] == 55 and result['protocol']['weights_sha256'] == digest
    write_status(out/'result.json', **result)
    write_status(status, stage='complete', counts=result['counts'], attempts=result['n'])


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
