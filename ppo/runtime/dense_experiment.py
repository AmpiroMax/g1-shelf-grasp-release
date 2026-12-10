"""Train and physically evaluate a dense-shelf PPO recipe on the fixed 55 starts."""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

from verify_hold55 import read, score, sha

ROOT = Path(__file__).resolve().parent
BOHR_GPU1 = 'GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c'


def write_status(path, **fields):
    state = read(path) if path.exists() else {}
    state.update(fields, updated_at=datetime.now(ZoneInfo('Europe/Moscow')).isoformat())
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2) + '\n')
    temp.replace(path)


def train_and_score(sku, spec, work, status, *, run_name, rewards, updates, num_envs, parent=None, **status_fields):
    """Run one resolved recipe and verify its checkpoint before scoring."""
    log_path = work / 'train.log'
    cmd = [sys.executable, '-Bu', str(ROOT/'train_scene.py'), '--headless', '--device', 'cuda:0',
           '--object', sku, '--run_name', run_name, '--arch', 'lstm', '--config', 'C1',
           '--rnn', '384', '--seed', '42', '--num_envs', str(num_envs), '--max_iterations', str(updates),
           '--manifest', str(ROOT/spec['manifest']), '--pose', str(ROOT/spec['pose'])]
    if parent is not None:
        cmd.extend(('--init-weights', str(parent)))
    for key, value in (spec['env'] | rewards).items():
        if key == 'curr_anchor':
            value = ROOT / value
        cmd.extend(('--env', f'{key}={value}'))
    for option in ('num_steps_per_env=24', 'aux_fwd_coef=0.0', 'aux_sysid_coef=0.0'):
        cmd.extend(('--ppo', option))
    env = dict(os.environ, PHYSICS_RECEIPT=str(work/'physics.json'))
    with log_path.open('x') as log:
        worker = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_status(status, stage='training', pid=worker.pid, command=cmd, weights=rewards, updates=updates,
                     initialization='barilla_parameters' if parent else 'random', **status_fields)
        if worker.wait():
            raise RuntimeError(f'Training exited with {worker.returncode}, see {log_path.name}')
    iterations = [int(x) for x in re.findall(r'Learning iteration (\d+)/', log_path.read_text())]
    assert iterations == list(range(updates)), iterations[-5:]
    checkpoint, = (ROOT/'logs').glob(f'*_C1_{run_name}/model_{updates - 1}.pt')
    config = read(checkpoint.parent/'experiment.json')
    assert config['seed'] == 42 and config['num_envs'] == num_envs
    effective = dict(item.split('=', 1) for item in config['env_overrides'])
    assert {key:float(effective[key]) for key in rewards} == rewards
    assert sha(ROOT/'scene_env.py') == config['reward_source_sha256']
    digest = sha(checkpoint)

    assessment = work/'evaluation'
    assessment.mkdir()
    for name in ('evaluate_final_no_grad.py', 'september_gates.py'):
        (assessment/name).symlink_to(ROOT/name)
    command = [sys.executable, '-Bu', str(ROOT/'evaluate_final_no_grad.py'), '--object', sku,
               '--checkpoint', str(checkpoint), '--out', str(assessment), '--device', 'cuda:0', '--headless']
    env['PHYSICS_RECEIPT'] = str(assessment/'physics.json')
    with (assessment/'eval.log').open('x') as log:
        worker = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_status(status, stage='evaluating', pid=worker.pid, checkpoint=str(checkpoint),
                     checkpoint_sha256=digest, completed_updates=updates)
        if worker.wait():
            raise RuntimeError(f'Evaluation exited with {worker.returncode}, see evaluation/eval.log')
    result = score(assessment)
    assert result['protocol']['weights_sha256'] == digest
    assert result['n'] == 55 and [row['pose'] for row in result['poses']] == list(range(1,12))
    write_status(work/'result.json', **result)
    write_status(status, stage='complete', counts=result['counts'], attempts=result['n'])
