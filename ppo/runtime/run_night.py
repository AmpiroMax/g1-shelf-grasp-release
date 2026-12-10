"""Run each reward ablation from scratch and evaluate the fixed shelf pose grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from verify_hold55 import read, score, sha


ROOT = Path(__file__).resolve().parent
BOHR_GPU1 = 'GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c'
UPDATES = 1000
VARIANTS = ('common_only', 'abs_ge_1_keep_time')


def write_status(path, **fields):
    state = read(path) if path.exists() else {}
    state.update(fields, updated_at=datetime.now(ZoneInfo('Europe/Moscow')).isoformat())
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2) + '\n')
    temp.replace(path)


def run(sku, variant, spec, work):
    path = work / 'status.json'
    log_path = work / 'train.log'
    executable = sys.executable
    cmd = [executable, '-Bu', str(ROOT/'train_scene.py'), '--headless', '--device', 'cuda:0',
           '--object', sku, '--run_name', f'{sku}_{variant}', '--arch', 'lstm', '--config', 'C1',
           '--rnn', '384', '--seed', '42', '--num_envs', '1024', '--max_iterations', str(UPDATES),
           '--manifest', str(ROOT/spec['manifest']), '--pose', str(ROOT/spec['pose'])]
    for k, v in (spec['env'] | spec['variants'][variant]).items():
        value = ROOT / v if k == 'curr_anchor' else v
        cmd.extend(('--env', f'{k}={value}'))
    for option in ('num_steps_per_env=24', 'save_interval=512', 'aux_fwd_coef=0.0', 'aux_sysid_coef=0.0'):
        cmd.extend(('--ppo', option))
    env = dict(os.environ, PHYSICS_RECEIPT=str(work/'physics.json'))
    try:
        with log_path.open('x') as log:
            train = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            write_status(path, stage='training', pid=train.pid, command=cmd,
                         initialization='random', weights=spec['variants'][variant])
            if train.wait():
                raise RuntimeError(f'Training exited with {train.returncode}, see {log_path.name}')
        steps = [int(x) for x in re.findall(r'Learning iteration (\d+)/', log_path.read_text())]
        assert steps == list(range(UPDATES)), steps[-5:]
        checkpoint, = (ROOT/'logs').glob(f'*_C1_{sku}_{variant}/model_999.pt')
        config = read(checkpoint.parent/'experiment.json')
        assert config['seed'] == 42 and config['num_envs'] == 1024
        weights = dict(v.split('=', 1) for v in config['env_overrides'])
        assert {k:float(weights[k]) for k in spec['variants'][variant]} == spec['variants'][variant]
        assert sha(ROOT/'scene_env.py') == config['reward_source_sha256']
        digest = sha(checkpoint)

        assessment = work/'evaluation'
        assessment.mkdir()
        for name in ('evaluate_final_no_grad.py', 'september_gates.py'):
            (assessment/name).symlink_to(ROOT/name)
        command = [executable, '-Bu', str(ROOT/'evaluate_final_no_grad.py'), '--object', sku,
                   '--checkpoint', str(checkpoint), '--out', str(assessment), '--device', 'cuda:0', '--headless']
        env['PHYSICS_RECEIPT'] = str(assessment/'physics.json')
        with (assessment/'eval.log').open('x') as log:
            worker = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            write_status(path, stage='evaluating', pid=worker.pid, checkpoint=str(checkpoint),
                         checkpoint_sha256=digest, completed_updates=UPDATES)
            if worker.wait():
                raise RuntimeError(f'Evaluation exited with {worker.returncode}, see evaluation/eval.log')
        result = score(assessment)
        assert result['protocol']['weights_sha256'] == digest
        assert result['n'] == 55 and [row['pose'] for row in result['poses']] == list(range(1,12))
        write_status(work/'result.json', **result)
        write_status(path, stage='complete', counts=result['counts'], attempts=result['n'])
    except Exception as error:
        write_status(path, stage='error', error=repr(error))
        print(sku, variant, repr(error), file=sys.stderr, flush=True)


def free_mib():
    device = os.environ['CUDA_VISIBLE_DEVICES']
    result = subprocess.run(['nvidia-smi', '-i', device, '--query-gpu=memory.free',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=12)
    if result.returncode:
        print(result.stderr.strip(), file=sys.stderr, flush=True)
        return 0
    return int(result.stdout.strip())


def queue(args):
    if args.host == 'bohr' and os.environ.get('CUDA_VISIBLE_DEVICES') != BOHR_GPU1:
        raise RuntimeError('Expected physical GPU 1 on Bohr')
    plan = read(ROOT/'plan.json')
    tasks = []
    for sku in args.products:
        spec = plan[sku]
        for obj in [*(scene := read(ROOT/spec['manifest']))['neighbors'], scene['target']]:
            assert Path(os.path.expandvars(obj['usd'])).is_file(), obj['usd']
        for variant in VARIANTS:
            work = ROOT.parent/'results'/sku/variant
            work.mkdir(parents=True)
            write_status(work/'status.json', stage='queued', product=sku, variant=variant, updates=UPDATES)
            tasks.append((sku, variant, spec, work))
    with ThreadPoolExecutor(max_workers=args.slots) as pool:
        active = []
        while tasks:
            active = [job for job in active if not job.done()]
            if len(active) < args.slots and free_mib() >= args.admit_free_mib:
                job = tasks.pop(0)
                active.append(pool.submit(run, *job))
            if tasks:
                time.sleep(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host', choices=('descartes','bohr'))
    parser.add_argument('--slots', type=int, required=True)
    parser.add_argument('--admit-free-mib', type=int, required=True)
    parser.add_argument('products', nargs='+')
    queue(parser.parse_intermixed_args())
