"""Run each reward ablation from scratch and evaluate the fixed shelf pose grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

from dense_experiment import BOHR_GPU1, read, train_and_score, write_status


ROOT = Path(__file__).resolve().parent
UPDATES = 1000
VARIANTS = ('common_only', 'abs_ge_1_keep_time')


def run(sku, variant, spec, work):
    try:
        train_and_score(sku, spec, work, work/'status.json', run_name=f'{sku}_{variant}', rewards=spec['variants'][variant],
                        updates=UPDATES, num_envs=1024)
    except Exception as error:
        write_status(work/'status.json', stage='error', error=repr(error))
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
