"""Limit concurrent project-owned Isaac instances and their Kit thread pools."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

SLOTS = Path(__file__).resolve().parent / '.isaac_slots'


@contextmanager
def worker_slot(kind):
    # Six-product PPO launches one recorder per product on the same weights.
    # All launches still share the admission lock and the host-memory check.
    six_products = os.environ.get('SHELF_PARALLEL_PRODUCTS') == '6'
    capacities = {'record': 7 if six_products else 5, 'physics': 3}
    count = capacities[kind]
    SLOTS.mkdir(exist_ok=True)
    # A FIFO admission lock keeps long-running collectors from taking every
    # newly available slot. Both locks are released by the OS on process exit.
    with (SLOTS/(kind+'.admission')).open('a') as admission:
        fcntl.flock(admission,fcntl.LOCK_EX)
        slot = None
        while slot is None:
            for index in range(count):
                handle=(SLOTS/f'{kind}.{index}').open('a')
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                else:
                    slot=handle
                    break
            if slot is None:time.sleep(2)
    with slot:
        yield slot


def wait_for_startup_memory():
    # A headless and an RGB worker can obtain their independent slots together.
    # Stagger Kit initialization on this shared host so the second one sees the
    # memory already allocated by the first rather than the same free-memory reading.
    with (SLOTS/'last_start').open('a+') as stamp:
        fcntl.flock(stamp,fcntl.LOCK_EX)
        stamp.seek(0)
        previous=stamp.read().strip()
        while True:
            fields=Path('/proc/meminfo').read_text().splitlines()
            available=next(int(line.split()[1]) for line in fields if line.startswith('MemAvailable:'))
            if available >= 20*1024*1024:
                break
            time.sleep(8)
        interval=15.
        six_products = os.environ.get('SHELF_PARALLEL_PRODUCTS') == '6'
        if (os.uname().nodename.split('.')[0].lower()=='descartes'
                and available >= (64 if six_products else 144)*1024*1024):
            try:
                free=int(subprocess.check_output(
                    ['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                    text=True,timeout=3))
                if six_products and free >= 32*1024:
                    interval=4.
                elif free>=48*1024:
                    interval=6.
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
        if previous:
            time.sleep(max(0.,min(interval,float(previous)+interval-time.time())))
        stamp.seek(0)
        stamp.truncate()
        stamp.write(str(time.time()))
        stamp.flush()


def simulate(cmd, env, log, kind):
    args=list(cmd)
    if not any(str(v).startswith('--kit_args') for v in args):
        args.append('--kit_args=--/plugins/carb.tasking.plugin/threadCount=8')
    with worker_slot(kind) as slot:
        wait_for_startup_memory()
        log.write('Isaac launch '+json.dumps(list(map(str,args)))+'\n')
        log.flush()
        # The child retains its permit even if the SSH parent is interrupted.
        with subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(slot.fileno(),)) as child:
            path=Path(log.name)
            while True:
                try:
                    code=child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if kind!='record' or time.time()-path.stat().st_mtime<90:
                        continue
                    with path.open('rb') as recent:
                        recent.seek(max(0,path.stat().st_size-16384))
                        crashed=b'GPU crash is detected.' in recent.read()
                    if not crashed or (path.parent/'record_summary.json').is_file():continue
                    child.terminate()
                    try:
                        code=child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        code=child.wait()
                    raise subprocess.CalledProcessError(code or 1,args)
                if code:raise subprocess.CalledProcessError(code,args)
                return
