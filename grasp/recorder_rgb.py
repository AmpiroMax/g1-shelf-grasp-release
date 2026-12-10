"""Optional camera tap for the grouped training recorder. No renderer or RPC of its own."""
import fcntl
import io
import json
import os
from pathlib import Path
from queue import Full, Queue
import re
import shutil
import threading
import zipfile

import numpy as np
from PIL import Image

FOLDER = '.orion-gif-rgb-v1'
SKUS = ('cola','nutella','milk','oreo','barilla','havregryn')
VIEWS = ('head','wrist_right','wrist_left')
SKU_CAP = 512 << 20
EP_CAP = 6 << 20
FREE_FLOOR = 3 << 30
NAME = re.compile(r'(update_(\d+))_(attempt_\w+)_(\d+)\.zip(?:\.partial)?')


class Capture:
    def __init__(self, out, seed):
        self.out = Path(out)
        attempt, block, ppo = self.out.parents[:3]
        sku = self.out.name
        if not (sku in SKUS and ppo == Path(__file__).resolve().parents[1]
                and re.fullmatch(r'update_\d+',block.name)
                and re.fullmatch(r'attempt_\w+',attempt.name)):
            raise ValueError(f'Unexpected capture root: {out}')
        self.dir = ppo/FOLDER/sku
        self.dir.mkdir(parents=True,exist_ok=True)
        self.lease = (self.dir/'writer.lock').open('a')
        fcntl.flock(self.lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.prefix = block.name+'_'+attempt.name+'_'
        self.sku = sku
        self.seed = int(seed)
        self.sources = json.loads((self.out/'sources.json').read_bytes())
        self.prune(ppo)
        self.used = sum(f.stat().st_size for f in self.dir.iterdir() if f.is_file())
        self.queue = Queue(maxsize=64)
        self.open = {}
        self.dropped = set()
        self.frames = 0
        self.worker = threading.Thread(target=self.write_frames,daemon=True)
        self.worker.start()

    def prune(self, ppo):
        commits = list(ppo.glob('update_[0-9]*/complete.json'))
        if not commits:
            return
        block = max(commits,key=lambda p:int(p.parent.name[7:])).parent
        work = json.loads((block/'complete.json').read_bytes())['work']
        if not re.fullmatch(r'attempt_\w+',work):
            raise ValueError('Unexpected commit')
        index = block/work/'orion_replay.json'
        if not index.is_file():
            return
        keep = {e['file'] for e in json.loads(index.read_bytes())['entries'] if e['sku']==self.sku}
        # Keep the first autonomous replica in each of the latest two rounds
        # with a complete capture, independently of admission, return or draws.
        available = {}
        for path in self.dir.glob('*.zip'):
            match = NAME.fullmatch(path.name)
            if match:
                available.setdefault(match[1], []).append((int(match[4]), path))
        retained = 0
        for commit in sorted(commits,key=lambda p:int(p.parent.name[7:]),reverse=True):
            block_name = commit.parent.name
            paths = available.get(block_name)
            if not paths:
                continue
            attempt = json.loads(commit.read_bytes())['work']
            for _, archive in sorted(paths):
                if not archive.name.startswith(f'{block_name}_{attempt}_'):
                    continue
                with zipfile.ZipFile(archive) as z:
                    info = json.loads(z.read('capture.json'))
                if (info['cut'] == info['warm'] == 0 and info['steps'] > 0
                        and info['ticks'] == list(range(0,info['steps'],8))):
                    keep.add(archive.name)
                    retained += 1
                    break
            if retained == 2:
                break
        for path in self.dir.iterdir():
            match = NAME.fullmatch(path.name)
            if match and int(match[2]) <= int(block.name[7:]) and path.name not in keep:
                path.unlink()

    def observe(self, i, req, images):
        if i in self.dropped:
            return
        try:
            if self.queue.full():
                raise Full
            # One owned copy; the encoder never holds the simulator's replica batch.
            strip = np.concatenate([images[r] for r in VIEWS],axis=1)
            self.queue.put_nowait((int(i),int(req['history_index']),int(req['physics_tick']),
                                   int(req['seed']),bool(req['observe_only']),strip))
        except Exception:
            self.dropped.add(i)

    def write_frames(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            i,index,tick,seed,warm,strip = item
            if i in self.dropped:
                continue
            try:
                base = self.seed+i*1000000
                if i not in self.open:
                    if index or self.used >= SKU_CAP-(1<<20):
                        raise ValueError('Missing reset or capture capacity')
                    path = self.dir/f'{self.prefix}{base}.zip.partial'
                    self.open[i] = (zipfile.ZipFile(path,'x'),[],[])
                archive, ticks, phases = self.open[i]
                if (strip.shape!=(240,960,3) or strip.dtype!=np.uint8 or index!=len(ticks)
                        or seed!=base+phases.count(False) or index>=128
                        or (warm and False in phases)):
                    raise ValueError('Camera sequence mismatch')
                if self.frames % 32 == 0 and shutil.disk_usage(self.dir).free < FREE_FLOOR:
                    raise OSError('Low free tmpfs')
                data = io.BytesIO()
                Image.fromarray(strip).save(data,format='JPEG',quality=84)
                size = data.tell()+100
                if archive.fp.tell()+size > EP_CAP or self.used+size > SKU_CAP-(1<<20):
                    raise OSError('Capture quota')
                archive.writestr(str(index),data.getvalue())
                ticks.append(int(tick))
                phases.append(bool(warm))
                self.used += size
                self.frames += 1
            except Exception:
                self.dropped.add(i)

    def finish(self, attempts, warm_ticks, decision_ticks):
        self.queue.put(None,timeout=5)
        self.worker.join(timeout=10)
        if self.worker.is_alive():
            raise TimeoutError('Camera encoder')
        outcomes = {r['env']:r for r in attempts}
        saved = 0
        for i,(archive,ticks,phases) in self.open.items():
            path = Path(archive.filename)
            try:
                row = outcomes[i]
                src = self.sources[i]
                w, d = warm_ticks[i], decision_ticks[i]
                if (i in self.dropped or not d or ticks!=w+d or phases!=[True]*len(w)+[False]*len(d)
                        or src['start_id']!=row['source'] or src['product']!=self.sku):
                    continue
                meta = dict(version=1, sku=self.sku, source_id=str(row['source']), seed=int(self.seed+i*1000000),
                            episode=path.stem, replica=int(i), instruction=row['instruction'],
                            cut=int(row['cut']),steps=int(row['steps']),
                            ticks=[int(t) for t in ticks],warm=int(len(w)),
                            views=VIEWS,resolution=[320,240],source='recorder_rgb')
                archive.writestr('capture.json',json.dumps(meta))
                archive.close()
                path.rename(path.with_suffix(''))
                saved += 1
            except Exception as exc:
                print(f'GIF RGB skipped replica {i}: {exc}',flush=True)
            finally:
                archive.close()
                path.unlink(missing_ok=True)
        self.lease.close()
        print(f'GIF RGB {self.sku}: {saved}/{len(attempts)} complete camera recordings',flush=True)


def start(out,seed):
    try:
        return Capture(out,seed)
    except Exception as exc:
        print(f'GIF RGB unavailable: {exc}',flush=True)


def install(folder):
    """Patch the prepared per-run wrapper for its next invocation; never signal a worker."""
    import tempfile
    path = Path(folder)/'density_visual_recorder.py'
    source = path.read_text()
    if 'gif_rgb_capture' in source:
        return
    anchors = [
        ('    rec.Probe.images = images', '''    from recorder_rgb import start as start_gif_rgb
    gif_rgb_capture = start_gif_rgb(out, args.policy_seed)
    rec.Probe.images = images'''),
        ('                yield i, request, validate_reply(request, ctx, reply)', '''                validated = validate_reply(request, ctx, reply)
                if gif_rgb_capture is not None:
                    gif_rgb_capture.observe(i, request, ctx[2])
                yield i, request, validated'''),
        ("    print('VERIFIED visual interface'", """    if gif_rgb_capture is not None:
        try:
            gif_rgb_capture.finish(attempts, warm_ticks, decision_ticks)
        except Exception as exc:
            print(f'GIF RGB finalize: {exc}',flush=True)
    print('VERIFIED visual interface'""")]
    for old,new in anchors:
        if source.count(old)!=1:
            raise ValueError('Unknown recorder at '+old)
        source = source.replace(old,new)
    compile(source,str(path),'exec')
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(source)
    tmp = Path(f.name)
    tmp.chmod(path.stat().st_mode & 0o777)
    tmp.replace(path)


if __name__ == '__main__':
    import sys
    install(Path(sys.argv[1]))
