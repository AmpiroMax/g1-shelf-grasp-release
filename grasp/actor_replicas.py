"""Start a second singleton GR00T predictor for three of the six training simulators."""
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def write(path,data):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(data,indent=2))
    temp.replace(path)


def start(script):
    spool=Path(os.environ['GROOT_DECODER_SPOOL']).resolve()
    root=Path(script).resolve().parents[1]
    work=spool.parent
    if work.parent.parent!=root/'ppo' or not work.parent.name.startswith('update_'):
        return None
    rule=json.loads((root/'actor_replicas.json').read_bytes())
    number=int(work.parent.name.removeprefix('update_'))+1
    if number<rule['first_round']:
        return None
    free=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits']))
    ram=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
    info=dict(round=number,free_gpu_mib=free,free_ram_mib=ram,replicas=1)
    target=work/'actor_replicas.json'
    if free<rule['start_free_mib'] or ram<rule['start_ram_mib']:
        write(target,dict(info,reason='capacity'))
        return None
    argv=sys.argv[1:].copy()
    i=argv.index('--port')+1
    primary=int(argv[i])
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    if port==primary:
        write(target,dict(info,reason='port collision'))
        return None
    argv[i]=str(port)
    log=work/'second_actor.log'
    with log.open('w') as stream:
        child=subprocess.Popen([sys.executable,'-Bu',__file__,'child',str(os.getpid()),script,*argv],
            stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,GROOT_SECOND_PREDICTOR='1'))
    try:
        until=time.monotonic()+70
        while child.poll() is None and time.monotonic()<until:
            if f'RPC listening on 127.0.0.1:{port}' in log.read_text(errors='replace'):
                write(target,dict(info,replicas=2,primary_port=primary,secondary_port=port,
                    checkpoint=os.environ.get('GROOT_DECODER_PRIOR'),secondary_products=rule['secondary_products']))
                return child
            time.sleep(.3)
    except BaseException:
        stop(child)
        raise
    stop(child)
    write(target,dict(info,reason='second predictor did not start'))
    return None


def stop(child):
    if child is None or child.poll() is not None:return
    child.terminate()
    try:child.wait(8)
    except subprocess.TimeoutExpired:
        child.kill();child.wait()


def select_port(out,port):
    manifest=out.parent/'actor_replicas.json'
    if not manifest.is_file():return port,0
    info=json.loads(manifest.read_bytes())
    if info['replicas']==1:return port,0
    if info['primary_port']!=port:raise ValueError('Actor port manifest belongs to another run')
    if out.name in info['secondary_products']:return info['secondary_port'],1
    return port,0


if __name__=='__main__':
    assert sys.argv[1]=='child'
    # Prevent an orphan even if the primary server is stopped with SIGTERM/SIGKILL.
    if ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGTERM,0,0,0):
        raise OSError(ctypes.get_errno(),'prctl')
    if os.getppid()!=int(sys.argv[2]):sys.exit(1)
    os.execv(sys.executable,[sys.executable,'-Bu',*sys.argv[3:]])
