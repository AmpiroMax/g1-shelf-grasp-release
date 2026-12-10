"""Fine-tune the CPU-validated Octo G1 adapter with matched episodes and a reproducible frame sampler."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess

from flax import serialization
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np
import optax

root=Path(__file__).resolve().parent
if not hasattr(jax.random,'KeyArray'):jax.random.KeyArray=jax.Array
if not hasattr(jax,'tree_map'):jax.tree_map=jax.tree_util.tree_map
jax.config.update('jax_threefry_partitionable',False)
jax.config.update('jax_default_matmul_precision','highest')
from octo.model.octo_module import OctoModule

def import_npz(source):
    with np.load(source) as z:
        return unflatten_dict({tuple(k.split('/')):jnp.asarray(z[k]) for k in z.files})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('study',type=Path)
    p.add_argument('branch')
    p.add_argument('--cpu-check',action='store_true')
    p.add_argument('--steps',type=int,choices=(1,12000),default=12000)
    args=p.parse_args()
    total=args.steps
    accum=8
    microbatch=4
    source=args.study.resolve()
    dest=source/'octo_weights'/args.branch
    if not args.cpu_check:
        assert jax.devices()[0].platform=='gpu' and (root/'g1_accelerator_gpu.json').is_file()
        dest.mkdir(exist_ok=True,parents=True)
    params=import_npz(root/'g1_init_params.npz')
    config=json.loads((root/'g1_model_config.json').read_text())
    module=OctoModule.create(**config['model'])
    groups={k:'frozen' if k[:3]==('octo_transformer','task_tokenizers_language','hf_model') else 'train'
            for k in flatten_dict(params)}
    assert set(groups.values())=={'frozen','train'}
    # In the smoke test use a nonzero LR immediately so the optimizer update can be observed.
    schedule=3e-4 if args.cpu_check or total==1 else optax.warmup_cosine_decay_schedule(0,3e-4,2000,total)
    transforms={'train':optax.chain(optax.clip_by_global_norm(1.),optax.adamw(schedule,weight_decay=.01)),
                'frozen':optax.set_to_zero()}
    # Accumulate per-microbatch gradients before clipping and applying weight decay.
    inner=optax.multi_transform(transforms,unflatten_dict(groups))
    optimizer=inner if args.cpu_check else optax.MultiSteps(inner,every_k_schedule=accum)
    opt_state=optimizer.init(params)

    def loss(weights,batch,key):
        bound=module.bind({'params':weights},rngs={'dropout':key})
        obs=batch['observation'];mask=obs['timestep_pad_mask']
        emb=bound.octo_transformer(obs,batch['task'],mask,train=True)
        value,_=bound.heads['action'].loss(emb,batch['action'],mask,batch['action_mask'],train=True)
        return value

    @jax.jit
    def update(weights,state,batch,key):
        value,grad=jax.value_and_grad(loss)(weights,batch,key)
        delta,state=optimizer.update(grad,state,weights)
        return optax.apply_updates(weights,delta),state,value

    if args.cpu_check:
        batch=import_npz(root/'g1_reference_batch.npz')
        batch['action_mask']=jnp.ones_like(batch['action'],dtype=bool)
        result,_,value=update(params,opt_state,batch,jax.random.PRNGKey(42))
        diffs={'train':0.,'frozen':0.}
        old=flatten_dict(params)
        for k,a in flatten_dict(result).items():
            group=groups[k]
            diffs[group]=max(diffs[group],float(jnp.max(jnp.abs(a-old[k]))))
        assert np.isfinite(float(value)) and diffs['frozen']==0 and 0<diffs['train']<1
        print('VERIFIED optimizer',float(value),diffs,flush=True)
        return

    ids=json.loads((source/'matching.json').read_text())['branches'][args.branch]
    receipt=dict(seed=42,steps=total,microbatch=microbatch,accumulation=accum,episodes=len(ids),
                 selection_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                 init_revision='dc9aa3019f764726c770814b27e4ab0fc6e32a58')
    recipe=dest/'recipe.json'
    if recipe.exists():assert json.loads(recipe.read_text())==receipt
    else:recipe.write_text(json.dumps(receipt,indent=2))
    final=dest/'weights.npz'
    if (dest/'complete.json').exists():
        assert final.exists()
        return
    resume=dest/'training.msgpack'
    first=0
    if resume.exists():
        first,params,opt_state=serialization.from_bytes((0,params,opt_state),resume.read_bytes())
        assert first%accum==0 and 0<=first<=total*accum
    read_fd,write_fd=os.pipe()
    cmd=[os.environ["OCTO_INPUT_PYTHON"],root/'octo_matched_input.py',source,args.branch,root,
         '--stream',f'/proc/self/fd/{write_fd}','--batch',str(microbatch),'--skip-batches',str(first)]
    reader=subprocess.Popen(cmd,pass_fds=(write_fd,),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2'))
    os.close(write_fd)
    try:
        with os.fdopen(read_fd,'rb') as stream:
            for i in range(first,total*accum):
                length=stream.read(8)
                if len(length)!=8:raise RuntimeError(f'Input worker ended at microbatch {i}')
                size=struct.unpack('>Q',length)[0]
                assert 0<size<64*1024**2
                payload=stream.read(size)
                if len(payload)!=size:raise RuntimeError('Truncated Octo input batch')
                batch=import_npz(io.BytesIO(payload))
                params,opt_state,value=update(params,opt_state,batch,jax.random.fold_in(jax.random.PRNGKey(42),i))
                v=float(value)
                if not np.isfinite(v):raise FloatingPointError(f'Loss at microbatch {i}: {v}')
                if (i+1)%accum==0:
                    step=(i+1)//accum
                    if step==1 or step%20==0:print('STEP',step,'loss',v,flush=True)
                    if step%1000==0:
                        temp=resume.with_suffix('.tmp')
                        temp.write_bytes(serialization.to_bytes((i+1,params,opt_state)));temp.replace(resume)
    finally:
        if reader.poll() is None:
            reader.terminate()
            try:reader.wait(timeout=20)
            except subprocess.TimeoutExpired:reader.kill();reader.wait()
    temp=dest/'weights.tmp.npz'
    np.savez(temp,**{'/'.join(k):np.asarray(v) for k,v in flatten_dict(params).items()})
    with np.load(temp) as z:
        assert len(z.files)==len(groups) and all(np.isfinite(z[k]).all() for k in z)
    temp.replace(final)
    (dest/'complete.json').write_text(json.dumps(receipt))
if __name__=='__main__':main()
