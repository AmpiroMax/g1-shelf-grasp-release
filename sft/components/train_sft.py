"""Train on verified strict demonstrations. The original all-attempts ablation is opt-in."""
import argparse
from bisect import bisect_right
from functools import lru_cache
from io import BytesIO
import hashlib, json, os, shutil, sys, tarfile
from pathlib import Path
import av, cv2, numpy as np, torch
from torch.utils.data import DataLoader, Dataset
from wrist_view import PROFILE, upright_right
from sft_selection import read_selection, read_matched, read_release, verify_bytes
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

ROOT = Path(__file__).resolve().parent
PRODUCTS = ('cola', 'nutella', 'barilla', 'oreo', 'havregryn', 'milk')
ROLES=('head','wrist_right','wrist_left')
ARCHIVE={}

class Frames(Dataset):
    def __init__(self, stamps, horizon, first_only=False, selected=None, root=ROOT):
        self.horizon=horizon
        self.upright = selected is not None
        self.paths=[]; self.ends=[]; self.tasks=[]
        n=0
        if selected is None:
            rows = []
            for stamp in stamps:
                draw = stamp.parent/json.loads(stamp.read_text())['draw']
                entries = (draw/'episodes.jsonl').read_text().splitlines()
                for line in entries[:1] if first_only else entries:
                    row = json.loads(line)
                    rows.append((draw/'episodes'/row['file'], row))
        else:
            rows = [(root/path, row) for path,row in selected.items()]
        for path,row in rows:
            self.paths.append(path)
            self.tasks.append(row['instruction'])
            n += row['frames']
            self.ends.append(n)

    def __len__(self):return self.ends[-1]

    @staticmethod
    @lru_cache(maxsize=12)
    def load(path):
        with np.load(BytesIO(ARCHIVE[path]) if path in ARCHIVE else path,allow_pickle=False) as z:
            if 'mp4_head_right_left' in z:
                video=z['mp4_head_right_left'].tobytes()
            else:
                video=[(z['jpeg_'+r], z['offset_'+r]) for r in ROLES]
            return z['state'], z['action'], video

    def __getitem__(self,index):
        ep=bisect_right(self.ends,index)
        t=index-(self.ends[ep-1] if ep else 0)
        state,act,video=self.load(self.paths[ep])
        if isinstance(video,bytes):
            with av.open(BytesIO(video)) as c:
                stream=c.streams.video[0];stream.codec_context.thread_count=1
                pts=int(round(t/float(stream.time_base)/25))
                c.seek(pts,stream=stream)
                img=next(f for f in c.decode(stream) if f.pts==pts).to_ndarray(format='rgb24')
                cams=np.split(img,3,axis=1)
        else:
            cams=[cv2.imdecode(buf[off[t]:off[t+1]],cv2.IMREAD_COLOR)[:,:,::-1] for buf,off in video]
        times=t+np.arange(self.horizon)
        a=act[np.minimum(times,len(act)-1)]
        row={'observation.state':torch.from_numpy(state[t]),'action':torch.from_numpy(a),
             'action_is_pad':torch.from_numpy(times>=len(act)), 'task':self.tasks[ep]}
        for r,im in zip(ROLES,cams):
            if im.shape[:2] != (240,320): im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
            if self.upright and r=='wrist_right':
                im=upright_right(im, *im.shape[:2])
            row['observation.images.'+r]=torch.from_numpy(np.ascontiguousarray(im.transpose(2,0,1))).float().div_(255)
        return row

def save_model(policy,base,dest,upright):
    tmp=dest.with_name(dest.name+'.writing')
    tmp.mkdir(parents=True,exist_ok=True)
    for src in base.iterdir():
        if src.name not in ('model.safetensors','config.json') and not (tmp/src.name).exists():
            if src.is_dir():shutil.copytree(src,tmp/src.name)
            else:shutil.copy2(src,tmp/src.name)
    policy.save_pretrained(tmp)
    assert (tmp/'model.safetensors').stat().st_size>1_000_000
    if upright:(tmp/'shelf_camera_profile.txt').write_text(PROFILE + '\n')
    tmp.rename(dest)

def train(args):
    legacy = getattr(args, 'all_attempts_ablation', False)
    layout = getattr(args,'matched_layout',None)
    if layout and legacy:
        raise ValueError('Choose one dataset')
    deadline = getattr(args, 'matched_manifest', None)
    root = Path(getattr(args, 'dataset_root', None) or ROOT)
    manifest_path = deadline or ROOT/'matched/manifest.jsonl'
    products = tuple(getattr(args, 'products', None) or PRODUCTS)
    if args.frozen_release:
        selected = read_release(root, products, layout, manifest_path)
    elif layout:
        selected = read_matched(root, products, layout, manifest_path, partial=bool(deadline))
    else:
        selected = None if legacy else read_selection(ROOT, products)
    initialization = getattr(args, 'initialization', None)
    base = getattr(args, 'processor', None)
    if initialization is None or base is None:
        study, = (Path.home()/'grasp_out').glob('retail_coherent_bank_20261124.*')
        base = base or study/'weights/dense/checkpoints/030000/pretrained_model'
        initialization = initialization or (study/'init' if layout else base)
    stamps=sorted((ROOT/'corpus').glob('*/wave_*/complete.json'))
    if args.smoke and args.stream:
        stamps=[s for s in stamps if (s.parent/'archived.json').is_file() and s.parent.name=='wave_000']
    if not args.smoke and legacy:
        assert {s.parent.relative_to(ROOT/'corpus').as_posix() for s in stamps}=={
            f'{k}/wave_{i:03d}' for k in products for i in range(32)}
    torch.manual_seed(42);torch.set_num_threads(1);cv2.setNumThreads(0)
    model=SmolVLAPolicy.from_pretrained(str(initialization)).to('cuda').train()
    pre,_=make_pre_post_processors(model.config,pretrained_path=str(base),
        preprocessor_overrides={'device_processor':{'device':'cuda'}})
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=model.config.optimizer_lr,betas=tuple(model.config.optimizer_betas),
        eps=model.config.optimizer_eps,weight_decay=model.config.optimizer_weight_decay)
    ds=Frames(stamps,model.config.chunk_size,first_only=args.smoke and args.stream and legacy,selected=selected,root=root)
    if selected is not None and {p.relative_to(root) for p in ds.paths} != set(selected):
        raise ValueError("Strict manifest differs from available corpus")
    if args.stream:
        expected={root/path:row['sha256'] for path,row in selected.items()} if selected else {}
        if legacy:
            for stamp in stamps:
                receipt=json.loads((stamp.parent/'archived.json').read_text())
                for name,digest in receipt['files'].items():
                    path=stamp.parent/receipt['draw']/'episodes'/name
                    if not args.smoke or path in ds.paths:
                        expected[path]=digest
        with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as tar:
            for member in tar:
                path=root/member.name
                assert member.isfile() and path in expected and path not in ARCHIVE
                data=tar.extractfile(member).read()
                assert hashlib.sha256(data).hexdigest()==expected[path]
                ARCHIVE[path]=data
        assert set(ARCHIVE)==set(ds.paths)
    elif selected is not None:
        for path in ds.paths:
            data = ARCHIVE[path] if path in ARCHIVE else path.read_bytes()
            verify_bytes(data, selected[path.relative_to(root)]['sha256'], path)
    generator=torch.Generator()
    loader=DataLoader(ds,batch_size=args.batch,shuffle=True,num_workers=args.workers,generator=generator,
        persistent_workers=args.workers>0,pin_memory=True)
    run_name = 'sft' if legacy else 'sft_strict'
    if layout:run_name='sft_matched_'+layout
    output = Path(getattr(args,'output_root',None) or ROOT)
    dest=output/'weights'/run_name;dest.parent.mkdir(parents=True,exist_ok=True)
    assert args.smoke or not dest.exists()
    manifest_id=hashlib.sha256(manifest_path.read_bytes()).hexdigest() if layout else None
    manifest={'training_set': 'all_attempts_ablation' if legacy else 'verified_strict', 'episodes':len(ds.paths),'frames':len(ds),'steps':args.steps,'seed':42,
        'checkpoint':str(initialization),'processor':str(base),'matched_layout':layout,'batch_size':args.batch,'normalization':'unchanged from input SmolVLA',
        'input_files':[str(p.relative_to(root)) for p in ds.paths],'trainable_parameters':sum(p.numel() for p in params),
        'dtype':'bf16_autocast' if getattr(args,'bf16',False) else 'native'}
    if not args.smoke:
        manifest['manifest_sha256'] = manifest_id
        manifest['products'] = products
        for field,path in [('initialization_sha256',Path(initialization)/'model.safetensors'),
                           ('preprocessor_sha256',Path(base)/'policy_preprocessor.json')]:
            with path.open('rb') as stream:
                manifest[field]=hashlib.file_digest(stream,'sha256').hexdigest()
        (output/(run_name+'_profile.json')).write_text(json.dumps(manifest))
    print('Training',len(ds.paths),len(ds),'parameters',manifest['trainable_parameters'],flush=True)
    state_dir = Path(getattr(args,'state_dir',None) or output)
    state_dir.mkdir(exist_ok=True,parents=True)
    state_file=state_dir/(run_name+'_resume.pt')
    start=0
    named={k:v for k,v in model.named_parameters() if v.requires_grad}
    if state_file.exists() and not args.smoke:
        saved=torch.load(state_file,map_location='cpu',weights_only=True)
        if layout and saved.get('manifest_id')!=manifest_id:raise ValueError('Resume manifest differs')
        assert saved['episodes']==len(ds.paths) and saved['frames']==len(ds) and saved['batch']==args.batch
        assert set(named)==set(saved['weights'])
        with torch.no_grad():
            for k,v in named.items():v.copy_(saved['weights'][k])
        opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['gpu_rng']);start=saved['step'];del saved
    def batches(epoch):
        generator.manual_seed(51042+epoch)
        return iter(loader)
    it=batches(start//len(loader))
    for _ in range(start%len(loader)):next(it)
    for i in range(start,args.steps):
        if i!=start and i%len(loader)==0:it=batches(i//len(loader))
        raw=next(it)
        batch=pre(raw)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=getattr(args,'bf16',False)):
            loss,_=model(batch)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,model.config.optimizer_grad_clip_norm,error_if_nonfinite=True)
        opt.step()
        if i%50==0:print(i+1,float(loss.detach()),float(norm),flush=True)
        if not args.smoke and (i+1)%getattr(args,'resume_every',2500)==0:
            tmp=state_file.with_suffix('.partial')
            torch.save(dict(manifest_id=manifest_id,step=i+1,episodes=len(ds.paths),frames=len(ds),batch=args.batch,
                weights={k:v.detach().cpu() for k,v in named.items()}, optimizer=opt.state_dict(),
                cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),tmp)
            tmp.replace(state_file)
    if not args.smoke:save_model(model,base,dest,not legacy)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=30000);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--smoke',action='store_true')
    p.add_argument('--matched-layout',choices=['crowded','loose','single','mix','crowded_single'])
    p.add_argument('--matched-manifest',type=Path)
    p.add_argument('--frozen-release',action='store_true')
    p.add_argument('--dataset-root',type=Path)
    p.add_argument('--initialization',type=Path)
    p.add_argument('--processor',type=Path)
    p.add_argument('--products',nargs='+',choices=PRODUCTS)
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--resume-every',type=int,default=2500)
    p.add_argument('--state-dir',type=Path)
    p.add_argument('--output-root',type=Path)
    p.add_argument('--stream',action='store_true')
    p.add_argument('--all-attempts-ablation',action='store_true',help='Reproduce the historical all-attempts baseline')
    train(p.parse_args())
