"""Read two observation frames and four future actions from one selected G1 training layout."""
import argparse
from bisect import bisect_right
from functools import lru_cache
import io
import json
from pathlib import Path
import struct
import cv2
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer


class LayoutWindows(torch.utils.data.Dataset):
    cameras=(("head","image_primary",256),("wrist_right","image_wrist",128),("wrist_left","image_left",128))

    def __init__(self,study,branch,runtime):
        read=lambda p:json.loads(p.read_bytes())
        self.root=Path(read(study/"data_view.json")["root"])
        self.info=read(self.root/"meta/info.json")
        self.episodes=list(map(json.loads,(self.root/"meta/episodes.jsonl").read_bytes().splitlines()))
        ids=read(study/"matching.json")["branches"][branch]
        assert ids==[ep["episode_index"] for ep in self.episodes]==list(range(len(self.episodes)))
        self.ends=np.cumsum([r["length"] for r in self.episodes])
        self.stats={k:(np.asarray(r["mean"],np.float32),np.maximum(1e-6,np.asarray(r["std"],np.float32)))
                    for k,r in read(self.root/"meta/stats.json").items() if k in ("observation.state","action")}
        cfg=read(runtime/"g1_model_config.json")["text_processor"]["kwargs"]
        tok=AutoTokenizer.from_pretrained(cfg["tokenizer_name"],local_files_only=True)
        self.tokens={s:tok(s,**cfg["tokenizer_kwargs"]) for s in {e["tasks"][0] for e in self.episodes}}
        with np.load(runtime/"g1_reference_batch.npz") as batch:
            self.task={k:batch[k][0] for k in batch if k.startswith("task/") and not k.startswith("task/language_instruction/")}

    def __len__(self):return int(self.ends[-1])

    def path(self,pattern,ep,**kw):
        return self.root/pattern.format(episode_chunk=ep//self.info["chunks_size"],episode_index=ep,**kw)

    @lru_cache(maxsize=32)
    def states(self,ep):
        t=pq.read_table(self.path(self.info["data_path"],ep),columns=["observation.state","action"])
        return tuple(np.asarray(t[k].to_pylist(),np.float32) for k in ("observation.state","action"))

    def pixels(self,ep,ids,role,size):
        path=self.path(self.info["video_path"],ep,video_key="observation.images."+role)
        cap=cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():raise OSError(path)
            if ids[0] and not cap.set(cv2.CAP_PROP_POS_FRAMES,int(ids[0])):raise ValueError(path)
            frames=[]
            for j,i in enumerate(ids):
                if j and ids[j-1]==i:frames.append(frames[-1]);continue
                ok,bgr=cap.read()
                if not ok or bgr.shape!=(240,320,3):raise ValueError((path,i))
                frames.append(np.asarray(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).resize((size,size),Image.Resampling.BILINEAR)))
            return np.stack(frames)
        finally:cap.release()

    def __getitem__(self,index):
        ep=bisect_right(self.ends,index)
        t=int(index-(self.ends[ep-1] if ep else 0))
        state,action=self.states(ep)
        n=self.episodes[ep]["length"];assert len(state)==len(action)==n
        obs=np.maximum([t-1,t],0);valid=np.array([t>0,True])
        ticks=t+np.arange(-1,4); usable=(ticks>=0)&(ticks<n)
        mask=np.stack((usable[:4],usable[1:]))
        result=dict(self.task)
        result["observation/timestep_pad_mask"]=valid
        for role,name,size in self.cameras:
            result["observation/"+name]=self.pixels(ep,obs,role,size)
            result["observation/pad_mask_dict/"+name]=valid
        result["observation/pad_mask_dict/proprio"]=valid
        mu,sd=self.stats["observation.state"];result["observation/proprio"]=(state[obs]-mu)/sd
        mu,sd=self.stats["action"];actions=(action[np.clip(ticks,0,n-1)]-mu)/sd
        result["action"]=np.stack((actions[:4],actions[1:]))
        result["action_mask"]=np.broadcast_to(mask[:,:,None],(2,4,13)).copy()
        for k,v in self.tokens[self.episodes[ep]["tasks"][0]].items():
            if k in ("input_ids","attention_mask"): result["task/language_instruction/"+k]=v[0]
        return result


def main():
    parser=argparse.ArgumentParser()
    for key in ("study","branch","octo"):parser.add_argument(key)
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--skip-batches",type=int,default=0)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--stream",type=Path)
    a=parser.parse_args()
    cv2.setNumThreads(1)
    data=LayoutWindows(Path(a.study),a.branch,Path(a.octo))
    if a.probe:
        first,last=data[0],data[len(data)-1]
        assert first["observation/timestep_pad_mask"].tolist()==[False,True]
        assert last["action_mask"][1,:,0].tolist()==[True,False,False,False]
        assert first["action"].shape==(2,4,13) and np.isfinite(last["action"]).all()
        print("Verified",len(data),"frames,",len(data.tokens),"commands",flush=True);return
    per_epoch=len(data)//a.batch
    epoch,offset=divmod(a.skip_batches,per_epoch)
    with a.stream.open("wb") as stream:
        while True:
            generator=torch.Generator().manual_seed(42+epoch)
            ids=torch.randperm(len(data),generator=generator)[offset*a.batch:per_epoch*a.batch].tolist()
            for batch in torch.utils.data.DataLoader(data,batch_size=a.batch,sampler=ids,num_workers=2,prefetch_factor=1,drop_last=True):
                buffer=io.BytesIO()
                np.savez(buffer,**{k:v.numpy() for k,v in batch.items()})
                payload=buffer.getbuffer()
                stream.write(struct.pack(">Q",len(payload)));stream.write(payload);stream.flush()
            epoch+=1;offset=0


if __name__=="__main__":main()
