"""Save the observation identity and first command of each autonomous lane."""
import hashlib
import json
from pathlib import Path
import numpy as np


def write(folder,lane,request,reply):
    if request['physics_tick']!=0:
        return
    def as_json(value):
        return np.asarray(value).tolist()
    def cameras(observation):
        return {name:dict(shape=list(view.shape),dtype=str(view.dtype),
                          sha256=hashlib.sha256(np.ascontiguousarray(view).tobytes()).hexdigest())
                for name,view in observation['images']}
    prior=request.get('previous')
    content=dict(cameras=cameras(request),previous=cameras(prior) if prior else None,
                 proprio=request['proprio'],instruction=request['instruction'],seed=request['seed'],
                 chunk=reply['chunk'],episode=request['history_episode'])
    path=Path(folder)/f'first_input_{lane:02}.json'
    if path.exists():
        raise ValueError(f'Unexpected repeated start of lane {lane}')
    # Keep one exact three-camera request per visual-policy test cell for paired offline inference.
    if lane == 0 and Path(folder).parents[2].name.startswith(('octo-','groot-','smol-')) and prior is None:
        images_path=path.with_name('first_cameras_00.npz')
        tmp=images_path.with_suffix('.partial')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, **dict(request['images']))
        tmp.replace(images_path)
        content['camera_file']=images_path.name
    path.write_text(json.dumps(content,default=as_json,ensure_ascii=False))
