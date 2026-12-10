"""Cap shelf-supported pulls in a set of unique demonstration trajectories."""
import json
from pathlib import Path
import numpy as np

EXAMPLE = 'e2791448ef0dd82517c80f5ef6e05b3bd25963abeb59f3b10942261145e3dbb1'

def edge_pull(physics, planned_slide=False):
    # Conservative training label only. Every deliberate slide counts. Also count
    # unplanned withdrawals of at least 3 cm before the object root rises 2 cm.
    if planned_slide:
        return True
    xyz = physics[:,:3]
    raised = np.flatnonzero(xyz[:,2] > xyz[0,2]+.02)
    end = raised[0] if len(raised) else len(xyz)
    return bool(np.any(xyz[0,0]-xyz[:end,0] >= .03))

def limit(rows):
    direct, pulled = [], []
    for row in rows:
        if type(row.get('edge_pull')) is not bool:
            raise ValueError(f"Missing edge-pull label for {row['sha256']}")
        (pulled if row['edge_pull'] else direct).append(row)
    pulled.sort(key=lambda r:(r['sha256'] != EXAMPLE, r['sha256']))
    # E / (D+E) <= 1/20, hence 19E <= D.
    return direct + pulled[:len(direct)//19]

def selected_dense(root):
    rows=[]
    for row in map(json.loads,(root/'manifest.jsonl').read_text().splitlines()):
        draw=(root/row['scene']).parent
        profile=json.loads((draw/'provenance.json').read_text())
        with np.load(root/row['file'],allow_pickle=False) as data:
            row['edge_pull']=edge_pull(data['physics50'],profile.get('slide', False))
        rows.append(row)
    return limit(rows)

if __name__=='__main__':
    root=Path(__file__).resolve().parent/'dense'
    rows=selected_dense(root)
    path=root/'sft_candidates.jsonl'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    tmp.replace(path)
    print(f"{sum(r['edge_pull'] for r in rows)} / {len(rows)} edge pulls")
