"""Plain single-request predictor transport with the same reset and physical traces as the PPO evaluator."""
import json,os
from pathlib import Path
import numpy as np
import eval_octo_recorder as rec
def calls(client,pending):
    for i,req in pending:
        assert not req['observe_only'] and all(im.shape==(240,320,3) for _,im in req['images'])
        rep=client.call(req)
        assert rep['ok'] and rep['hz']==25
        for key,width in [('right_arm_q',7),('fig6d_right',6)]:
            a=np.asarray(rep['chunk'][key])
            assert a.shape[0]>=4 and a.shape[1]==width and np.isfinite(a).all()
        if req["physics_tick"]==0:
            from first_policy_input import write
            write(rec.args.out,i,req,rep)
        yield i,req,rep
rec.call_actor_group=calls
original=rec.Probe.images
rec.Probe.images=lambda self,ids,hw=None:original(self,ids,rec.args.save_hw)
rec.main()
import sys,os
sys.stdout.flush();sys.stderr.flush();os._exit(0)
