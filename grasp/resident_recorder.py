"""Reuse the SKU's authored scene, simulation context and all camera sensors across rollout rounds."""
import hashlib
import json
import os
from pathlib import Path
import time
import density_visual_recorder as density
rec=density.rec


def main():
    owner=int(os.environ["SHELF_RESIDENT_OWNER"])
    ctl=Path(os.environ["SHELF_RESIDENT_CTL"])
    create=rec.build_env
    original_images=rec.Probe.images
    world=None
    signature=None
    previous=None
    native_close=None
    visits=0
    def reuse(exp):
        nonlocal world,native_close,signature
        desc=dict(exp)
        scene=Path(desc["scene_manifest"])
        desc["scene_manifest"]=hashlib.sha256(scene.read_bytes()).hexdigest()
        key=(json.dumps(desc,sort_keys=True),rec.args.num_envs,rec.args.set,rec.args.device)
        if world is None:
            if Path(rec.args.out).name == 'oreo':
                profile = json.loads((Path(__file__).resolve().parents[2]/'setup/oreo_world_limit/profile.json').read_bytes())
                origin = Path(profile['origin'])
                reference = origin/'settled.json'
                assert hashlib.sha256(reference.read_bytes()).hexdigest() == profile['settled_sha256']
                episode_seed = rec.args.seed
                try:
                    rec.args.seed = profile['seed']
                    world = create(exp)
                finally:
                    rec.args.seed = episode_seed
                env, cfg = world
                expected = json.loads(reference.read_bytes())
                assert [n['entity'] for n in cfg._manifest['neighbors']] == expected['neighbor_ids']
                assert cfg._manifest['target']['entity'] == expected['target_id']
                # Reuse the physical reference captured before PPO's first interaction.
                # The standard seeded reset below writes the poses and zero velocities.
                with rec.torch.inference_mode():
                    env._canon_nbr.copy_(env._canon_nbr.new_tensor(expected['neighbor_pos_quat']))
                    env._canon_item[:,:3].copy_(env._canon_item.new_tensor(expected['target_xyz']))
                    env._settle_z.copy_(env._canon_item[:,2])
            else:
                world=create(exp)
            signature=key
            native_close=world[0].close
            world[0].close=lambda: None
        elif signature!=key: raise ValueError("A different scene was sent to an existing Kit world")
        world[1].scene_manifest=str(scene)
        world[0]._resident_visit_number=visits+1
        return world
    rec.build_env=reuse
    try:
        while Path(f"/proc/{owner}/cmdline").exists():
            path=ctl/"job.json"
            if not path.exists():
                time.sleep(.1)
                continue
            job=json.loads(path.read_bytes())
            if job["out"]==previous:
                time.sleep(.1)
                continue
            previous=job["out"]
            rec.args=rec.ap.parse_args(job["args"])
            rec.args.enable_cameras=True
            assert rec.args.paired_eval and rec.args.num_envs==8 and rec.args.headless
            out=Path(rec.args.out)
            rec.play=rec.Replay(out)
            rec.cuts=[r["cut"] for r in rec.play.rows]
            if world:
                # The recorder starts its observation clock at tick zero. Isaac uses
                # this counter modulo render_interval to schedule camera frames.
                # Realign the render clock before the seeded reset and warm renders.
                env=world[0]
                interval=env.cfg.sim.render_interval
                env._sim_step_counter += (-env._sim_step_counter) % interval
                if hasattr(world[0],"_phase_recorder"): del world[0]._phase_recorder
                world[0]._record_box_gates=False
                # Full seeded physical reset happens inside rec.main for every replica.
                # Cameras remain live; render the fresh reset before the first observation.
            rec.Probe.images=original_images
            print(f"Starting resident visit {visits+1} {out}",flush=True)
            if visits:
                # The previous rollout allocated gate and state tensors under inference mode.
                with rec.torch.inference_mode():
                    density.main()
            else:
                density.main()
            visits+=1
            env=world[0]
            cameras=[id(env.scene[f"cam_{role}"]) for role in rec.ROLES]
            receipt=dict(pid=os.getpid(),world=id(env),cameras=cameras,visit=visits,out=str(out))
            temp=out/"resident_complete.tmp"
            temp.write_text(json.dumps(receipt));temp.replace(out/"resident_complete.json")
    except BaseException:
        import traceback
        (ctl/"error.log").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        if native_close: native_close()
        rec.app.close()


if __name__=="__main__":main()
