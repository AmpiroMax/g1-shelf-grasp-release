"""Feed all density students the collection camera raster and verify the action clock."""
import json
import os
import pickle
import time
from pathlib import Path

import eval_octo_recorder as rec
import numpy as np
from rpc import RpcClient


def main():
    args = rec.args
    assert args.paired_eval and args.vla_port and not args.label_port
    assert args.render_every == 2 and args.vla_exec == 4 and tuple(args.save_hw) == (240, 320)
    original_images = rec.Probe.images
    original_call = RpcClient.call
    out = Path(args.out)
    from actor_replicas import select_port
    args.vla_port, predictor_index = select_port(out, args.vla_port)
    counts = [0]*args.num_envs
    warm_ticks = [[] for _ in counts]
    decision_ticks = [[] for _ in counts]
    views = ('head','wrist_right','wrist_left')

    def images(probe, indices, hw=None):
        # Use the same area sampler as the training recorder, before model-specific transforms.
        return original_images(probe, indices, args.save_hw)

    if not __debug__:
        raise RuntimeError('Orion requires recorder assertions enabled')
    if os.environ.get('SHELF_ORION_BATCH') != '8' or args.adjacent_history or args.label_port:
        raise ValueError('Grouped Orion training requires width 8 and current RGB triplets only')
    rpc_stats = dict(predictor=predictor_index, calls=0, requests=0, max_bytes=0, seconds=0.)

    def validate_request(request):
        replica, chunk = divmod(request['seed']-args.policy_seed, 1_000_000)
        assert 0 <= replica < len(counts) and chunk == counts[replica]
        assert request['instruction'] == args.instruction
        current = dict(request['images'])
        assert len(request['images']) == 3 and set(current) == set(views)
        for image in current.values():
            assert image.shape == (240,320,3) and image.dtype == np.uint8
        state = rec.L.state_from_proprio(request['proprio'])
        assert state.shape == (22,) and np.isfinite(state).all()
        if args.adjacent_history:
            previous = request['previous']
            assert (previous is None) == (chunk == 0)
            if previous is not None:
                assert previous['tick'] == chunk*8-2
        return replica, chunk, current, state

    def validate_reply(request, ctx, reply):
        replica, chunk, current, state = ctx
        tick = request['physics_tick']
        if request['observe_only']:
            assert reply['observed'] and 'chunk' not in reply
            assert reply['history_index'] == len(warm_ticks[replica])
            warm_ticks[replica].append(tick)
            return reply
        decision_ticks[replica].append(tick)
        assert request['history_index'] == len(warm_ticks[replica]) + chunk
        assert reply['hz'] == 25 and reply['seed'] == request['seed']
        commands = []
        for key, width in [('right_arm_q',7), ('fig6d_right',6)]:
            values = np.asarray(reply['chunk'][key], dtype=np.float32)
            assert values.ndim == 2 and values.shape[0] >= 4 and values.shape[1] == width
            assert np.isfinite(values[:4]).all()
            commands.append(values[:4])
        if chunk == 0:
            np.savez_compressed(out/f'first_observation_{replica}.npz', state=state, **current,
                                action=np.concatenate(commands,axis=1), seed=request['seed'])
        counts[replica] += 1
        return reply

    from recorder_rgb import start as start_gif_rgb
    gif_rgb_capture = start_gif_rgb(out, args.policy_seed)
    rec.Probe.images = images

    class PayloadSize:
        def __init__(self):
            self.size = 0

        def write(self, data):
            self.size += memoryview(data).nbytes
            if self.size > 8 * 1024**2:
                raise ValueError('Orion RPC exceeds 8 MiB')

    from stateless_rpc import active, dispatch
    bypass = active(out, __file__, os.getenv('GROOT_MEMORY_TRAIN'))
    rpc_stats.update(local_observations=0, local_observation_mode=bypass)

    def send_group(client, requests):
        envelope = {'shelf_requests': requests}
        meter = PayloadSize()
        pickle.Pickler(meter, protocol=pickle.HIGHEST_PROTOCOL).dump(envelope)
        began = time.monotonic()
        result = original_call(client, envelope)
        rpc_stats['seconds'] += time.monotonic() - began
        rpc_stats['calls'] += 1
        rpc_stats['requests'] += len(requests)
        rpc_stats['max_bytes'] = max(rpc_stats['max_bytes'], meter.size)
        replies = result.get('replies')
        if not isinstance(replies, list) or len(replies) != len(requests):
            raise ValueError('Actor reply count differs from request count')
        return replies

    def call_actor_group(client, pending):
        for start in range(0, len(pending), 8):
            group = pending[start:start + 8]
            replicas = [int(i) for i, req in group]
            if len(set(replicas)) != len(replicas):
                raise ValueError('Two frames from the same replica in one actor call')
            contexts = []
            for i, req in group:
                ctx = validate_request(req)
                if ctx[0] != i or tuple(req['history_episode']) != (args.seed, args.policy_seed, i, 0):
                    raise ValueError('Actor request/replica mismatch')
                if req['history_index'] != len(warm_ticks[i]) + counts[i]:
                    raise ValueError('Actor history gap before RPC')
                contexts.append(ctx)
            requests = [req for _, req in group]
            if bypass:
                rpc_stats['local_observations'] += sum(bool(r['observe_only']) for r in requests)
                replies = dispatch(requests, lambda subset: send_group(client, subset))
            else:
                replies = send_group(client, requests)
            for (i, request), ctx, reply in zip(group, contexts, replies):
                if not isinstance(reply, dict) or reply.get('ok') is not True:
                    raise ValueError('Invalid per-replica actor reply')
                validated = validate_reply(request, ctx, reply)
                if gif_rgb_capture is not None:
                    gif_rgb_capture.observe(i, request, ctx[2])
                yield i, request, validated

    rec.call_actor_group = call_actor_group
    rec.main()
    attempts = [json.loads(line) for line in (out/'attempts.jsonl').read_text().splitlines()]
    assert len(attempts) == len(counts)
    for a in attempts:
        i = a['env']
        cut = a['cut']
        assert warm_ticks[i] == list(range(cut % 8, min(cut,a['steps']), 8))
        assert decision_ticks[i] == list(range(cut, a['steps'], 8))
        assert a['env_episode'] == 0 and counts[a['env']] == (max(0,a['steps']-a['cut'])+7)//8
    (out/'input_check.json').write_text(json.dumps(dict(camera_hw=args.save_hw,
        action_hz=25, control_hz=50, actions_per_request=4, actor_rpc=rpc_stats, requests=counts, warm_ticks=warm_ticks, decision_ticks=decision_ticks,
        previous_frame=bool(args.adjacent_history), instruction=args.instruction)))
    if gif_rgb_capture is not None:
        try:
            gif_rgb_capture.finish(attempts, warm_ticks, decision_ticks)
        except Exception as exc:
            print(f'GIF RGB finalize: {exc}',flush=True)
    print('VERIFIED visual interface', counts, flush=True)


if __name__ == '__main__':
    main()
    rec.app.close()
