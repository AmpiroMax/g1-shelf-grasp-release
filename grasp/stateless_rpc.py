"""Preserve clock acknowledgements locally during expert control of the memoryless residual actor."""
from pathlib import Path


def active(out, recorder, memory):
    block = Path(out).resolve().parents[1]
    expected = Path('/run/user/1008/groot_pose_reward100_20261204/ppo')
    return (memory != '1' and block.parent == expected and Path(recorder).resolve().parents[1] == expected
            and block.name.startswith('update_') and block.name[7:].isdigit() and int(block.name[7:])+1 >= 1)


def dispatch(requests, send):
    decisions = [r for r in requests if not r['observe_only']]
    iterator = iter(send(decisions) if decisions else ())
    replies = []
    for req in requests:
        if req['observe_only']:
            replies.append(dict(ok=True, observed=True, history_index=req['history_index']))
        else:
            replies.append(next(iterator))
    if next(iterator,None) is not None:
        raise ValueError('Unexpected extra policy reply')
    return replies
