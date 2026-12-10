"""Construct a single shelf target or three neighboring copies at a nominal surface gap."""
import copy

GAPS = {"single": None, "loose": .060, "crowded": .012}

def task_scene(scene, level):
    gap=GAPS[level]
    target = scene['target']
    # Identical orientation for the three copies. Rotated plan-view bounding
    # boxes set the gap between neighboring surfaces before physics settling.
    from math import cos, sin
    x, y, z = target['pos']
    w, d, _ = target['dims']
    a = target['yaw']
    along_x = abs(cos(a))*w + abs(sin(a))*d
    along_y = abs(sin(a))*w + abs(cos(a))*d
    m = copy.deepcopy(scene)
    neighbors = []
    if gap is not None:
        for role, dx, dy in [('left', 0, along_y+gap), ('right', 0, -along_y-gap), ('back', along_x+gap, 0)]:
            actor = copy.deepcopy(target)
            actor.update(entity=target['entity']+'_'+role, pos=[x+dx,y+dy,z])
            neighbors.append(actor)
    m['neighbors'] = neighbors
    return m
