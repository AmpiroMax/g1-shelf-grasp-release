"""Canonical right-wrist observation for shelf policies, from raw Isaac RGB."""
import numpy as np
from PIL import Image

PROFILE = 'right_wrist_ccw90_letterbox_v1'

def upright_right(raw, height=240, width=320):
    rotated = np.rot90(np.asarray(raw), 1)
    h, w = rotated.shape[:2]
    factor = min(height/h, width/w)
    size = (max(1, round(w*factor)), max(1, round(h*factor)))
    image = Image.fromarray(rotated).resize(size, Image.Resampling.BOX)
    canvas = np.zeros((height, width, 3), np.uint8)
    x, y = (width-size[0])//2, (height-size[1])//2
    canvas[y:y+size[1], x:x+size[0]] = np.asarray(image)
    return canvas
