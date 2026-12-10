"""Layout sizes and input contract of the exported shelf training views."""

import json


LAYOUT_SIZES = {"crowded": 3000, "loose": 3000, "single": 3000, "crowded_single": 6000, "mix": 9000}


def read_view(path, *, allow_partial):
    receipt = json.loads((path / "queue_data.json").read_text())
    if receipt["camera"] != "right_wrist_ccw90_letterbox_v1":
        raise ValueError("The training view uses a different wrist camera transform")
    if not allow_partial and receipt["episodes"] != LAYOUT_SIZES[receipt["layout"]]:
        raise ValueError("The chosen training view is incomplete")
    return receipt
