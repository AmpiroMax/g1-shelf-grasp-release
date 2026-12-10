"""Конфиг модальностей GR00T N1.7 для нового воплощения «G1 + Inspire» (тег NEW_EMBODIMENT).

Набор камер/полей state/action берётся из JSON-маппинга (переменная окружения G1_FT_MAP, по умолчанию
vla/finetune/maps/g1_right_7f.json) -- тот же файл, по которому конвертер собрал датасет.
Подключается через --modality-config-path этого файла (launch_finetune_local.py, gr00t/data/stats.py).

Для g1_right_7f: камеры head + wrist_right + wrist_left (текущий кадр), state = right_arm 7 + right_hand fig6d 6
+ right_ee 9 (xyz + rot6d в системе таза), action на 16 шагов @25 Гц = right_arm (RELATIVE к state, как в
посттрейне NVIDIA ApplePnP на G1) + right_hand fig6d (ABSOLUTE).
"""
import json
import os
from pathlib import Path

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

MAP_PATH = Path(os.environ.get("G1_FT_MAP") or Path(__file__).resolve().parents[1] / "maps" / "g1_right_7f.json")
MAP = json.loads(MAP_PATH.read_text())
G = MAP.get("groot", {})
LANGUAGE_KEY = "annotation.human.task_description"


def _action_cfg(a):
    rel = a.get("rep", "absolute") == "relative"
    return ActionConfig(rep=ActionRepresentation.RELATIVE if rel else ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF, format=ActionFormat.DEFAULT,
                        state_key=a.get("state_key", a["name"]) if rel else None)


config = {
    "video": ModalityConfig(delta_indices=list(G.get("video_delta_indices", [0])), modality_keys=list(MAP["cameras"])),
    "state": ModalityConfig(delta_indices=[0], modality_keys=[s["name"] for s in MAP["state"]]),
    "action": ModalityConfig(delta_indices=list(range(int(G.get("action_horizon", 16)))),
                             modality_keys=[a["name"] for a in MAP["action"]],
                             action_configs=[_action_cfg(a) for a in MAP["action"]]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=[LANGUAGE_KEY]),
}

# register_modality_config падает на повторной регистрации -- перерегистрируем (повторный импорт в том же процессе)
MODALITY_CONFIGS.pop(EmbodimentTag.NEW_EMBODIMENT.value, None)
register_modality_config(config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
