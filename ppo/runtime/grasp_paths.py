"""Все внешние пути проекта в одном месте.

Значения берутся из переменных окружения (удобно задавать через env.sh), иначе
используются значения по умолчанию ниже. Переменные также выставляются в
os.environ, поэтому пути вида ``${RBM_ROOT}/assets_usd/...`` внутри json-манифестов
раскрываются при чтении через ``jload``/``jloads``.
"""
import json
import os
import sys
from pathlib import Path

GRASP_ROOT = Path(__file__).resolve().parents[1]        # корень проекта (g1_shelf_grasp)
_HOME = Path.home()


def _p(var: str, default) -> Path:
    v = os.environ.get(var)
    p = Path(v).expanduser() if v else Path(default)
    os.environ[var] = str(p)
    return p


GRASP_ROOT = _p("GRASP_ROOT", GRASP_ROOT)
# чекаут RoboBenchMart-Isaac-Private с ассетами (assets_usd/) -- по умолчанию корень этой репы
RBM_ROOT = _p("RBM_ROOT", GRASP_ROOT.parent)
# отдельный чекаут ветки навигации (kosenkov_navigation) -- нужен только для магазина/навигации
RBM_NAV_ROOT = _p("RBM_NAV_ROOT", _HOME / "rbm_nav")
# https://github.com/unitreerobotics/unitree_sim_isaaclab (USD робота G1 + Inspire, пресеты)
UNITREE_SIM_ROOT = _p("UNITREE_SIM_ROOT", _HOME / "unitree_sim_isaaclab")
# https://github.com/unitreerobotics/unitree_rl_lab (только старые скрипты ходьбы в nav/)
UNITREE_RL_LAB_ROOT = _p("UNITREE_RL_LAB_ROOT", _HOME / "unitree_rl_lab")
MODELS_ROOT = _p("MODELS_ROOT", _HOME / "models")
# политика ног NVIDIA Agile (TorchScript), см. README
AGILE_POLICY = _p("AGILE_POLICY", MODELS_ROOT / "agile_locomotion.pt")
MODEL_ZOO = _p("MODEL_ZOO", _HOME / "model_zoo")          # чекпоинты-чемпионы (в git не лежат)
OUT_ROOT = _p("OUT_ROOT", _HOME / "grasp_out")            # видео/замеры вне logs/
# сцены, позы, якоря (data/scenes/<сцена>/...) и магазины (data/stores/...)
DATA_ROOT = _p("DATA_ROOT", GRASP_ROOT / "data")
# прогоны обучения: <дата>_<config>_<run_name>/ (experiment.json, model_*.pt, tensorboard)
LOGS_ROOT = _p("LOGS_ROOT", GRASP_ROOT / "logs")

# пакеты, которые раньше подключались .pth-файлами: dsynth_isaac (из RBM) и robots/tasks (unitree_sim)
for _d in (RBM_ROOT, UNITREE_SIM_ROOT):
    if str(_d) not in sys.path:
        sys.path.append(str(_d))


def jloads(s, *args, **kw):
    """json.loads с раскрытием ${VAR} (пути в манифестах)."""
    if isinstance(s, (bytes, bytearray)):
        s = s.decode()
    return json.loads(os.path.expandvars(s), *args, **kw)


def jload(fp, *args, **kw):
    return jloads(fp.read(), *args, **kw)


def resolve_data(p) -> Path:
    """Файл сцены/позы/якоря: путь как есть, если он существует; иначе файл с тем же именем в data/.
    Поэтому в CLI и конфигах достаточно имени (scene_cola601_phys.json), а experiment.json старых
    прогонов с абсолютными путями /home/patratsky/... тоже открываются."""
    q = Path(os.path.expandvars(str(p))).expanduser()
    if q.exists():
        return q
    hits = sorted(DATA_ROOT.rglob(q.name))
    return hits[0] if hits else q
