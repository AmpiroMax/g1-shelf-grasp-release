"""Маппинг «сырые эпизоды / proprio контракта -> векторы state/action» для дообучения VLA (чистый numpy).

Набор полей задаётся JSON-конфигом (vla/finetune/maps/*.json), а не кодом. Один и тот же конфиг читают:
  * конвертеры датасетов (groot/convert_raw_to_groot.py, wla/convert_raw_to_wla.py) -- из сырых эпизодов
    tools/record_lerobot.py (npz: поля proprio контракта [T, ...] + цели среды targets19 [T, K, 19]);
  * серверы дообученных моделей -- из proprio запроса по контракту vla/CONTRACT.md (те же имена полей, [D]).

Поле (spec) -- словарь:
  {"src": "<ключ>"}                    массив сырого эпизода / proprio запроса ([T, D], [T] или [T, K, D])
  "select": "last" | "first"           для [T, K, D] (цели 50 Гц внутри кадра): какой подшаг брать (по умолч. last)
  "joints": "RIGHT_ARM" | [имена]      выбрать суставы по именам (для body_q / body_dq; группы -- JOINT_GROUPS)
  "cols": [a, b]                       срез по последней оси
  "tf": "<имя>"                        преобразование из TRANSFORMS (inspire12_to_fig6d, xyzquat_to_xyzrot6d, ...)
  "clip": [lo, hi]                     обрезка
  {"const": [...]}                     постоянный вектор
  {"concat": [spec, spec, ...]}        склейка по последней оси
Пример -- maps/g1_right_7f.json; под датасет «всего тела» пишется новый JSON (см. README.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_GRASP = Path(__file__).resolve().parents[2] / "grasp"
if str(_GRASP) not in sys.path:
    sys.path.insert(0, str(_GRASP))
import lerobot_layout as L  # noqa: E402
from unifolm_bridge import fig6d_to_inspire12, inspire12_to_fig6d  # noqa: E402

LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
JOINT_GROUPS = {
    "LEFT_LEG": [f"left_{j}_joint" for j in LEG],
    "RIGHT_LEG": [f"right_{j}_joint" for j in LEG],
    "WAIST": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
    "LEFT_ARM": [f"left_{j}_joint" for j in ARM],
    "RIGHT_ARM": [f"right_{j}_joint" for j in ARM],
}
JOINT_GROUPS["LEGS"] = JOINT_GROUPS["LEFT_LEG"] + JOINT_GROUPS["RIGHT_LEG"]
JOINT_GROUPS["ARMS"] = JOINT_GROUPS["LEFT_ARM"] + JOINT_GROUPS["RIGHT_ARM"]
JOINT_GROUPS["BODY"] = list(L.G1_BODY_JOINT_NAMES)

TRANSFORMS = {
    "none": lambda x: x,
    "inspire12_to_fig6d": inspire12_to_fig6d,
    "fig6d_to_inspire12": fig6d_to_inspire12,
    "xyzquat_to_xyzrot6d": L.pose_to_xyz_rot6d,          # xyz + quat wxyz -> xyz + rot6d (столбцы, как WLA)
    "neg": lambda x: -x,
}


def load_map(path) -> dict:
    p = Path(path).expanduser()
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parent / "maps" / p.name
    m = json.loads(p.read_text())
    m["_path"] = str(p)
    return m


def _rows(data) -> int:
    for v in data.values():
        a = np.asarray(v)
        if a.ndim >= 1 and a.dtype != object and a.dtype.kind in "fiub":
            return a.shape[0]
    raise ValueError("нет числовых массивов в data")


def field(data: dict, spec: dict, joint_names=None) -> np.ndarray:
    """spec -> [T, D] float32. data: dict массивов с общей первой осью T (сырой эпизод или запрос с T=1)."""
    if "concat" in spec:
        return np.concatenate([field(data, s, joint_names) for s in spec["concat"]], -1).astype(np.float32)
    if "const" in spec:
        c = np.asarray(spec["const"], np.float32).reshape(1, -1)
        return np.repeat(c, _rows(data), 0)
    x = np.asarray(data[spec["src"]], np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim == 3:
        x = x[:, -1] if spec.get("select", "last") == "last" else x[:, 0]
    if "joints" in spec:
        names = JOINT_GROUPS[spec["joints"]] if isinstance(spec["joints"], str) else list(spec["joints"])
        jn = list(joint_names if joint_names is not None else L.G1_BODY_JOINT_NAMES)
        x = x[:, [jn.index(n) for n in names]]
    if "cols" in spec:
        a, b = spec["cols"]
        x = x[:, a:b]
    if "tf" in spec:
        x = TRANSFORMS[spec["tf"]](x)
    if "clip" in spec:
        x = np.clip(x, *spec["clip"])
    return np.asarray(x, np.float32)


def fields(data: dict, specs: list, joint_names=None) -> dict:
    """[{name, ...spec}] -> {name: [T, D]} (порядок сохраняется)."""
    return {s["name"]: field(data, s, joint_names) for s in specs}


def dims(m: dict, kind: str, data: dict) -> dict:
    return {k: v.shape[-1] for k, v in fields(data, m[kind]).items()}


def proprio_as_batch(pr: dict) -> tuple[dict, list]:
    """proprio запроса контракта -> (dict массивов [1, ...], имена суставов тела)."""
    data = {}
    for k, v in pr.items():
        if k == "body_joint_names":
            continue
        a = np.asarray(v, np.float32)
        data[k] = a[None] if a.ndim >= 1 else a.reshape(1)
    return data, list(pr.get("body_joint_names") or L.G1_BODY_JOINT_NAMES)


# ------------------------------------------------------------------------------------------- сырые эпизоды
def raw_files(raw_dirs, holdout: int = 0, max_eps: int = 0):
    """Сырые эпизоды record_lerobot.py: (обучение, отложенные). Последние holdout -- открытый тест
    (как tools/raw_to_lerobot.py --holdout и vla/smolvla_selftest.py --from_end)."""
    files = []
    for r in ([raw_dirs] if isinstance(raw_dirs, (str, Path)) else raw_dirs):
        files += sorted((Path(r).expanduser() / "episodes").glob("ep_*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    held = files[len(files) - holdout:] if holdout else []
    files = files[:len(files) - holdout] if holdout else files
    if max_eps:
        files = files[:max_eps]
    return files, held


def load_episode(path) -> tuple[dict, dict]:
    with np.load(path) as npz:   # NpzFile распаковывает при каждом обращении -- читаем один раз
        z = {k: npz[k] for k in npz.files}
    meta = json.loads(str(z.pop("meta")))
    return z, meta


def resample_index(T: int, fps_src: float, fps_dst: float) -> tuple[np.ndarray, np.ndarray]:
    """Временная сетка fps_dst внутри эпизода из T кадров fps_src: (дробный индекс источника, ближайший кадр)."""
    if abs(fps_src - fps_dst) < 1e-6:
        i = np.arange(T, dtype=np.float64)
        return i, i.astype(np.int64)
    n = int(np.floor((T - 1) / fps_src * fps_dst + 1e-9)) + 1
    src = np.arange(n) * fps_src / fps_dst
    return src, np.clip(np.round(src).astype(np.int64), 0, T - 1)


def interp_rows(x: np.ndarray, src_idx: np.ndarray) -> np.ndarray:
    """Линейная интерполяция [T, D] по дробным индексам кадров."""
    x = np.asarray(x, np.float64)
    i0 = np.clip(np.floor(src_idx).astype(np.int64), 0, len(x) - 1)
    i1 = np.clip(i0 + 1, 0, len(x) - 1)
    w = (src_idx - i0)[:, None]
    return ((1 - w) * x[i0] + w * x[i1]).astype(np.float32)


# ------------------------------------------------------------------------------------------- LeRobot v3 как источник
class LeRobotV3:
    """Эпизоды датасета LeRobot v3 как «сырые»: {ключ: [T, ...]} без зависимости от пакета lerobot
    (pandas + torchcodec; FFmpeg -- LD_LIBRARY_PATH=~/miniconda3/envs/ffmpeg_libs/lib).

    Имена ключей: признак "aux.X" -> "X" (полный proprio записи, tools/raw_to_lerobot.py --extras),
    "observation.images.<роль>" -> "img_<роль>", остальные -- как в датасете ("observation.state", "action", ...)."""

    def __init__(self, root):
        import pandas as pd
        self.root = Path(root).expanduser()
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(self.info["fps"])
        eps = [pd.read_parquet(f) for f in sorted((self.root / "meta" / "episodes").glob("*/*.parquet"))]
        self.episodes = pd.concat(eps).sort_values("episode_index").reset_index(drop=True)
        self.video_keys = [k for k, v in self.info["features"].items() if v["dtype"] == "video"]
        self.low_keys = [k for k, v in self.info["features"].items()
                         if v["dtype"] not in ("video", "image", "string") and k not in ("index",)]
        self._data = {}
        self._dec = {}

    def __len__(self):
        return len(self.episodes)

    def _parquet(self, ch, fi):
        key = (int(ch), int(fi))
        if key not in self._data:
            import pandas as pd
            self._data = {key: pd.read_parquet(self.root / self.info["data_path"].format(chunk_index=ch, file_index=fi))}
        return self._data[key]

    def _decoder(self, vkey, ch, fi):
        key = (vkey, int(ch), int(fi))
        if key not in self._dec:
            from torchcodec.decoders import VideoDecoder
            if len(self._dec) > 6:
                self._dec.clear()
            path = self.root / self.info["video_path"].format(video_key=vkey, chunk_index=ch, file_index=fi)
            self._dec[key] = VideoDecoder(str(path))
        return self._dec[key]

    def load(self, i):
        e = self.episodes.iloc[i]
        df = self._parquet(e["data/chunk_index"], e["data/file_index"])
        df = df[df["episode_index"] == e["episode_index"]].sort_values("frame_index")
        z = {}
        for k in self.low_keys:
            if k not in df:
                continue
            a = np.stack([np.asarray(x) for x in df[k].values]) if df[k].dtype == object else df[k].values
            z[k[4:] if k.startswith("aux.") else k] = np.asarray(a)
        T = len(df)
        for vk in self.video_keys:
            d = self._decoder(vk, e[f"videos/{vk}/chunk_index"], e[f"videos/{vk}/file_index"])
            ts = float(e[f"videos/{vk}/from_timestamp"]) + np.arange(T) / self.fps
            fr = d.get_frames_played_at(seconds=ts.tolist()).data.permute(0, 2, 3, 1).contiguous().numpy()
            z["img_" + vk.split(".")[-1]] = fr.astype(np.uint8)
        tasks = e["tasks"]
        meta = {"fps": self.fps, "instruction": str(tasks[0]) if len(tasks) else "", "episode": int(e["episode_index"]),
                "source": f"lerobot:{self.root.name}"}
        return z, meta


def episode_sources(raw=None, lerobot=None, holdout: int = 0, max_eps: int = 0):
    """Общий вход конвертеров: сырые npz (--raw) или LeRobot v3 (--lerobot). -> (обучение, отложенные)."""
    if lerobot:
        ds = LeRobotV3(lerobot)
        idx = list(range(len(ds)))
        held = idx[len(idx) - holdout:] if holdout else []
        idx = idx[:len(idx) - holdout] if holdout else idx
        if max_eps:
            idx = idx[:max_eps]
        return [(ds, i) for i in idx], [(ds, i) for i in held]
    return raw_files(raw, holdout, max_eps)


def load_any(src):
    return src[0].load(src[1]) if isinstance(src, tuple) else load_episode(src)
