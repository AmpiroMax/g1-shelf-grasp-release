#!/usr/bin/env python3
"""Сырые эпизоды tools/record_lerobot.py -> датасет GR00T (LeRobot v2.1 + meta/modality.json).

Запуск (venv GR00T; ffmpeg -- из отдельного conda-окружения ffmpeg_libs, модельные окружения не трогаем):
    cd ~/grasp_repo/g1_shelf_grasp && ~/vla/Isaac-GR00T/.venv/bin/python vla/finetune/groot/convert_raw_to_groot.py \\
        --raw ~/vla_data/raw/cola_7f_s1 --out ~/vla_data/groot/g1_cola_pick_7f --map vla/finetune/maps/g1_right_7f.json \\
        --holdout 20 --overwrite
затем статистики (stats.json / relative_stats.json) -- gr00t/data/stats.py с нашим конфигом модальностей
(это делает groot_pipeline.sh convert).

Что пишется:
  data/chunk-000/episode_XXXXXX.parquet   observation.state (склейка полей state маппинга), action (склейка action),
                                          timestamp, frame_index, episode_index, index, task_index, next.done
  videos/chunk-000/observation.images.<роль>/episode_XXXXXX.mp4   H.264 yuv420p, кадры как в сырых (240x320)
  meta/info.json, episodes.jsonl, tasks.jsonl, modality.json (срезы полей), ft_map.json (копия маппинга),
       g1_source_index.json (какие сырые эпизоды взяты, какие отложены).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ftmap  # noqa: E402

CHUNK = 1000


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", nargs="+", default=None, help="папки сырых эпизодов record_lerobot.py")
    p.add_argument("--lerobot", default="", help="или датасет LeRobot v3 с полным proprio в aux.* (ftmap.LeRobotV3)")
    p.add_argument("--out", required=True)
    p.add_argument("--map", default="g1_right_7f.json")
    p.add_argument("--holdout", type=int, default=20, help="последние N эпизодов -- открытый тест, в датасет не идут")
    p.add_argument("--max_eps", type=int, default=0)
    p.add_argument("--instruction", default="", help="перезаписать инструкцию (по умолчанию -- из записи)")
    p.add_argument("--ffmpeg", default=str(Path.home() / "miniconda3/envs/ffmpeg_libs/bin/ffmpeg"))
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--gop", type=int, default=8, help="ключевой кадр каждые N кадров (быстрый случайный доступ)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def encode_video(ffmpeg, frames: np.ndarray, path: Path, fps: float, crf: int, gop: int):
    T, H, W, _ = frames.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-g", str(gop),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    r = subprocess.run(cmd, input=np.ascontiguousarray(frames, np.uint8).tobytes(), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg {path}: {r.stderr.decode()[-500:]}")


def src_name(f):
    return f"{f[0].root}#{f[1]}" if isinstance(f, tuple) else str(f)


def main():
    a = parse()
    import pyarrow as pa
    import pyarrow.parquet as pq

    m = ftmap.load_map(a.map)
    files, held = ftmap.episode_sources(a.raw, a.lerobot, a.holdout, a.max_eps)
    if not files:
        raise SystemExit(f"нет эпизодов в {a.raw or a.lerobot}")
    out = Path(a.out).expanduser()
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"{out} уже есть (--overwrite)")
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)

    z0, meta0 = ftmap.load_any(files[0])
    fps = float(meta0["fps"])
    if abs(fps - float(m["fps"])) > 1e-6:
        print(f"[groot-conv] ВНИМАНИЕ: fps записи {fps} != fps маппинга {m['fps']}; берём fps записи", flush=True)
    st0 = ftmap.fields(z0, m["state"])
    ac0 = ftmap.fields(z0, m["action"])
    s_dim = {k: v.shape[-1] for k, v in st0.items()}
    a_dim = {k: v.shape[-1] for k, v in ac0.items()}
    roles = list(m["cameras"])
    H, W = z0[m["cameras"][roles[0]]].shape[1:3]

    def slices(d):
        o, r = 0, {}
        for k, n in d.items():
            r[k] = {"start": o, "end": o + n}
            o += n
        return r, o

    s_sl, S = slices(s_dim)
    a_sl, A = slices(a_dim)
    modality = {"state": s_sl, "action": a_sl,
                "video": {r: {"original_key": f"observation.images.{r}"} for r in roles},
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    (out / "meta" / "modality.json").write_text(json.dumps(modality, indent=2))
    shutil.copy(m["_path"], out / "meta" / "ft_map.json")

    tasks, episodes, index = {}, [], []
    pool = ThreadPoolExecutor(max_workers=a.workers)
    futs = []
    t0 = time.time()
    gidx = 0
    s_names = [f"{k}.{i}" for k, n in s_dim.items() for i in range(n)]
    a_names = [f"{k}.{i}" for k, n in a_dim.items() for i in range(n)]
    for e, f in enumerate(files):
        z, meta = ftmap.load_any(f)
        task = a.instruction or meta.get("instruction") or m.get("instruction", "")
        ti = tasks.setdefault(task, len(tasks))
        st = np.concatenate(list(ftmap.fields(z, m["state"]).values()), -1)
        ac = np.concatenate(list(ftmap.fields(z, m["action"]).values()), -1)
        T = len(st)
        ch = e // CHUNK
        ts = (np.arange(T) / fps).astype(np.float32)
        table = pa.table({
            "observation.state": pa.array(list(st.astype(np.float32)), type=pa.list_(pa.float32())),
            "action": pa.array(list(ac.astype(np.float32)), type=pa.list_(pa.float32())),
            "timestamp": pa.array(ts, type=pa.float32()),
            "frame_index": pa.array(np.arange(T), type=pa.int64()),
            "episode_index": pa.array(np.full(T, e), type=pa.int64()),
            "index": pa.array(np.arange(gidx, gidx + T), type=pa.int64()),
            "task_index": pa.array(np.full(T, ti), type=pa.int64()),
            "next.done": pa.array(np.arange(T) == T - 1, type=pa.bool_()),
        })
        dp = out / "data" / f"chunk-{ch:03d}" / f"episode_{e:06d}.parquet"
        dp.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dp)
        for r in roles:
            vp = out / "videos" / f"chunk-{ch:03d}" / f"observation.images.{r}" / f"episode_{e:06d}.mp4"
            futs.append(pool.submit(encode_video, a.ffmpeg, z[m["cameras"][r]], vp, fps, a.crf, a.gop))
        episodes.append({"episode_index": e, "tasks": [task], "length": T})
        index.append({"episode_index": e, "raw": src_name(f), "frames": T,
                      **{k: meta.get(k) for k in ("success", "clean", "env", "steps", "source")}})
        gidx += T
        if (e + 1) % 50 == 0 or e + 1 == len(files):
            for fu in futs:
                fu.result()
            futs = []
            print(f"[groot-conv] {e + 1}/{len(files)} эпизодов, {gidx} кадров, {time.time() - t0:.0f} с", flush=True)
    pool.shutdown()

    feats = {
        "observation.state": {"dtype": "float32", "shape": [S], "names": s_names},
        "action": {"dtype": "float32", "shape": [A], "names": a_names},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
    }
    for r in roles:
        feats[f"observation.images.{r}"] = {
            "dtype": "video", "shape": [int(H), int(W), 3], "names": ["height", "width", "channels"],
            "info": {"video.height": int(H), "video.width": int(W), "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": fps, "video.channels": 3, "has_audio": False}}
    n_ep = len(episodes)
    info = {"codebase_version": "v2.1", "robot_type": "unitree_g1_inspire", "total_episodes": n_ep,
            "total_frames": gidx, "total_tasks": len(tasks), "total_videos": n_ep * len(roles),
            "total_chunks": (n_ep - 1) // CHUNK + 1, "chunks_size": CHUNK, "fps": fps,
            "splits": {"train": f"0:{n_ep}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats}
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    (out / "meta" / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in episodes))
    (out / "meta" / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n"
                                                      for t, i in sorted(tasks.items(), key=lambda kv: kv[1])))
    (out / "meta" / "g1_source_index.json").write_text(json.dumps(
        {"raw": a.raw or a.lerobot, "map": m["_path"], "holdout": [src_name(f) for f in held], "state": s_sl, "action": a_sl,
         "episodes": index}, ensure_ascii=False, indent=1))
    print(f"GROOT_CONVERT_DONE {out} эпизодов {n_ep} кадров {gidx} fps {fps} кадр {H}x{W} state {S} action {A} "
          f"{time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()
