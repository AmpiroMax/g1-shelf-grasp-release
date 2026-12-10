#!/usr/bin/env python3
"""Run the agreed follow-on experiments locally on Descartes.

Bootstrap (with the primary queue owner, before the 18:00 MSK SSH cutoff):
  1. Stage this file beside the primary owner's existing staged train_sft.py,
     sft_selection.py, edge_pull.py and wrist_view.py. The plan points separately
     to the existing PPO code in the server's collector directory. The frozen
     frozen manifest and all selected NPZs must already be on persistent
     local storage. Neither trainer nor scheduler uses an SSH data stream.
  2. Once the primary manifest is frozen, run
       python -B long_experiment_queue.py example --host descartes --primary-sha256 SHA256
     on Descartes to print its plan. Use "--host bohr" on Bohr. Edit paths only
     if the staged paths differ. PPO uses the chosen local crowded SmolVLA and
     the existing six-product residual-head and simulator/reset recipe.
  3. The Descartes plan gates on crowded and loose, its two local primary jobs,
     and their successful eval exit files. It dispatches from 17:00 MSK.
     The Bohr plan gates on its single and mix jobs and their successful eval
     exit files.
     The Bohr receipts are optional for this gate. To gate on a Bohr job as well,
     add its layout to gate_layouts and coordinate a receipt relay before SSH is cut.
     On Bohr run "python -B long_experiment_queue.py primary-receipt PLAN LAYOUT
     --manifest BOHR_FROZEN_JSONL --output-root BOHR_RUN_ROOT --out RECEIPT_JSON
     --wait" once per Bohr job in a detached watcher. On Bohr stage this file,
     sft_selection.py, edge_pull.py and the same plan. Relay each receipt
     atomically to the matching plan path on Descartes, using a tested route
     independent of the laptop. For a route that needs SSH, validate it before
     scheduling; the queue itself makes no network connections.
  4. On Descartes run "python -B long_experiment_queue.py dry-run PLAN --verify-bytes".
     Resolve all errors and provision the storage shown in the report. Confirm
     the manifest, branch matrix, disk budgets and GPU window with the coordinator.
  5. After coordination, use a detached Descartes tmux session, e.g.
       tmux new-session -d -s shelf-followon \
         'cd /absolute/staged/code && exec /absolute/vla/bin/python -Bu long_experiment_queue.py run /absolute/plan.json >>/persistent/queue.log 2>&1'
     To start the supervisor before the freeze, use "bootstrap --host descartes"
     (or "--host bohr") in place of "run ...". It waits until 14:00 and for
     local data, pins the manifest, verifies every used episode and writes
     bootstrap.json, host_plan.json and dry_run.json before dispatch.
     Ensure the tmux server survives a separate SSH reconnection. With an enabled
     persistent user manager, a systemd user unit with Restart=on-failure and
     RestartPreventExitStatus=2 is also suitable. Run the same command after a
     host restart if using tmux. The queue checks the configured primary fits.
     "status PLAN" reads durable state. Touch WORKDIR/PAUSE to stop dispatching
     new jobs while the current job finishes. Remove it to resume dispatch.
     At the plan end time the queue stops dispatching; the active job may finish.
     Use "run PLAN --retry-failed" to explicitly reopen exhausted attempts.
     To keep resuming after the window, change only stop_dispatch_at and rerun.

Plans, input manifests, logs, receipts and final artifacts stay on persistent
storage. Derived datasets, rollout scratch and optimizer states use the
queue-owned /dev/shm subtree. A scheduler restart on the same host can resume
those states. After a host reboot an unfinished job restarts with a fresh
scratch directory. Completed jobs are recovered from their persistent receipts.
Use "materialize-groot ARTIFACT OUT" to recreate a standard GR00T inference
directory, with byte-for-byte shard verification against the retained base.
Change immutable recipes only in a fresh work directory.
"""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
import fcntl
import gzip
import hashlib
import importlib.util
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import zipfile


HERE = Path(__file__).resolve().parent
HOME = Path.home()
LAYOUTS = ("single", "loose", "crowded", "mix")
PRODUCTS = ("cola", "nutella", "barilla", "havregryn", "milk", "oreo")
ROLES = ("head", "wrist_right", "wrist_left")
CAMERA_KEYS = tuple("observation.images." + role for role in ROLES)
PROFILE = "right_wrist_ccw90_letterbox_v1"
PPO_COMPACT_TRANSFORM = "resize_raw_then_right_wrist_ccw90_v1"
STEPS = {"octo": 12000, "smol": 30000, "groot": 12000}
OFFLINE = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
GIB = 1024**3


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        name = Path(stream.name)
        try:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def timestamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError(f"Time requires a UTC offset: {value}")
    return dt


def now():
    return datetime.now(timezone.utc)


def absolute(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"Use an absolute path: {value}")
    # Keep venv Python entry points intact even if bin/python is a symlink.
    return Path(os.path.normpath(path))


def persistent(value):
    path = absolute(value).resolve()
    for scratch in ("/tmp", "/var/tmp", "/run", "/dev/shm", "/private/tmp"):
        if path.is_relative_to(Path(scratch)):
            raise ValueError(f"Use persistent storage: {path}")
    return path


def existing_parent(path):
    while not path.exists():
        path = path.parent
    return path


def scratch_path(config):
    scratch = absolute(config["scratch"]).resolve()
    if scratch == Path("/dev/shm") or not scratch.is_relative_to(Path("/dev/shm")):
        raise ValueError(f"Give the queue its own subdirectory of /dev/shm: {scratch}")
    return scratch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_corpus(spec):
    from sft_selection import read_matched

    root, manifest = (persistent(spec[key]) for key in ("root", "manifest"))
    token = spec["sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", token) or digest(manifest) != token:
        raise ValueError(f"Frozen manifest SHA-256 mismatch: {manifest}")
    mode = spec["mode"]
    products = tuple(spec["products"])
    if mode not in ("full", "deadline") or sorted(products) != sorted(PRODUCTS):
        raise ValueError(f"Expected {PRODUCTS} for corpus mode {mode}")
    # Reuse the primary trainer selection, including coverage and edge-pull quotas.
    selections = {layout: read_matched(root, products, layout, manifest,
                                       partial=mode == "deadline") for layout in LAYOUTS}
    if digest(manifest) != token:
        raise ValueError(f"Manifest changed during selection: {manifest}")
    return selections


def verify_files(root, selection, full_digest):
    files = 0
    size = 0
    for rel, row in selection.items():
        path = persistent(root / rel)
        if not path.is_file():
            raise FileNotFoundError(f"Missing episode: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Empty episode: {path}")
        if full_digest and digest(path) != row["sha256"]:
            raise ValueError(f"Episode SHA-256 mismatch: {path}")
        files += 1
        size += path.stat().st_size
    return {"episodes": files, "gib": round(size / GIB, 2),
            "frames": sum(row["frames"] for row in selection.values())}


def smol_args(config, corpus, layout, output, job):
    paths = config["paths"]
    return [absolute(paths["vla_python"]), "-Bu", HERE / "train_sft.py",
            "--matched-layout", layout, "--matched-manifest", persistent(corpus["manifest"]),
            "--dataset-root", persistent(corpus["root"]), "--products", *corpus["products"],
            "--initialization", absolute(paths["smol_initialization"]),
            "--processor", absolute(paths["smol_processor"]), "--output-root", output,
            "--steps", str(job.get("steps", STEPS["smol"])), "--batch", str(job.get("batch", 32)),
            "--workers", "2", "--resume-every", "2500", *(["--bf16"] if job.get("bf16", True) else [])]


def safetensors_complete(path):
    with path.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        if not 0 < length < 100_000_000:
            raise ValueError(f"Invalid safetensors header length: {path}")
        header = json.loads(stream.read(length))
    end = max(v["data_offsets"][1] for key, v in header.items() if key != "__metadata__")
    if end <= 0 or path.stat().st_size != end + length + 8:
        raise ValueError(f"Incomplete safetensors: {path}")


def smol_output(output, layout, selection, steps):
    branch = "sft_matched_" + layout
    weights = output / "weights" / branch
    if not weights.is_dir():
        return None
    profile = read_json(output / (branch + "_profile.json"))
    if (profile["matched_layout"] != layout or profile["steps"] != steps
            or profile["episodes"] != len(selection) or profile["frames"] != sum(r["frames"] for r in selection.values())
            or profile["input_files"] != [str(path) for path in selection]):
        raise ValueError(f"SmolVLA profile does not match the agreed selection: {output}")
    if (weights / "shelf_camera_profile.txt").read_text().strip() != PROFILE:
        raise ValueError(f"Wrong camera profile: {weights}")
    for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        read_json(weights / name)
    safetensors_complete(weights / "model.safetensors")
    return weights


def validate_plan(config):
    work = persistent(config["workdir"])
    scratch_path(config)
    if timestamp(config["stop_dispatch_at"]) <= timestamp(config["start_not_before"]):
        raise ValueError("Dispatch end must follow the start time")
    if timestamp(config["freeze_at"]) > timestamp(config["start_not_before"]):
        raise ValueError("The corpus freeze must precede dispatch")
    if set(config["primary"]["outputs"]) != set(LAYOUTS):
        raise ValueError("Primary outputs must name all four layouts")
    gate = config["primary"]["gate_layouts"]
    if not gate or len(set(gate)) != len(gate) or set(gate) - set(LAYOUTS):
        raise ValueError("Name the primary layouts that must complete before dispatch")
    if set(config["primary"]["eval_exit_files"]) - set(gate):
        raise ValueError("Evaluation gate must refer to a required primary layout")
    for path in config["primary"]["eval_exit_files"].values():
        persistent(path)
    for spec in config["primary"]["outputs"].values():
        if set(spec) not in ({"output_root"}, {"receipt"}):
            raise ValueError("Each primary layout needs one output_root or receipt path")
        primary = persistent(next(iter(spec.values())))
        if "receipt" in spec:
            continue
        if work.is_relative_to(primary) or primary.is_relative_to(work):
            raise ValueError("Keep the follow-on work directory separate from the primary output")
    jobs = config["jobs"]
    if not jobs:
        raise ValueError("Queue has no jobs")
    by_name = {}
    seen_recipes = set()
    for job in jobs:
        name, kind = job["id"], job["kind"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in by_name:
            raise ValueError(f"Invalid or duplicate job ID: {name}")
        if kind in STEPS:
            layout = job["layout"]
            if layout not in LAYOUTS:
                raise ValueError(f"Invalid layout: {layout}")
            token = config["corpora"][job["corpus"]]["sha256"]
            steps = job.get("steps", STEPS[kind])
            recipe = (kind, token, layout, steps)
            if recipe in seen_recipes:
                raise ValueError(f"Duplicate follow-on recipe: {recipe}")
            seen_recipes.add(recipe)
            if kind == "smol" and token == config["primary"]["corpus"]["sha256"]:
                if steps <= config["primary"]["steps"]:
                    raise ValueError("Same-corpus SmolVLA must have a larger step budget than the primary fit")
                if job.get("resume_primary") and "output_root" not in config["primary"]["outputs"][layout]:
                    raise ValueError("A primary SmolVLA resume state must be local")
        elif kind == "ppo":
            image_size = job.get("image_size", [240, 320])
            if image_size not in ([240, 320], [120, 160]):
                raise ValueError(f"Unknown PPO image size for {name}: {image_size}")
            if image_size == [120, 160] and (job.get("camera_transform") != PPO_COMPACT_TRANSFORM
                                             or "from_primary" not in job):
                raise ValueError("Compact PPO requires the paired shelf transform and a local primary parent")
            if "from_primary" in job:
                layout = job["from_primary"]
                if layout not in gate or "output_root" not in config["primary"]["outputs"][layout]:
                    raise ValueError("PPO primary weights must be local and part of the gate")
            elif by_name.get(job["from_smol"], {}).get("kind") != "smol":
                raise ValueError("PPO requires an earlier follow-on SmolVLA job or a local primary fit")
            if not all(type(job[key]) is int and job[key] > 0 for key in ("updates", "n")):
                raise ValueError(f"Invalid PPO rollout budget: {name}")
        else:
            raise ValueError(f"Invalid job kind: {kind}")
        if any(job[key] <= 0 for key in ("gpu_mib", "disk_gib", "scratch_gib")):
            raise ValueError(f"Invalid resource budget: {name}")
        by_name[name] = job
    if not str(config["gpu"]).isdigit() and not str(config["gpu"]).startswith("GPU-"):
        raise ValueError("GPU must be a physical index or UUID")
    if type(config["attempts"]) is not int or config["attempts"] < 1:
        raise ValueError("attempts must be a positive integer")
    if config["poll_seconds"] < 1:
        raise ValueError("poll_seconds must be positive")
    return work


def check_runtime(config):
    paths = {k: absolute(v) for k, v in config["paths"].items()}
    kinds = {j["kind"] for j in config["jobs"]}
    required = [paths["vla_python"], *(HERE / name for name in ("sft_selection.py", "edge_pull.py", "wrist_view.py"))]
    if kinds & {"smol", "ppo"}:
        required += [HERE / "train_sft.py", paths["smol_initialization"] / "config.json",
                     paths["smol_initialization"] / "model.safetensors",
                     paths["smol_processor"] / "policy_preprocessor.json",
                     paths["smol_processor"] / "policy_postprocessor.json"]
    if "octo" in kinds:
        required += [paths["octo_python"], *(paths["octo_root"] / name for name in (
            "octo_matched_train.py", "octo_matched_input.py", "train_matched_smol.py",
            "g1_init_params.npz", "g1_model_config.json", "g1_reference_batch.npz",
            "g1_accelerator_gpu.json", "check_opt.log"))]
        if paths["vla_python"] != absolute(HOME / "miniconda3/envs/vla/bin/python"):
            raise ValueError("The Octo trainer's reader uses ~/miniconda3/envs/vla/bin/python")
    if "groot" in kinds:
        required += [paths["groot_python"], paths["groot_root"] / "gr00t/data/stats.py",
                     *(paths["finetune"] / name for name in (
                         "groot/launch_finetune_local.py", "groot/g1_ft_modality.py",
                         "groot/convert_raw_to_groot.py", "maps/g1_right_7f.json", "ftmap.py")),
                     paths["groot_base"] / "config.json", paths["ffmpeg"],
                     paths["fake_cuda"] / "bin/nvcc"]
    if "ppo" in kinds:
        required += [paths["sim_python"], paths["sim_env"], *(paths["ppo_code"] / name for name in (
            "train_ppo.py", "ppo_head.py", "ppo_serve.py", "shelf_server.py", "wrist_view.py", "collect.py")),
            *(paths["ppo_source"] / name for name in (
                "density_visual_recorder.py", "eval_octo_recorder.py", "scene_env.py"))]
    missing = [str(path) for path in required if not path.is_file() or not path.stat().st_size]
    if missing:
        raise ValueError("Missing or empty staged dependencies:\n" + "\n".join(missing))
    if "octo" in kinds and "VERIFIED optimizer" not in (paths["octo_root"] / "check_opt.log").read_text():
        raise ValueError("The installed Octo trainer has no verified optimizer check")
    if "smol" in kinds:
        trainer = (HERE / "train_sft.py").read_text()
        for option in ("--matched-manifest", "--dataset-root", "--initialization", "--processor",
                       "--products", "--resume-every", "--bf16"):
            if option not in trainer:
                raise ValueError(f"Stage the current SmolVLA trainer with {option}: {HERE}")
    if "ppo" in kinds:
        if any(j["kind"] == "ppo" and j.get("image_size") == [120, 160] for j in config["jobs"]):
            if "server_command(weights, port, image_size)" not in (paths["ppo_code"] / "train_ppo.py").read_text():
                raise ValueError("Compact PPO requires the versioned trainer with an explicit server image size")
            if (paths["ppo_code"] / "ppo_serve.py").is_symlink():
                raise ValueError("Compact PPO server must resolve to the versioned camera code directory")
        recorder = (paths["ppo_source"] / "eval_octo_recorder.py").read_text()
        for marker in ("obs, _, dones, _ = wrapped.step(exe)", "phase_trace = [[] for _ in range(N)]",
                       "hold_trace[i].append(holds[i])", "held=held,phase=np.stack(phase_trace[i])"):
            if recorder.count(marker) != 1:
                raise ValueError(f"PPO recorder is incompatible with train_ppo.prepare: {marker}")
    return paths, {str(path): digest(path) for path in required if path.suffix in (".py", ".sh")}


def describe(config, work, verify_bytes):
    _, code = check_runtime(config)
    result = {"workdir": str(work), "window": [config["start_not_before"], config["stop_dispatch_at"]],
              "disk_free_gib": round(shutil.disk_usage(existing_parent(work)).free / GIB, 2),
              "scratch_free_gib": round(shutil.disk_usage(existing_parent(scratch_path(config))).free / GIB, 2),
              "primary": {}, "gate_layouts": config["primary"]["gate_layouts"], "corpora": {}, "jobs": []}
    primary = config["primary"]
    selection = load_corpus(primary["corpus"])
    for layout in primary["outputs"]:
        result["primary"][layout] = check_primary(primary, layout, selection[layout]) or "waiting for final weights"
    result["primary_eval_exit"] = eval_exit_codes(primary)
    result["shared_gpu_lock"] = str(persistent(config["gpu_lock"]))
    result["gpu_free_mib"] = gpu_free(config)
    for key, corpus in config["corpora"].items():
        layouts = {j["layout"] for j in config["jobs"] if j.get("corpus") == key}
        if not layouts:
            continue
        selected = load_corpus(corpus)
        result["corpora"][key] = {
            k: verify_files(persistent(corpus["root"]), selected[k], verify_bytes) for k in sorted(layouts)}
    for job in config["jobs"]:
        result["jobs"].append(dict(job, disk_ready=result["disk_free_gib"] >= job["disk_gib"],
                                   scratch_ready=result["scratch_free_gib"] >= job["scratch_gib"],
                                   gpu_ready=result["gpu_free_mib"] is not None
                                   and result["gpu_free_mib"] >= job["gpu_mib"]))
    result["checksummed_code"] = len(code)
    return result


@contextmanager
def lock(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream.fileno()


def gpu_free(config):
    query = ["nvidia-smi", "-i", str(config["gpu"]), "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"]
    try:
        return int(subprocess.check_output(query, text=True, timeout=15).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def has_budget(config, work, job):
    free = shutil.disk_usage(work).free
    if free < job["disk_gib"] * GIB:
        return False, f"{free / GIB:.1f} GiB persistent free, need {job['disk_gib']} GiB"
    scratch_free = shutil.disk_usage(existing_parent(scratch_path(config))).free
    if scratch_free < job["scratch_gib"] * GIB:
        return False, f"{scratch_free / GIB:.1f} GiB scratch free, need {job['scratch_gib']} GiB"
    free_mib = gpu_free(config)
    if free_mib is None:
        return False, "GPU memory query failed"
    if free_mib < job["gpu_mib"]:
        return False, f"{free_mib} MiB GPU free, need {job['gpu_mib']} MiB"
    return True, ""


def log(message):
    print(now().isoformat(timespec="seconds"), message, flush=True)


def stop_child(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(5)


def invoke(argv, *, cwd=None, env=None, log_file=None, pass_fd=None):
    cmd = list(map(str, argv))
    log("EXEC " + subprocess.list2cmdline(cmd))
    context = log_file.open("ab", buffering=0) if log_file else nullcontext()
    with context as stream, subprocess.Popen(
            cmd, cwd=cwd, env={**os.environ, **OFFLINE, **(env or {})},
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=pass_fd is not None, pass_fds=(pass_fd,) if pass_fd is not None else ()) as proc:
        try:
            code = proc.wait()
        except BaseException:
            if pass_fd is not None:
                stop_child(proc)
            else:
                proc.terminate()
            raise
        if code:
            raise subprocess.CalledProcessError(code, cmd)


def episode(root, rel, row, *, archived_root=None, image_hw=None):
    import av
    import cv2
    import numpy as np
    from wrist_view import upright_right

    if archived_root is None:
        path = persistent(root / rel)
    else:
        while not (root / rel).is_file():
            if (archived_root.parent / "transfer_complete").exists():
                raise FileNotFoundError(root / rel)
            time.sleep(3)
        path = (root / rel).resolve(strict=True)
        if root.resolve() != archived_root.resolve() or not path.is_relative_to(archived_root.resolve()):
            raise ValueError(f"Episode outside the staged snapshot: {path}")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["sha256"]:
        raise ValueError(f"Episode SHA-256 mismatch: {path}")
    n = row["frames"]
    with np.load(BytesIO(payload), allow_pickle=False) as z:
        state, action = z["state"], z["action"]
        if state.shape != (n, 22) or action.shape != (n, 13):
            raise ValueError(f"Expected the packed 22-state/13-action contract: {path}")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"Nonfinite controls: {path}")
        if "mp4_head_right_left" in z:
            with av.open(BytesIO(z["mp4_head_right_left"].tobytes())) as media:
                stream = media.streams.video[0]
                stream.codec_context.thread_count = 1
                if stream.average_rate != 25:
                    raise ValueError(f"Expected 25 Hz video: {path}")
                triples = np.stack([f.to_ndarray(format="rgb24") for f in media.decode(video=0)])
            cams = dict(zip(ROLES, np.split(triples, 3, axis=2), strict=True))
        else:
            cams = {}
            for role in ROLES:
                buf, off = z["jpeg_" + role], z["offset_" + role]
                if len(off) != n + 1:
                    raise ValueError(f"Invalid JPEG frame index: {path}")
                cams[role] = np.stack([cv2.imdecode(buf[a:b], cv2.IMREAD_COLOR)[:, :, ::-1]
                                      for a, b in zip(off[:-1], off[1:])])
    h, w = cams["head"].shape[1:3]
    if any(array.shape != (n, h, w, 3) for array in cams.values()):
        raise ValueError(f"Unexpected RGB shape or frame count: {path}")
    if not isinstance(row["instruction"], str) or not row["instruction"].strip():
        raise ValueError(f"Missing episode instruction: {path}")
    if image_hw and (h,w) != image_hw:
        h,w = image_hw
        cams = {role: np.stack([cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
                                for img in images]) for role,images in cams.items()}
    cams["wrist_right"] = np.stack([upright_right(img, h, w) for img in cams["wrist_right"]])
    return state, action, cams


def make_octo_archive(dest, root, selection):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = None
    dimensions = None
    for index, (rel, row) in enumerate(selection.items()):
        state, action, cams = episode(root, rel, row)
        shape = cams["head"].shape[1:]
        if dataset is None:
            dimensions = shape
            features = {key: {"dtype": "float32", "shape": (dim,), "names": None}
                        for key, dim in (("observation.state", 22), ("action", 13))}
            features.update({key: {"dtype": "video", "shape": shape,
                                   "names": ["height", "width", "channels"]} for key in CAMERA_KEYS})
            dataset = LeRobotDataset.create(
                repo_id="local/archive", fps=25, root=dest, robot_type="unitree_g1_inspire",
                features=features, use_videos=True, streaming_encoding=True,
                rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18))
        if shape != dimensions:
            raise ValueError(f"Mixed camera resolutions in Octo archive: {rel}")
        for t in range(row["frames"]):
            frame = {"observation.state": state[t], "action": action[t], "task": row["instruction"]}
            frame.update({key: cams[role][t] for key, role in zip(CAMERA_KEYS, ROLES)})
            dataset.add_frame(frame)
        dataset.save_episode()
        if (index + 1) % 50 == 0:
            log(f"Octo archive {index + 1}/{len(selection)}")
    if dataset is None:
        raise ValueError("Cannot build an empty archive")
    dataset.finalize()


def make_groot_view(dest, root, selection, paths, *, archived_root=None, image_hw=None):
    # The existing converter normally derives G1 vectors from simulator internals.
    # These verified NPZs already hold the same packed vectors, so slice those.
    ft = paths["finetune"]
    converter = load_module("shelf_groot_converter", ft / "groot/convert_raw_to_groot.py")
    mapping_file = ft / "maps/g1_right_7f.json"
    mapping = read_json(mapping_file)
    raw = converter.ftmap.load_map

    def mapped(path):
        result = raw(path)
        for key, fields in (
            ("state", (("right_arm", 0, 7), ("right_hand", 7, 13), ("right_ee", 13, 22))),
            ("action", (("right_arm", 0, 7), ("right_hand", 7, 13))),
        ):
            result[key] = [{"name": name, "src": key, "cols": [start, end]} for name, start, end in fields]
        return result

    dimensions = None

    def load(rel):
        nonlocal dimensions
        row = selection[rel]
        state, action, cams = episode(root, rel, row, archived_root=archived_root, image_hw=image_hw)
        shape = cams["head"].shape[1:]
        dimensions = dimensions or shape
        if shape != dimensions:
            raise ValueError(f"Mixed camera resolutions in GR00T view: {rel}")
        return {"state": state, "action": action,
                **{mapping["cameras"][role]: cams[role] for role in ROLES}}, {
                    "fps": 25, "instruction": row["instruction"]}

    converter.ftmap.load_map = mapped
    converter.ftmap.episode_sources = lambda *args: (list(selection), [])
    converter.ftmap.load_any = load
    converter.parse = lambda: argparse.Namespace(
        raw=[str(root)], lerobot="", out=str(dest), map=str(mapping_file), holdout=0,
        max_eps=0, instruction="", ffmpeg=str(paths["ffmpeg"]), crf=18, gop=8,
        workers=3, overwrite=False)
    converter.main()


def prepare_data(kind, target, corpus, layout, selection, paths):
    receipt = {"corpus_sha256": corpus["sha256"], "layout": layout, "camera": PROFILE,
               "episodes": len(selection), "frames": sum(r["frames"] for r in selection.values())}
    if target.exists():
        if read_json(target / "queue_data.json") != receipt:
            raise ValueError(f"Prepared dataset recipe differs: {target}")
    else:
        with tempfile.TemporaryDirectory(prefix=target.name + "-", dir=target.parent) as tmp:
            stage = Path(tmp) / target.name
            root = persistent(corpus["root"])
            if kind == "octo":
                make_octo_archive(stage, root, selection)
            else:
                make_groot_view(stage, root, selection, paths)
            info = read_json(stage / "meta/info.json")
            if (info["total_episodes"], info["total_frames"], info["fps"]) != (
                    receipt["episodes"], receipt["frames"], 25):
                raise ValueError(f"Prepared dataset counts differ: {stage}")
            atomic_index = [{"episode_index": i, "source": str(p), "sha256": r["sha256"],
                             "start_id": r["start_id"], "layout": r["layout"], "frames": r["frames"]}
                            for i, (p, r) in enumerate(selection.items())]
            write_json(stage / "meta/queue_source_index.json", atomic_index)
            write_json(stage / "queue_data.json", receipt)
            stage.rename(target)
    return receipt


def run_octo(config, work, job, folder, corpus, selection, paths):
    archive = folder / "archive"
    recipe = prepare_data("octo", archive, corpus, job["layout"], selection, paths)
    # The historical reader's "dense" alias uses direct population moments.
    # This private archive contains only the requested layout, including for single/mix.
    branch = "dense"
    ids = list(range(recipe["episodes"]))
    write_json(folder / "matching.json", {"branches": {branch: ids}, "frames": {branch: recipe["frames"]}})
    output = folder / "octo_weights" / branch
    trainer = paths["octo_root"] / "octo_matched_train.py"
    stamp = output / "complete.json"
    if not stamp.exists():
        await_gpu(config, work, job)
        invoke([paths["octo_python"], "-Bu", trainer, folder, branch],
               cwd=paths["octo_root"],
               env=dict(CUDA_VISIBLE_DEVICES=str(config["gpu"]), JAX_PLATFORMS="cuda",
                        XLA_PYTHON_CLIENT_PREALLOCATE="false"))
    expected = {"episodes": recipe["episodes"], "seed": 42, "steps": STEPS["octo"],
                "selection_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
    stamp_data = read_json(stamp)
    with zipfile.ZipFile(output / "weights.npz") as weights:
        if not weights.namelist() or any(not value.endswith(".npy") for value in weights.namelist()):
            raise ValueError(f"Invalid Octo archive: {output}")
    if any(stamp_data[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected Octo completion metadata: {output}")
    return output / "weights.npz"


def await_gpu(config, work, job):
    while True:
        ready, reason = has_budget(config, work, job)
        if ready:
            return
        if reason.endswith("GiB"):
            # Conversion may have consumed the checkpoint staging budget.
            raise RuntimeError(reason)
        log("Waiting to start trainer: " + reason)
        if now() >= timestamp(config["stop_dispatch_at"]):
            raise TimeoutError("GPU unavailable before the dispatch window closed")
        time.sleep(config["poll_seconds"])


def groot_checkpoint(checkpoint, step, resume):
    state = read_json(checkpoint / "trainer_state.json")
    if state["global_step"] != step:
        raise ValueError(f"Step mismatch: {checkpoint}")
    shapes = checkpoint / "model.safetensors.index.json"
    files = set(read_json(shapes)["weight_map"].values()) if shapes.exists() else {"model.safetensors"}
    if not files:
        raise ValueError(f"No GR00T weight files: {checkpoint}")
    for name in files:
        safetensors_complete(checkpoint / name)
    if resume:
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            with zipfile.ZipFile(checkpoint / name) as state_file:
                if not state_file.infolist():
                    raise ValueError(f"Invalid GR00T resume state: {checkpoint / name}")
    return state


def tensor_file(path):
    with path.open("rb") as stream:
        prefix = stream.read(8)
        length, = struct.unpack("<Q", prefix)
        if not 0 < length < 100_000_000:
            raise ValueError(f"Invalid safetensors metadata: {path}")
        encoded = stream.read(length)
    entries = json.loads(encoded)
    entries.pop("__metadata__", None)
    return prefix + encoded, entries


def blocks(stream, offset, length):
    stream.seek(offset)
    while length:
        block = stream.read(min(length, 4 * 1024**2))
        if not block:
            raise ValueError(f"Unexpected EOF: {stream.name}")
        yield block
        length -= len(block)


def model_files(path):
    return sorted(path.glob("model*.safetensors"))


def pack_groot(checkpoint, base, artifact):
    """Keep exact trained bytes, reusing verified identical segments of the local base."""
    shutil.copytree(checkpoint, artifact,
                    ignore=shutil.ignore_patterns("model*.safetensors", "optimizer.pt", "scheduler.pt",
                                                  "rng_state*.pth", "scaler.pt", "training_args.bin"))
    headers = artifact / "headers"
    headers.mkdir()
    references = {}
    layout = {}
    base_weights = model_files(base)
    tensors = {}
    for path in base_weights:
        header, entries = tensor_file(path)
        for key, value in entries.items():
            tensors[key] = (path, len(header), value)
    kept_bytes = 0
    with ExitStack() as stack:
        streams = {path: stack.enter_context(path.open("rb")) for path in base_weights}
        delta = stack.enter_context(gzip.open(artifact / "changed.gz", "wb", compresslevel=1))
        for path in model_files(checkpoint):
            part = []
            header, entries = tensor_file(path)
            (headers / path.name).write_bytes(header)
            cursor = 0
            with path.open("rb") as original:
                for key, value in sorted(entries.items(), key=lambda item: item[1]["data_offsets"]):
                    begin, end = value["data_offsets"]
                    if begin != cursor:
                        raise ValueError(f"Noncontiguous safetensors data: {path}")
                    cursor = end
                    length = end - begin
                    previous = tensors.get(key)
                    if previous:
                        before, offset, spec = previous
                        offset += spec["data_offsets"][0]
                        if (spec["dtype"] == value["dtype"] and spec["shape"] == value["shape"]
                                and all(a == b for a, b in zip(
                                    blocks(original, len(header) + begin, length),
                                    blocks(streams[before], offset, length), strict=True))):
                            references.setdefault(before.name, str(before))
                            part.append([before.name, offset, length])
                            kept_bytes += length
                            continue
                    part.append([None, 0, length])
                    for block in blocks(original, len(header) + begin, length):
                        delta.write(block)
            if cursor + len(header) != path.stat().st_size:
                raise ValueError(f"Unexpected safetensors length: {path}")
            layout[path.name] = {"sha256": digest(path), "segments": part}
    if not layout:
        raise ValueError(f"No GR00T shards at {checkpoint}")
    base_files = {name: {"path": path, "sha256": digest(Path(path))} for name, path in references.items()}
    write_json(artifact / "groot_pack.json", {"base": base_files, "shards": layout,
                                              "reused_base_bytes": kept_bytes})
    restore_groot(artifact)
    log(f"GR00T exact package reuses {kept_bytes / GIB:.2f} GiB from the base; "
        f"changed.gz is {(artifact / 'changed.gz').stat().st_size / GIB:.2f} GiB")


def restore_groot(artifact, output=None):
    """Verify all original shard hashes, optionally materializing an inference directory."""
    pack = read_json(artifact / "groot_pack.json")
    with ExitStack() as stack:
        base = {}
        for name, spec in pack["base"].items():
            path = persistent(spec["path"])
            if digest(path) != spec["sha256"]:
                raise ValueError(f"GR00T base changed: {path}")
            base[name] = stack.enter_context(path.open("rb"))
        with gzip.open(artifact / "changed.gz", "rb") as change:
            for name, spec in pack["shards"].items():
                header = (artifact / "headers" / name).read_bytes()
                checksum = hashlib.sha256(header)
                context = (output / name).open("wb") if output else nullcontext()
                with context as stream:
                    if stream:
                        stream.write(header)
                    for location, offset, length in spec["segments"]:
                        source = base[location] if location is not None else change
                        start = offset if location is not None else change.tell()
                        for block in blocks(source, start, length):
                            checksum.update(block)
                            if stream:
                                stream.write(block)
                if checksum.hexdigest() != spec["sha256"]:
                    raise ValueError(f"Reconstructed GR00T shard differs: {name}")
            if change.read(1):
                raise ValueError(f"Unused payload at end of GR00T package: {artifact}")


def run_groot(config, work, job, folder, corpus, selection, paths):
    data = folder / "groot_view"
    prepare_data("groot", data, corpus, job["layout"], selection, paths)
    root = paths["groot_root"]
    ft = paths["finetune"]
    modality = ft / "groot/g1_ft_modality.py"
    dataset_cli = ["--dataset-path", data, "--embodiment-tag", "NEW_EMBODIMENT",
                   "--modality-config-path", modality]
    env = dict(LD_LIBRARY_PATH=str(paths["ffmpeg"].parent.parent / "lib"),
               CUDA_HOME=str(paths["fake_cuda"]), GROOT_ROOT=str(root),
               G1_FT_MAP=str(ft / "maps/g1_right_7f.json"), GROOT_LOAD_BF16="1",
               GROOT_OPTIM="adafactor", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    python = paths["groot_python"]
    if not (folder / "stats_complete.json").exists():
        invoke([python, "-Bu", root / "gr00t/data/stats.py", *dataset_cli],
               cwd=root, env={**env, "CUDA_VISIBLE_DEVICES": ""})
        import numpy as np
        stats = read_json(data / "meta/stats.json")
        relative = read_json(data / "meta/relative_stats.json")
        for record, shape in ((stats["action"], (13,)), (stats["observation.state"], (22,)),
                              (relative["right_arm"], (16, 7))):
            for key in ("mean", "std", "q01", "q99"):
                array = np.asarray(record[key])
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f"Invalid GR00T statistics: {data} {key}")
        write_json(folder / "stats_complete.json", {"sha256": corpus["sha256"]})
    output = folder / "groot_weights"
    step = STEPS["groot"]
    final = output / f"checkpoint-{step}"
    completed = False
    resume = False
    for checkpoint in sorted(output.glob("checkpoint-*")):
        try:
            number = int(checkpoint.name.split("-")[-1])
            groot_checkpoint(checkpoint, number, resume=number != step)
        except (OSError, ValueError, KeyError, TypeError, struct.error, zipfile.BadZipFile) as exc:
            destination = output / f"partial-{checkpoint.name}-{time.time_ns()}"
            checkpoint.rename(destination)
            log(f"Preserved incomplete checkpoint {destination}: {exc}")
        else:
            completed |= number == step
            resume = True
    if not completed:
        await_gpu(config, work, job)
        argv = [python, "-Bu", ft / "groot/launch_finetune_local.py", *dataset_cli,
                "--base-model-path", paths["groot_base"], "--output-dir", output,
                "--max-steps", str(step), "--save-steps", "2000", "--save-total-limit", "2",
                "--global-batch-size", "16", "--gradient-accumulation-steps", "2",
                "--learning-rate", "1e-4", "--dataloader-num-workers", "4",
                "--color-jitter-params", "brightness", "0.3", "contrast", "0.4",
                "saturation", "0.5", "hue", "0.08"]
        if resume:
            argv.append("--resume-from-checkpoint")
        invoke(argv, cwd=root, env={**env, "CUDA_VISIBLE_DEVICES": str(config["gpu"])})
    state = groot_checkpoint(final, step, resume=False)
    losses = [row["loss"] for row in state["log_history"] if "loss" in row]
    if not losses or not all(math.isfinite(x) for x in losses):
        raise ValueError(f"Missing/unusable GR00T loss history: {final}")
    # Reuse the paper trainer's run-metadata validation with the new dataset path.
    invoke([python, "-Bc",
            "import sys,yaml; from pathlib import Path; "
            "doc=yaml.safe_load(Path(sys.argv[1]).read_text()); "
            "assert doc['data']['seed']==42; "
            "assert doc['data']['datasets'][0]['dataset_paths']==[sys.argv[2]]",
            final / "experiment_cfg/config.yaml", data], cwd=root, env=env)
    return final


def run_smol(config, job, folder, corpus, selection):
    layout, steps = job["layout"], job.get("steps", STEPS["smol"])
    origin = folder / "training_origin.json"
    if job.get("resume_primary") and not origin.exists():
        import torch

        primary = config["primary"]
        root = persistent(primary["outputs"][layout]["output_root"])
        stem = "sft_matched_" + layout
        profile = read_json(root / (stem + "_profile.json"))
        for field, key in (("checkpoint", "smol_initialization"), ("processor", "smol_processor")):
            if absolute(profile[field]).resolve() != absolute(config["paths"][key]).resolve():
                raise ValueError(f"Follow-on {field} differs from primary SmolVLA")
        resume_path = absolute(job.get("primary_state", str(root / (stem + "_resume.pt"))))
        resumed = False
        former_step = None
        if resume_path.is_file():
            saved = torch.load(resume_path, map_location="cpu", weights_only=True)
            former_step = saved.get("step")
            resumed = (former_step == primary["steps"] and saved.get("manifest_id") == corpus["sha256"]
                       and saved.get("batch") == profile["batch_size"] and saved.get("episodes") == len(selection)
                       and saved.get("frames") == sum(r["frames"] for r in selection.values())
                       and {"weights", "optimizer", "cpu_rng", "gpu_rng"} <= saved.keys())
            del saved
            if resumed:
                shutil.copyfile(resume_path, folder / (stem + "_resume.pt"))
        choice = {"mode": "resume_primary" if resumed else "fresh_same_init",
                  "start_step": former_step if resumed else 0, "observed_primary_state_step": former_step,
                  "batch": profile["batch_size"], "bf16": profile["dtype"] == "bf16_autocast"}
        write_json(origin, choice)
    if not origin.exists():
        write_json(origin, {"mode": "fresh", "start_step": 0, "batch": job.get("batch", 32),
                            "bf16": job.get("bf16", True)})
    choice = read_json(origin)
    log(f"SmolVLA {choice['mode']}: step {choice['start_step']} to {steps}")
    output = smol_output(folder, layout, selection, steps)
    if output is None:
        invoke(smol_args(config, corpus, layout, folder, {**job, **choice}),
               env={"CUDA_VISIBLE_DEVICES": str(config["gpu"])})
        output = smol_output(folder, layout, selection, steps)
    if output is None:
        raise ValueError(f"Missing final SmolVLA checkpoint: {folder}")
    return output


def ppo_worker(config, job, folder, paths):
    # The historical trainer hardcodes ROOT/weights/sft and the recorder source.
    # Give it a new private ROOT and explicitly bind that name to the selected SFT.
    code = paths["ppo_code"]
    sys.path.append(str(code))
    trainer = load_module("shelf_original_ppo", code / "train_ppo.py")
    trainer.ROOT = folder
    trainer.SOURCE = paths["ppo_source"]
    trainer.SIM = paths["sim_python"]
    trainer.VLA = paths["vla_python"]
    image_size = job.get("image_size", [240, 320])
    for name in ("ppo_serve.py", "ppo_head.py", "shelf_server.py", "wrist_view.py"):
        source_file = code / name
        link = folder / name
        if not link.is_symlink():
            link.symlink_to(source_file)
        elif link.resolve() != source_file.resolve():
            raise ValueError(f"PPO runtime source changed: {link}")
    os.environ["PYTHONPATH"] = os.pathsep.join((str(HERE), str(code),
                                               os.environ.get("PYTHONPATH", "")))
    weights = folder / "weights"
    weights.mkdir(exist_ok=True)
    sft = weights / "sft"
    if "from_primary" in job:
        primary = config["primary"]
        layout = job["from_primary"]
        selection = load_corpus(primary["corpus"])[layout]
        if image_size == [120, 160] and any(row.get("image_size") != image_size for row in selection.values()):
            raise ValueError("PPO camera size differs from the frozen compact SFT views")
        source = smol_output(persistent(primary["outputs"][layout]["output_root"]), layout,
                             selection, primary["steps"])
    else:
        parent = persistent(config["workdir"]) / job["from_smol"]
        result = read_json(parent / "queue_result.json")
        if result["job"] != job["from_smol"]:
            raise ValueError("PPO parent receipt belongs to a different SFT job")
        source = persistent(result["output"])
        if not source.is_relative_to(parent / "artifact"):
            raise ValueError("PPO requires the registered follow-on SmolVLA weights")
    safetensors_complete(source / "model.safetensors")
    source_digest = digest(source / "model.safetensors")
    binding = folder / "ppo_source.json"
    expected = {"parent": str(source), "weights_sha256": source_digest, "image_size": image_size,
                "camera_transform": job.get("camera_transform", "legacy_full_resolution"),
                "server_sha256": digest(code / "ppo_serve.py"),
                "camera_sha256": digest(code / "shelf_server.py")}
    if binding.exists() and read_json(binding) != expected:
        raise ValueError(f"PPO parent changed: {sft}")
    if not sft.exists():
        with tempfile.TemporaryDirectory(dir=weights) as tmp:
            copied = Path(tmp) / "sft"
            shutil.copytree(source, copied)
            if digest(copied / "model.safetensors") != source_digest:
                raise ValueError("Failed to copy PPO parent weights to scratch")
            copied.rename(sft)
    if digest(sft / "model.safetensors") != source_digest:
        raise ValueError("Scratch PPO parent differs from the verified source")
    write_json(binding, expected)
    continuous = True
    for it in range(job["updates"]):
        epoch = folder / "ppo" / f"iteration_{it:03d}"
        stamp = epoch / "complete.json"
        if not stamp.exists():
            continuous = False
            continue
        try:
            if not continuous:
                raise ValueError(f"Earlier PPO iteration is incomplete: {epoch}")
            prior = read_json(stamp)
            if set(prior["clean"]) != set(PRODUCTS) or prior["n_per_product"] != job["n"]:
                raise RuntimeError(f"PPO rollout protocol differs: {stamp}")
            if prior.get("image_size", [240, 320]) != image_size:
                raise RuntimeError(f"PPO iteration has a different camera size: {stamp}")
            with zipfile.ZipFile(epoch / "head.pt") as head:
                if not head.namelist():
                    raise ValueError(f"Empty PPO head: {epoch}")
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            if (weights / "sft_rl").exists():
                raise
            stamp.rename(epoch / f"partial-complete-{time.time_ns()}.json")
            continuous = False
    trainer.train(argparse.Namespace(smoke=False, six_probe=False, updates=job["updates"], n=job["n"],
                                    image_size=image_size))
    final = weights / "sft_rl"
    last = folder / "ppo" / f"iteration_{job['updates'] - 1:03d}"
    if digest(last / "head.pt") != digest(final / "ppo_head.pt"):
        raise ValueError("Published PPO head does not match the final iteration")
    if not (final / "model.safetensors").samefile(sft / "model.safetensors"):
        raise ValueError("Published PPO base does not match the parent SFT")
    return final, source


def scratch_job(config, work, job_id):
    root = scratch_path(config)
    root.mkdir(exist_ok=True, mode=0o700)
    marker = root / ".owner.json"
    expected = {"workdir": str(work), "uid": os.getuid()}
    if marker.is_file():
        if read_json(marker) != expected:
            raise ValueError(f"Scratch belongs to a different queue: {root}")
    elif any(root.iterdir()):
        raise ValueError(f"Refusing to use unowned scratch: {root}")
    else:
        write_json(marker, expected)
    job = root / job_id
    if job.is_symlink():
        raise ValueError(f"Scratch job must not be a symlink: {job}")
    job.mkdir(exist_ok=True)
    return job


def cleanup_scratch(config, work, job_id):
    root = scratch_path(config)
    folder = root / job_id
    try:
        if folder.is_symlink() or not folder.is_dir():
            return
        if read_json(root / ".owner.json") == {"workdir": str(work), "uid": os.getuid()}:
            shutil.rmtree(folder)
    except OSError as exc:
        log(f"Published {job_id}; scratch retained after cleanup error: {exc}")


def published(job, durable):
    receipt = durable / "artifact" / "publication.json"
    if not receipt.is_file():
        return None
    result = read_json(receipt)
    output = durable / "artifact" / result["entry"]
    if result["job"] != job["id"] or not output.exists():
        raise ValueError(f"Invalid publication receipt: {receipt}")
    return {**result, "output": str(output)}


def publish(config, job, durable, scratch, output, paths, *, parent=None):
    kind = job["kind"]
    origin = None
    payload = scratch / "publish_ready"
    if not payload.exists():
        with tempfile.TemporaryDirectory(dir=scratch) as name:
            stage = Path(name) / "publish"
            if kind == "groot":
                pack_groot(output, paths["groot_base"], stage)
                shutil.copyfile(scratch / "groot_view/meta/queue_source_index.json", stage / "source_index.json")
                entry = "."
            elif kind == "octo":
                stage.mkdir()
                for file in ("weights.npz", "recipe.json", "complete.json"):
                    shutil.copyfile(output.parent / file, stage / file)
                shutil.copyfile(scratch / "archive/meta/queue_source_index.json", stage / "source_index.json")
                entry = "weights.npz"
            elif kind == "smol":
                shutil.copytree(output, stage)
                shutil.copyfile(scratch / "training_origin.json", stage / "training_origin.json")
                shutil.copyfile(scratch / (output.name + "_profile.json"), stage / "training_profile.json")
                entry = "."
            else:
                stage.mkdir()
                shutil.copyfile(output / "ppo_head.pt", stage / "ppo_head.pt")
                shutil.copyfile(scratch / "ppo_source.json", stage / "ppo_source.json")
                completions = {it.name: read_json(it / "complete.json")
                               for it in sorted((scratch / "ppo").glob("iteration_*"))}
                write_json(stage / "ppo_iterations.json", completions)
                entry = "."
            if kind == "smol":
                origin = read_json(stage / "training_origin.json")
            receipt = {"job": job["id"], "entry": entry, "kind": kind, "verified_at": now().isoformat(),
                       "input_sha256": (config["corpora"][job["corpus"]]["sha256"] if "corpus" in job
                                        else read_json(stage / "ppo_source.json")["weights_sha256"]),
                       "training_origin": origin}
            receipt["files"] = {p.relative_to(stage).as_posix(): digest(p) for p in stage.rglob("*") if p.is_file()}
            write_json(stage / "publication.json", receipt)
            stage.rename(payload)
    receipt = read_json(payload / "publication.json")
    bytes_needed = sum(p.stat().st_size for p in payload.rglob("*") if p.is_file())
    reserve = config.get("persistent_reserve_gib", 1) * GIB
    while shutil.disk_usage(durable).free < bytes_needed + reserve:
        log(f"Waiting to publish {job['id']}: need {(bytes_needed + reserve) / GIB:.2f} GiB persistent free")
        if now() >= timestamp(config["stop_dispatch_at"]):
            raise TimeoutError("Publication disk budget unavailable before window closed")
        time.sleep(config["poll_seconds"])
    with tempfile.TemporaryDirectory(dir=durable) as temp:
        stage = Path(temp) / "artifact"
        shutil.copytree(payload, stage)
        for file, wanted in receipt["files"].items():
            path = stage / file
            if digest(path) != wanted:
                raise ValueError(f"Published file checksum mismatch: {path}")
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        if kind == "ppo":
            # The base and this artifact share permanent storage. The new
            # weights are independent of scratch and cost only one small head.
            if digest(parent / "model.safetensors") != receipt["input_sha256"]:
                raise ValueError("PPO parent changed during training")
            shutil.copytree(parent, stage, copy_function=os.link, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("publication.json", "training_origin.json",
                                                          "training_profile.json"))
        stage.rename(durable / "artifact")
        fd = os.open(durable, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return published(job, durable)


def worker(plan, job_id, lock_fd, *, ppo_env=False):
    # Only the scheduler hands a worker its live lock. This internal command is
    # never used as a bootstrap entry point.
    config = read_json(plan)
    work = validate_plan(config)
    held = os.fstat(lock_fd)
    expected = persistent(config["gpu_lock"]).stat()
    if (held.st_dev, held.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError("Worker requires the scheduler's shared GPU lock")
    job = next(item for item in config["jobs"] if item["id"] == job_id)
    durable = work / job_id
    paths, code = check_runtime(config)
    identity = read_json(work / "identity.json")
    if code != identity["code"] or digest(Path(__file__)) != identity["queue_sha256"]:
        raise ValueError("Trainer code changed after staging")
    if outcome := published(job, durable):
        write_json(durable / "queue_result.json", outcome)
        cleanup_scratch(config, work, job_id)
        return
    if job["kind"] == "ppo":
        if ppo_env:
            os.set_inheritable(lock_fd, False)
            folder = scratch_job(config, work, job_id)
            output, parent = ppo_worker(config, job, folder, paths)
            outcome = publish(config, job, durable, folder, output, paths, parent=parent)
            write_json(durable / "queue_result.json", outcome)
            cleanup_scratch(config, work, job_id)
            return
        # The legacy PPO recipe needs the established simulator environment and
        # still spawns separate VLA and simulator processes with absolute Python paths.
        script = 'source "$1"; shift; exec "$@"'
        cmd = ["bash", "-ec", script, "_", paths["sim_env"], paths["sim_python"], "-Bu",
               Path(__file__).resolve(), "_worker", plan, job_id, str(lock_fd), "--ppo-env"]
        os.set_inheritable(lock_fd, True)
        os.execvpe("bash", list(map(str, cmd)), {**os.environ, **OFFLINE,
                  "OMNI_KIT_ACCEPT_EULA": "YES", "CUDA_VISIBLE_DEVICES": str(config["gpu"])})
    os.set_inheritable(lock_fd, False)
    folder = scratch_job(config, work, job_id)
    corpus = config["corpora"][job["corpus"]]
    selected = load_corpus(corpus)[job["layout"]]
    verify_files(persistent(corpus["root"]), selected, full_digest=False)
    if job["kind"] == "smol":
        output = run_smol(config, job, folder, corpus, selected)
    elif job["kind"] == "octo":
        output = run_octo(config, work, job, folder, corpus, selected, paths)
    else:
        output = run_groot(config, work, job, folder, corpus, selected, paths)
    outcome = publish(config, job, durable, folder, output, paths)
    write_json(durable / "queue_result.json", outcome)
    cleanup_scratch(config, work, job_id)


def check_primary(primary, layout, selection):
    spec = primary["outputs"][layout]
    if "output_root" in spec:
        weights = smol_output(persistent(spec["output_root"]), layout, selection, primary["steps"])
        return str(weights) if weights else None
    path = persistent(spec["receipt"])
    if not path.is_file():
        return None
    receipt = read_json(path)
    if (receipt["layout"] != layout or receipt["manifest_sha256"] != primary["corpus"]["sha256"]
            or receipt["steps"] != primary["steps"] or receipt["episodes"] != len(selection)
            or not re.fullmatch(r"[a-f0-9]{64}", receipt["checkpoint_sha256"])
            or receipt["checkpoint_bytes"] <= 1_000_000):
        raise ValueError(f"Invalid primary completion receipt: {path}")
    return str(path)


def eval_exit_codes(primary):
    results = {}
    for layout, value in primary["eval_exit_files"].items():
        path = persistent(value)
        try:
            results[layout] = path.read_text().strip() or None
        except FileNotFoundError:
            results[layout] = None
    return results


def primary_receipt(config, args):
    primary = config["primary"]
    corpus = dict(primary["corpus"], manifest=str(args.manifest.resolve()))
    selection = load_corpus(corpus)[args.layout]
    while (weights := smol_output(args.output_root.resolve(), args.layout,
                                  selection, primary["steps"])) is None:
        if not args.wait or now() >= timestamp(config["stop_dispatch_at"]):
            raise ValueError(f"Primary fit is not complete: {args.output_root}")
        time.sleep(config["poll_seconds"])
    checkpoint = weights / "model.safetensors"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out.resolve(), {"layout": args.layout, "manifest_sha256": corpus["sha256"],
               "steps": primary["steps"], "episodes": len(selection), "checkpoint_sha256": digest(checkpoint),
               "checkpoint_bytes": checkpoint.stat().st_size})


def record(state_path, state, *, phase, reason=""):
    state.update(phase=phase, reason=reason, updated_at=now().isoformat())
    write_json(state_path, state)
    log(f"{phase}: {reason}")


def ready_job(config, work, remaining, statuses):
    # Primary-parent PPO is independent of every follow-on SFT recipe.
    ordered = sorted(remaining, key=lambda job: "from_primary" not in job)
    waits = []
    for candidate in ordered:
        parent = candidate.get("from_smol")
        if parent is not None and statuses[parent]["status"] != "complete":
            waits.append(f"{candidate['id']}: waiting for {parent}")
            continue
        ready, reason = has_budget(config, work, candidate)
        if ready:
            return candidate, ""
        waits.append(f"{candidate['id']}: {reason}")
    return None, "; ".join(waits)


def apply_groot_handoff(work, state, config):
    marker = work / "groot_handoff.json"
    if not marker.is_file():
        return False
    r = read_json(marker)
    if (r["job"] != "groot-crowded" or r["owner"] != "bohr"
            or r["plan_sha256"] != digest(work / "plan.json")
            or r["manifest_sha256"] != config["primary"]["corpus"]["sha256"]
            or not re.fullmatch(r"[a-f0-9]{64}", r["ready_sha256"])):
        raise ValueError(f"Unrecognized GR00T handoff: {marker}")
    entry = state["jobs"][r["job"]]
    if entry["attempts"] or entry["status"] not in ("pending", "delegated"):
        raise ValueError("GR00T handoff conflicts with an existing local attempt")
    if entry["status"] == "delegated":
        if entry["handoff_sha256"] != digest(marker):
            raise ValueError("The durable GR00T handoff changed")
        return False
    entry.update(status="delegated", owner=r["owner"], handoff_sha256=digest(marker))
    return True


def run_queue(config, work, retry_failed):
    _, code = check_runtime(config)
    primary = load_corpus(config["primary"]["corpus"])
    work.mkdir(parents=True, exist_ok=True)
    with lock(work / "queue.lock"):
        snapshot = work / "plan.json"
        immutable = {k: v for k, v in config.items() if k != "stop_dispatch_at"}
        identity = {"plan": immutable, "code": code, "queue_sha256": digest(Path(__file__))}
        ident_path, state_path = work / "identity.json", work / "state.json"
        if ident_path.exists() and read_json(ident_path) != identity:
            raise ValueError(f"Plan or code changed for {work}. Restore it or use a new work directory.")
        write_json(snapshot, config)
        write_json(ident_path, identity)
        state = read_json(state_path) if state_path.exists() else {"jobs": {}}
        jobs = state["jobs"]
        for job in config["jobs"]:
            entry = jobs.setdefault(job["id"], {"status": "pending", "attempts": 0})
            if entry["status"] == "running":
                entry["status"] = "pending"
                entry["attempts"] = max(0, entry["attempts"] - 1)
            if retry_failed and entry["status"] == "failed":
                entry.update(status="pending", attempts=0)
            if entry["status"] == "complete" and not persistent(entry["output"]).exists():
                raise ValueError(f"Registered output disappeared: {entry['output']}")
        record(state_path, state, phase="waiting", reason="checking prerequisites")
        previous = None
        while True:
            if apply_groot_handoff(work, state, config):
                record(state_path, state, phase="waiting", reason="GR00T ownership transferred to Bohr")
            for candidate in config["jobs"]:
                entry = jobs[candidate["id"]]
                parent = candidate.get("from_smol")
                if parent is not None and entry["status"] == "pending" and jobs[parent]["status"] == "failed":
                    entry.update(status="failed", error=f"PPO parent {parent} failed")
            remaining = [job for job in config["jobs"] if jobs[job["id"]]["status"] == "pending"]
            if not remaining:
                failed = [name for name, entry in jobs.items() if entry["status"] == "failed"]
                delegated = [name for name, entry in jobs.items() if entry["status"] == "delegated"]
                done = f"failed: {failed}" if failed else "local jobs verified"
                if delegated:
                    done += f", delegated: {delegated}"
                record(state_path, state, phase="finished", reason=done)
                return int(bool(failed)) * 2
            instant = now()
            if instant >= timestamp(config["stop_dispatch_at"]):
                record(state_path, state, phase="window_closed", reason="pending jobs retained")
                return 2
            if (work / "PAUSE").exists():
                reason = "PAUSE file present"
            elif instant < timestamp(config["start_not_before"]):
                reason = f"waiting until {config['start_not_before']}"
            elif digest(persistent(config["primary"]["corpus"]["manifest"])) != config["primary"]["corpus"]["sha256"]:
                raise ValueError("Primary manifest changed while waiting")
            elif pending := [layout for layout in config["primary"]["gate_layouts"]
                              if not check_primary(config["primary"], layout, primary[layout])]:
                reason = "waiting for primary SmolVLA: " + ", ".join(pending)
            elif pending_eval := {layout: code for layout, code in eval_exit_codes(config["primary"]).items()
                                  if code != "0"}:
                reason = "waiting for successful primary eval: " + ", ".join(
                    f"{layout}={code if code is not None else 'pending'}" for layout, code in pending_eval.items())
            else:
                job, reason = ready_job(config, work, remaining, jobs)
                if job is not None:
                    job_id = job["id"]
                    gpu_lock = persistent(config["gpu_lock"])
                    try:
                        with lock(gpu_lock) as gpu_fd:
                            if job_id == "groot-crowded" and apply_groot_handoff(work, state, config):
                                record(state_path, state, phase="waiting",
                                       reason="GR00T ownership transferred to Bohr")
                                continue
                            # Let a live worker hold the global GPU lock after a scheduler crash.
                            # The scheduler lock stays held by this coordinator.
                            folder = work / job_id
                            folder.mkdir(exist_ok=True)
                            entry = jobs[job_id]
                            entry.update(status="running", attempts=entry["attempts"] + 1)
                            record(state_path, state, phase="running", reason=job_id)
                            try:
                                invoke([sys.executable, "-Bu", Path(__file__).resolve(), "_worker",
                                        snapshot, job_id, str(gpu_fd)],
                                       log_file=folder / f"attempt-{time.time_ns()}.log", pass_fd=gpu_fd)
                                outcome = read_json(folder / "queue_result.json")
                                if outcome["job"] != job_id or not persistent(outcome["output"]).exists():
                                    raise ValueError(f"Missing or invalid job outcome: {folder}")
                            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                                entry.update(status="failed" if entry["attempts"] >= config["attempts"] else "pending",
                                             error=str(exc))
                                record(state_path, state, phase="attempt_failed", reason=f"{job_id}: {exc}")
                                time.sleep(config["poll_seconds"])
                            else:
                                entry.update(status="complete", output=outcome["output"])
                                entry.pop("error", None)
                                record(state_path, state, phase="job_complete", reason=job_id)
                    except BlockingIOError:
                        reason = f"shared GPU lock busy: {gpu_lock}"
                    else:
                        previous = None
                        continue
            if reason != previous:
                record(state_path, state, phase="waiting", reason=reason)
                previous = reason
            time.sleep(config["poll_seconds"])


def example(host="descartes", primary_sha="REPLACE_WITH_PRIMARY_SHA256"):
    grasp = HOME / "grasp_out"
    collector = grasp / "shelf_six_training_20261130"
    study = grasp / "retail_coherent_bank_20261124.aXmpRS"
    groot = HOME / "vla/Isaac-GR00T"
    octo = grasp / "octo_g1_20261124.Tlf0fY"
    work = grasp / "shelf_followon_20261201"
    primary_data = HOME / "shelf_sft_20261201/data"
    primary_corpus = dict(root=str(primary_data), manifest=str(primary_data / "manifest.jsonl"),
                          sha256=primary_sha, mode="deadline", products=list(PRODUCTS))
    local = ("crowded", "loose") if host == "descartes" else ("single", "mix")
    jobs = [
        {"id": "octo-crowded", "kind": "octo", "corpus": "compact", "layout": "crowded",
         "gpu_mib": 28 * 1024, "disk_gib": 2, "scratch_gib": 10},
        {"id": "octo-single", "kind": "octo", "corpus": "compact", "layout": "single",
         "gpu_mib": 28 * 1024, "disk_gib": 2, "scratch_gib": 10},
        {"id": "groot-crowded", "kind": "groot", "corpus": "compact", "layout": "crowded",
         "gpu_mib": 28 * 1024, "disk_gib": 7.25, "scratch_gib": 55},
        {"id": "ppo-crowded", "kind": "ppo", "from_primary": "crowded", "updates": 16, "n": 8,
         "gpu_mib": 28 * 1024, "disk_gib": 1.25, "scratch_gib": 18,
         "image_size": [120, 160], "camera_transform": PPO_COMPACT_TRANSFORM},
    ]
    if host == "bohr":
        jobs = [{"id": "smol-single-30k", "kind": "smol", "corpus": "compact", "layout": "single",
                 "steps": 30000, "resume_primary": True,
                 "gpu_mib": 22 * 1024, "disk_gib": 2.5, "scratch_gib": 6}]
    return dict(workdir=str(work),
                scratch=str(Path("/dev/shm") / f"{HOME.name}-shelf-followon-20261201"),
                gpu_lock=str(collector / "gpu_queue.lock" if host == "descartes" else work / "gpu_queue.lock"),
                gpu="0", persistent_reserve_gib=1,
                freeze_at="2026-12-01T14:00:00+03:00",
                start_not_before=("2026-12-01T17:00:00+03:00" if host == "descartes"
                                  else "2026-12-01T14:00:00+03:00"),
                stop_dispatch_at="2026-12-06T14:00:00+03:00",
                poll_seconds=60, attempts=2, jobs=jobs,
                primary=dict(steps=8000, gate_layouts=list(local), corpus=primary_corpus,
                             eval_exit_files={k: str(HOME / "shelf_sft_20261201/logs" / f"eval_{k}.exit")
                                              for k in local},
                             outputs={k: ({"output_root": str(HOME / "shelf_sft_20261201/runs" / k)}
                                          if k in local else
                                          {"receipt": str(work / "primary" / (k + ".json"))})
                                      for k in LAYOUTS}),
                corpora={"compact": primary_corpus},
                paths=dict(vla_python=str(HOME / "miniconda3/envs/vla/bin/python"),
                           sim_python=str(HOME / "miniconda3/envs/robobench/bin/python"),
                           sim_env=str(HOME / "grasp_ugt/g1_shelf_grasp/env.sh"),
                           smol_initialization=str(study / "init"),
                           smol_processor=str(study / "weights/dense/checkpoints/030000/pretrained_model"),
                           octo_root=str(octo), octo_python=str(octo / "gpu_env/bin/python"),
                           groot_root=str(groot), groot_python=str(groot / ".venv/bin/python"),
                           groot_base=str(HOME / "vla/models/GR00T-N1.7-3B-qwencfg"),
                           finetune=str(HOME / "grasp_repo/g1_shelf_grasp/vla/finetune"),
                           ffmpeg=str(HOME / "miniconda3/envs/ffmpeg_libs/bin/ffmpeg"),
                           fake_cuda=str(HOME / "vla_runs/fake_cuda"),
                           ppo_code=str(HOME / "shelf_sft_20261201/followon_ppo_compact_v2"
                                        if host == "descartes" else collector),
                           ppo_source=str(grasp / "shelf_six_products_20261130/oreo")))


def bootstrap(host):
    template = example(host)
    work = validate_plan(template)
    check_runtime(template)
    work.mkdir(parents=True, exist_ok=True)
    status = work / "bootstrap.json"
    plan_path = work / "host_plan.json"
    receipt = work / "dry_run.json"
    manifest = persistent(template["primary"]["corpus"]["manifest"])
    with lock(work / "bootstrap.lock"):
        if plan_path.is_file():
            config = read_json(plan_path)
            return run_queue(config, work, retry_failed=False)
        previous = None
        while now() < timestamp(template["stop_dispatch_at"]):
            if now() < timestamp(template["freeze_at"]):
                reason = "waiting for 14:00 MSK freeze"
            elif not manifest.is_file():
                reason = f"waiting for {manifest}"
            else:
                token = digest(manifest)
                config = example(host, token)
                try:
                    report = describe(config, work, verify_bytes=True)
                except FileNotFoundError as exc:
                    reason = str(exc)
                else:
                    write_json(receipt, report)
                    write_json(plan_path, config)
                    write_json(status, {"phase": "validated", "manifest_sha256": token,
                                        "report": str(receipt)})
                    return run_queue(config, work, retry_failed=False)
            if reason != previous:
                write_json(status, {"phase": "waiting", "reason": reason, "updated_at": now().isoformat()})
                log(reason)
                previous = reason
            time.sleep(template["poll_seconds"])
        write_json(status, {"phase": "window_closed", "reason": "local data were never verified"})
        return 2


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    template = sub.add_parser("example")
    template.add_argument("--host", choices=("descartes", "bohr"), default="descartes")
    template.add_argument("--primary-sha256", default="REPLACE_WITH_PRIMARY_SHA256")
    boot = sub.add_parser("bootstrap", help="Wait for the local freeze, validate, and run in a detached session")
    boot.add_argument("--host", choices=("descartes", "bohr"), required=True)
    materialize = sub.add_parser("materialize-groot", help="Build standard, bit-exact inference directory")
    materialize.add_argument("artifact", type=Path)
    materialize.add_argument("output", type=Path)
    check = sub.add_parser("dry-run", help="Read-only staged input and plan validation")
    check.add_argument("plan", type=Path)
    check.add_argument("--verify-bytes", action="store_true")
    status = sub.add_parser("status")
    status.add_argument("plan", type=Path)
    receipt = sub.add_parser("primary-receipt", help="Verify and publish one completed primary fit")
    receipt.add_argument("plan", type=Path)
    receipt.add_argument("layout", choices=LAYOUTS)
    receipt.add_argument("--manifest", type=Path, required=True)
    receipt.add_argument("--output-root", type=Path, required=True)
    receipt.add_argument("--out", type=Path, required=True)
    receipt.add_argument("--wait", action="store_true")
    run = sub.add_parser("run", help="Dispatch jobs on the approved host")
    run.add_argument("plan", type=Path)
    run.add_argument("--retry-failed", action="store_true")
    internal = sub.add_parser("_worker", help=argparse.SUPPRESS)
    internal.add_argument("plan", type=Path)
    internal.add_argument("job")
    internal.add_argument("lock_fd", type=int)
    internal.add_argument("--ppo-env", action="store_true")
    args = parser.parse_args()
    if args.action == "example":
        print(json.dumps(example(args.host, args.primary_sha256), indent=2))
        return 0
    if args.action == "bootstrap":
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        return bootstrap(args.host)
    if args.action == "materialize-groot":
        output = args.output.resolve()
        if output.exists():
            raise ValueError(f"GR00T materialization requires a new directory: {output}")
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp) / "inference"
            shutil.copytree(args.artifact, stage,
                            ignore=shutil.ignore_patterns("headers", "changed.gz", "groot_pack.json",
                                                          "publication.json"))
            restore_groot(args.artifact, stage)
            stage.rename(output)
        return 0
    if args.action == "_worker":
        worker(args.plan, args.job, args.lock_fd, ppo_env=args.ppo_env)
        return 0
    plan = args.plan.resolve()
    config = read_json(plan)
    if args.action == "primary-receipt":
        primary_receipt(config, args)
        return 0
    work = validate_plan(config)
    if args.action == "dry-run":
        report = describe(config, work, args.verify_bytes)
        print(json.dumps(report, indent=2))
        return 0 if all(entry["disk_ready"] and entry["scratch_ready"] for entry in report["jobs"]) else 2
    if args.action == "status":
        path = work / "state.json"
        print(json.dumps(read_json(path) if path.exists() else {"phase": "not_started"}, indent=2))
        return 0
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    return run_queue(config, work, args.retry_failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        print(f"Queue error: {error}", file=sys.stderr)
        sys.exit(1)
