#!/usr/bin/env python3
"""Run a short 28B SFT trial through run_28b_distill_sft.sh and measure it."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNROOT = Path("/mnt/data/28b_sft_runs")
ENV_PREFIX = "/mnt/data/anaconda3/envs/rwkv-lm-v7"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def gpu_sample():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    values = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            values.append((float(parts[0]), float(parts[1])))
    return values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data-file", default="/mnt/data/Datas/xiaoke_28B_distill/sft/binidx/ctx4096_qwen4_packed")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--fp8", type=int, default=0)
    ap.add_argument("--fp8-scope", default="ffn")
    ap.add_argument("--fp8-backward", type=int, default=1)
    ap.add_argument("--sp", type=int, default=1)
    ap.add_argument("--dp", type=int, default=0)
    ap.add_argument("--accumulate", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--ctx-len", type=int, default=0)
    args = ap.parse_args()

    rundir = RUNROOT / args.tag
    proj = rundir / "proj"
    rundir.mkdir(parents=True, exist_ok=True)
    proj.mkdir(parents=True, exist_ok=True)
    log = rundir / "train_stdout.log"
    result_path = rundir / "result.json"
    baseline = gpu_sample()

    env = os.environ.copy()
    env["PATH"] = ENV_PREFIX + "/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = str(ROOT)
    env["TORCH_EXTENSIONS_DIR"] = "/tmp/rwkv_cuda_ext_921_sp_gpu3"
    env["TORCH_CUDA_ARCH_LIST"] = "9.0"
    env["TORCH_WARM_POOL"] = "0"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(free_port())
    env["DATA_FILE"] = args.data_file
    if args.ctx_len:
        env["CTX_LEN"] = str(args.ctx_len)
    env["PROJ_DIR"] = str(proj)
    env["EPOCH_STEPS"] = "1000"
    env["EPOCH_COUNT"] = "1"
    env["EPOCH_SAVE"] = "0"
    env["SFT_ONE_PASS"] = "0"
    env["SAVE_EVERY_N_STEPS"] = "0"
    env["SFT_TRAIN_SHUFFLE"] = "1"
    env["SP_SIZE"] = str(args.sp)
    env["DP_SIZE"] = str(args.dp)
    env["ACCUMULATE_GRAD_BATCHES"] = str(args.accumulate)
    env["FP8"] = str(args.fp8)
    env["FP8_SCOPE"] = args.fp8_scope
    env["FP8_BACKWARD"] = str(args.fp8_backward)
    env["GRAD_CP"] = "1"
    env["MICRO_BSZ"] = "1"
    env["WANDB_PROJECT"] = ""
    cmd = ["bash", str(ROOT / "run_28b_distill_sft.sh")]

    start = time.monotonic()
    peak = [x[0] for x in baseline]
    peak_util = [x[1] for x in baseline]
    seen = {}
    seen_mem = {}
    last_sample = 0.0
    status = "timeout"
    buf = ""
    with open(log, "w") as logf:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while True:
            now = time.monotonic()
            if proc.poll() is not None:
                status = "exited"
                break
            if now - last_sample >= 0.5:
                try:
                    for i, (mem, util) in enumerate(gpu_sample()):
                        if i < len(peak):
                            peak[i] = max(peak[i], mem)
                            peak_util[i] = max(peak_util[i], util)
                except Exception:
                    pass
                last_sample = now
                try:
                    buf = log.read_text(errors="replace")
                except OSError:
                    buf = ""
                counts = [int(x) for x in re.findall(r"\|\s*(\d+)/1000\s+\[", buf)]
                for count in set(counts):
                    if count > 0 and count not in seen:
                        seen[count] = round(time.monotonic() - start, 2)
                        seen_mem[count] = round(peak[0], 1)
                if counts and max(counts) >= args.steps:
                    status = "ok"
                    break
            if now - start > args.timeout:
                status = "timeout"
                break
            time.sleep(0.25)
        end_steps = time.monotonic() - start
        if status != "exited":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        time.sleep(2)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        buf = log.read_text(errors="replace")
    except OSError:
        buf = ""
    counts = [int(x) for x in re.findall(r"\|\s*(\d+)/1000\s+\[", buf)]
    completed = max(counts) if counts else 0
    oom = bool(re.search(r"out of memory|OutOfMemory|Cuda failure 2|CUDA out of memory", buf, re.I))
    if status == "exited":
        status = "oom" if oom else "failed"
    elif oom:
        status = "oom"
    real_it = [float(x) for x in re.findall(r"REAL it/s=([0-9.]+)", buf)]
    losses = re.findall(r"loss=([0-9.]+)", buf)
    result = {
        "tag": args.tag, "fp8": args.fp8, "fp8_scope": args.fp8_scope,
        "fp8_backward": args.fp8_backward, "sp": args.sp, "dp": args.dp,
        "accumulate": args.accumulate, "data_file": args.data_file,
        "ctx_len": args.ctx_len,
        "status": status, "returncode": proc.returncode, "target_steps": args.steps,
        "completed_steps": completed, "wall_seconds": round(end_steps, 2),
        "step_seen_wall_seconds": {str(k): v for k, v in sorted(seen.items())},
        "step_seen_mem_mib_gpu0": {str(k): v for k, v in sorted(seen_mem.items())},
        "peak_mem_mib": [round(x, 1) for x in peak],
        "peak_mem_max_mib": round(max(peak), 1),
        "peak_mem_max_gib": round(max(peak) / 1024, 2),
        "baseline_mem_mib": [round(x[0], 1) for x in baseline],
        "peak_util": [round(x, 1) for x in peak_util],
        "realtime_it_per_s": real_it,
        "step_seconds_from_realtime": [round(1.0 / x, 3) for x in real_it if x > 0],
        "last_loss": float(losses[-1]) if losses else None,
        "log_path": str(log), "proj_dir": str(proj),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if status == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
