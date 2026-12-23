#!/usr/bin/env python3
"""Deterministic proportional sampling of the 28B SFT source tree.

The required 30B_自我认知_全量合并.jsonl file is copied in full. Every other
.jsonl file keeps a fixed fraction of its non-empty lines, using a per-file
deterministic RNG so the operation is reproducible.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.sft_binidx import normalize_input_paths

FULL_FILE_NAME = "30B_自我认知_全量合并.jsonl"


def sample_one(src: Path, src_root: Path, dst_root: Path, ratio: float, seed: int):
    rel = src.relative_to(src_root)
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.name == FULL_FILE_NAME:
        shutil.copy2(src, dst)
        lines = 0
        nbytes = 0
        with open(src, "rb") as f:
            for line in f:
                if line.strip():
                    lines += 1
                nbytes += len(line)
        return {
            "source": str(src), "output": str(dst), "mode": "full_copy",
            "input_lines": lines, "sampled_lines": lines,
            "input_bytes": nbytes, "sampled_bytes": dst.stat().st_size,
        }

    rng = random.Random((int(seed) << 32) ^ zlib.crc32(str(rel).encode("utf-8")))
    total = kept = in_bytes = out_bytes = 0
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for line in fi:
            if not line.strip():
                continue
            total += 1
            in_bytes += len(line)
            if rng.random() < ratio:
                fo.write(line)
                kept += 1
                out_bytes += len(line)
    return {
        "source": str(src), "output": str(dst), "mode": "bernoulli_lines",
        "input_lines": total, "sampled_lines": kept,
        "input_bytes": in_bytes, "sampled_bytes": out_bytes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/mnt/data/Datas/SFT_RWKV7_28B")
    ap.add_argument("--output", default="/mnt/data/Datas/SFT_RWKV7_28B_sample_16G_20261222")
    ap.add_argument("--ratio", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    src_root = Path(args.source).expanduser().resolve()
    dst_root = Path(args.output).expanduser().resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in normalize_input_paths(str(src_root))]
    start = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(sample_one, p, src_root, dst_root, args.ratio, args.seed): p for p in paths}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            if i % 10 == 0 or i == len(paths):
                print(
                    json.dumps({
                        "done_files": i, "total_files": len(paths),
                        "elapsed_s": round(time.monotonic() - start, 1),
                        "sampled_gib": round(sum(x["sampled_bytes"] for x in results) / 2**30, 2),
                        "last": Path(r["source"]).name,
                    }, ensure_ascii=False),
                    flush=True,
                )
    results.sort(key=lambda x: x["source"])
    manifest = {
        "source_root": str(src_root),
        "output_root": str(dst_root),
        "ratio_other_files": args.ratio,
        "full_copy_file": FULL_FILE_NAME,
        "seed": args.seed,
        "files": results,
        "totals": {
            "files": len(results),
            "input_bytes": sum(x["input_bytes"] for x in results),
            "sampled_bytes": sum(x["sampled_bytes"] for x in results),
            "input_lines": sum(x["input_lines"] for x in results),
            "sampled_lines": sum(x["sampled_lines"] for x in results),
        },
        "elapsed_s": round(time.monotonic() - start, 1),
    }
    manifest_path = dst_root / "sampling_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE " + json.dumps(manifest["totals"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
