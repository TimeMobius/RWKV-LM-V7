"""CPU-only Gloo tests for Ulysses collectives and subgroup boundaries."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_ulysses_autograd_and_subgroup_boundaries_cpu() -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["GLOO_SOCKET_IFNAME"] = "lo"
    env["OMP_NUM_THREADS"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            "4",
            f"--master_port={_free_port()}",
            str(ROOT / "tests" / "sp_comm_worker.py"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    assert "PASS boundary_prev forward/backward SP=4 base=0" in result.stdout
    assert "PASS boundary_prev subgroup base=0/2 forward/backward" in result.stdout
    assert "_SeqToHeads/_HeadsToSeq forward/backward" in result.stdout
