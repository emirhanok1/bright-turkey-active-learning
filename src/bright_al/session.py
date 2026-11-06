"""Kaggle session runner: jobs on every GPU in parallel, inside a wall-clock budget (protocol section 9).

Kaggle stops a batch session at 12 hours and the outputs of a killed session can be lost, so the runner terminates
its children at the deadline; every run resumes from its last checkpoint when started again.
"""
from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Job:
    name: str
    cmd: tuple[str, ...]
    cost: float   # relative duration, used only to balance the GPUs


def balance(jobs: Sequence[Job], n_slots: int) -> list[list[Job]]:
    """Longest job first onto the least loaded slot (LPT); each slot runs its jobs in that order."""
    slots, loads = [[] for _ in range(n_slots)], [0.0] * n_slots
    for job in sorted(jobs, key=lambda j: (-j.cost, j.name)):
        i = min(range(n_slots), key=lambda k: (loads[k], k))
        slots[i].append(job)
        loads[i] += job.cost
    return slots


def run_jobs(jobs: Sequence[Job], gpus: Sequence[int], deadline_s: float, log_dir: str | Path,
             poll_s: float = 10.0, log: Callable[[str], None] = print) -> dict[str, str]:
    """Each GPU runs its share one job after another; jobs still running at the deadline are terminated.

    Returns job name -> "done" | "failed (exit N)" | "stopped" | "not started". Child output goes to log_dir/<name>.log.
    """
    t0, log_dir = time.monotonic(), Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    queues = balance(jobs, len(gpus))
    status = {j.name: "not started" for j in jobs}
    running = {}                                         # slot -> (job, process, log file)

    def stamp() -> str:
        return f"[{(time.monotonic() - t0) / 3600:5.2f} h]"

    def start(i: int) -> None:
        if queues[i] and time.monotonic() - t0 < deadline_s:
            job = queues[i].pop(0)
            out = open(log_dir / f"{job.name}.log", "w", encoding="utf-8")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[i])}
            running[i] = (job, subprocess.Popen(list(job.cmd), stdout=out, stderr=subprocess.STDOUT, env=env), out)
            status[job.name] = "running"
            log(f"{stamp()} start {job.name} on GPU {gpus[i]}")

    for i in range(len(gpus)):
        start(i)
    while running:
        time.sleep(poll_s)
        for i, (job, proc, out) in list(running.items()):
            rc = proc.poll()
            if rc is None and time.monotonic() - t0 < deadline_s:
                continue
            if rc is None:                               # deadline: stop; the run resumes in the next session
                proc.terminate()
                proc.wait()
                status[job.name] = "stopped"
            else:
                status[job.name] = "done" if rc == 0 else f"failed (exit {rc})"
            out.close()
            del running[i]
            log(f"{stamp()} {status[job.name]}: {job.name}")
            if rc:
                tail = (log_dir / f"{job.name}.log").read_text(encoding="utf-8", errors="replace").splitlines(True)[-20:]
                log("".join(tail))
            start(i)
    return status
