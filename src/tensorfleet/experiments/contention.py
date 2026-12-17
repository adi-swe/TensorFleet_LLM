"""Measure concurrent local training with independent Gloo rendezvous directories."""

import json
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import psutil

from tensorfleet.controller.executor import run_training
from tensorfleet.training.device import resolve_config


def _job(config, path, barrier):
    start = time.monotonic_ns()
    run_training(config, path, start_barrier=barrier)
    end = time.monotonic_ns()
    lifecycle = (path / "lifecycle-attempt-0.jsonl").read_text().splitlines()
    ready, complete = map(json.loads, lifecycle)
    metrics = (path / "metrics-attempt-0.jsonl").read_text().splitlines()
    if len(metrics) != config.steps:
        raise ValueError(f"Incomplete step metrics in {path}")
    return {
        "job": path.name,
        "start_ns": start,
        "end_ns": end,
        "duration_seconds": (end - start) / 1e9,
        "loop_start_ns": complete["loop_start_ns"],
        "loop_end_ns": complete["loop_end_ns"],
        "checkpoint_seconds": ready["initial_checkpoint_seconds"]
        + sum(json.loads(line)["checkpoint_seconds"] for line in metrics),
    }


def _summarize(records, steps):
    makespan = (
        max(job["end_ns"] for job in records) - min(job["start_ns"] for job in records)
    ) / 1e9
    common = min(job["loop_end_ns"] for job in records) - max(
        job["loop_start_ns"] for job in records
    )
    return {
        "jobs": records,
        "makespan_seconds": makespan,
        "steps_per_second": steps * len(records) / makespan,
        "common_loop_seconds": max(0, common) / 1e9,
        "valid_overlap": len(records) == 1 or common > 0,
    }


def _trial(config, path, count):
    path.mkdir()
    barrier = mp.get_context("spawn").Barrier(count * config.world_size)
    peak_memory = psutil.virtual_memory().percent
    psutil.cpu_percent()
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(_job, config, path / f"job-{i}", barrier) for i in range(count)]
        pending = futures
        while pending:
            _, pending = wait(pending, timeout=0.1)
            peak_memory = max(peak_memory, psutil.virtual_memory().percent)
        records = [future.result() for future in futures]
    return {
        "directory": path.name,
        "concurrency": count,
        "host_cpu_percent": psutil.cpu_percent(),
        "peak_host_memory_percent": peak_memory,
        **_summarize(records, config.steps),
    }


def run_contention_campaign(output, jobs=(1, 2, 4), steps=200, repeats=5, checkpoint_every=20):
    if not jobs or any(type(n) is not int or n < 1 for n in (*jobs, repeats)):
        raise ValueError("Provide positive job counts and repeats")
    if len(set(jobs)) != len(jobs):
        raise ValueError("Provide distinct job counts")
    config = resolve_config(
        device="cpu", world_size=2, steps=steps, checkpoint_every=checkpoint_every, max_restarts=0
    )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "kind": "measured",
        "synchronized_start": True,
        "passed": False,
        "steps_per_job": steps,
        "checkpoint_every": checkpoint_every,
        "requested_jobs": list(jobs),
        "repeats": repeats,
        "trials": [],
    }
    for repeat in range(repeats):
        for count in jobs:
            trial = _trial(config, root / f"repeat-{repeat}-jobs-{count}", count)
            report["trials"].append(trial)
            report["passed"] = len(report["trials"]) == repeats * len(jobs) and all(
                row["valid_overlap"] for row in report["trials"]
            )
            temporary = root / "contention.json.tmp"
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(root / "contention.json")
    return report
