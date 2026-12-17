"""Measure concurrent local training with independent Gloo rendezvous directories."""

import json
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import psutil

from tensorfleet.controller.executor import run_training
from tensorfleet.training.device import resolve_config


def _current_cgroup(membership=Path("/proc/self/cgroup"), mount=Path("/sys/fs/cgroup")):
    """Locate this process in the visible unified hierarchy, including systemd scopes."""
    try:
        for line in membership.read_text().splitlines():
            if line.startswith("0::/"):
                relative = line[4:]
                if ".." not in Path(relative).parts and not Path(relative).is_absolute():
                    return mount / relative
    except OSError:
        pass
    return None


def _memory_counters(root):
    """Read cumulative cgroup v2 pressure signals where the kernel exposes them."""
    if root is None:
        return {}
    counters = {}
    for filename, names in (
        ("memory.events", ("high", "max", "oom", "oom_kill")),
        ("memory.stat", ("pgscan_direct",)),
    ):
        try:
            for line in (root / filename).read_text().splitlines():
                name, value = line.split()
                if name in names:
                    counters[name] = int(value)
        except (OSError, ValueError):
            continue
    try:
        for line in (root / "memory.pressure").read_text().splitlines():
            fields = line.split()
            if fields and fields[0] in ("some", "full") and fields[-1].startswith("total="):
                counters[fields[0] + "_stall_us"] = int(fields[-1][6:])
    except (OSError, ValueError):
        pass
    return counters


def _memory_delta(before, after):
    """Omit unavailable or reset counters instead of reporting false zeroes."""
    return {
        name: after[name] - value
        for name, value in before.items()
        if name in after and after[name] >= value
    } or None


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
        "checkpoint_bytes": sum(write["bytes"] for write in complete["checkpoint_writes"]),
        "checkpoint_count": len(complete["checkpoint_writes"]),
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
    cgroup = _current_cgroup()
    before = _memory_counters(cgroup)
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
        "cgroup_memory": _memory_delta(before, _memory_counters(cgroup)),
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
