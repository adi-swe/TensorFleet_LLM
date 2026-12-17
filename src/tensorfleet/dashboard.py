"""Read-only local dashboard. Only expose selected values from known artifacts."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, PositiveInt


class Record(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, strict=True)


class Job(Record):
    job: str
    start_ns: int
    end_ns: int
    loop_start_ns: int
    loop_end_ns: int
    checkpoint_seconds: float
    checkpoint_bytes: int | None = None
    checkpoint_count: int | None = None
    id: str | None = None


class MemoryPressure(Record):
    high: int | None = None
    max: int | None = None
    oom: int | None = None
    oom_kill: int | None = None
    pgscan_direct: int | None = None
    some_stall_us: int | None = None
    full_stall_us: int | None = None


class Trial(Record):
    cgroup_memory: MemoryPressure | None = None
    directory: str
    concurrency: PositiveInt
    makespan_seconds: float
    steps_per_second: float
    host_cpu_percent: float | None = None
    peak_host_memory_percent: float | None = None
    common_loop_seconds: float
    valid_overlap: bool
    jobs: list[Job]


class Campaign(Record):
    kind: Literal["measured"]
    steps_per_job: PositiveInt
    repeats: PositiveInt
    requested_jobs: list[PositiveInt]
    trials: list[Trial]


class Step(Record):
    attempt: int
    step: int
    loss: float | None = None
    tokens_per_second: float | None = None
    checkpoint_seconds: float | None = None


class Decision(Record):
    action: Literal["restart", "stop"]


class Event(Record):
    attempt: int
    failed: bool
    elapsed_seconds: float
    decision: Decision | None = None


def identifier(path):
    return hashlib.sha256(str(path).encode()).hexdigest()[:20]


def readable(path):
    return not path.is_symlink() and path.is_file()


def inventory(root):
    for directory, folders, files in os.walk(root):
        folders[:] = [f for f in folders if not f.startswith(".")]
        for filename in ("contention.json", "run.json"):
            path = Path(directory) / filename
            if filename in files and readable(path):
                yield identifier(path), path


def rows(path, schema):
    if readable(path):
        with path.open("rb") as stream:
            for line in stream:
                try:
                    yield schema.model_validate_json(line)
                except ValueError:
                    yield None


def summary(path, root):
    name = str(path.parent.relative_to(root)) if path.parent != root else root.name
    campaign = path.name == "contention.json"
    item = dict(
        id=identifier(path),
        name=name,
        campaign=campaign,
        backend="gloo" if campaign else "unknown",
        status="Incomplete",
    )
    try:
        if campaign:
            data = Campaign.model_validate_json(path.read_bytes())
            expected = data.repeats * len(data.requested_jobs)
            item.update(count=len(data.trials), expected=expected)
            if expected and len(data.trials) == expected:
                item["status"] = (
                    "Complete"
                    if all(t.valid_overlap and len(t.jobs) == t.concurrency for t in data.trials)
                    else "Invalid overlap"
                )
        else:
            backend = json.loads(path.read_bytes())["execution"]["backend"]
            item["backend"] = backend if backend in ("gloo", "nccl", "single", "mps") else "single"
            last = None
            for last in rows(path.parent / "events.jsonl", Event):
                pass
            if last:
                if not last.failed:
                    item["status"] = "Complete"
                elif not last.decision or last.decision.action == "stop":
                    item["status"] = "Failed"
    except (OSError, ValueError, TypeError, KeyError):
        item["status"] = "Unreadable"
    return item


def create_app(root: Path, static: Path | None = None):
    root = root.resolve()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/api/experiments")
    def experiments():
        return sorted(
            [summary(path, root) for _, path in inventory(root)],
            key=lambda x: (not x["campaign"], x["name"]),
        )

    @app.get("/api/experiments/{key}")
    def detail(key: str, offset: int = Query(0, ge=0), limit: int = Query(250, ge=1, le=1000)):
        index = dict(inventory(root))
        path = index.get(key)
        if path is None:
            raise HTTPException(404, "Unknown experiment")
        folder = path.parent
        if path.name == "contention.json":
            try:
                data = Campaign.model_validate_json(path.read_bytes())
            except (OSError, ValueError):
                raise HTTPException(422, "Invalid campaign report") from None
            for trial in data.trials:
                for job in trial.jobs:
                    run = identifier(folder / trial.directory / job.job / "run.json")
                    job.id = run if run in index else None
            return data
        events = list(rows(folder / "events.jsonl", Event))
        files = []
        for entry in folder.iterdir():
            match = re.fullmatch(r"metrics-attempt-([0-9]+)\.jsonl", entry.name)
            if match:
                files.append((int(match[1]), entry))
        steps = []
        skipped = events.count(None)
        count = 0
        for _, file in sorted(files):
            for row in rows(file, Step):
                if row is None:
                    skipped += 1
                else:
                    if offset <= count < offset + limit:
                        steps.append(row)
                    count += 1
        return dict(events=[e for e in events if e], steps=steps, total=count, skipped=skipped)

    if static:
        app.mount("/", StaticFiles(directory=static, html=True))
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        create_app(Path(os.getenv("TENSORFLEET_RUNS", "runs")), Path("ui/out")),
        host="127.0.0.1",
        port=int(os.getenv("UI_PORT", "8000")),
    )
