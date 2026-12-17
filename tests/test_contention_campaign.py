import json

import pytest

from tensorfleet.experiments import contention


def test_training_overlap_excludes_concurrent_startup():
    second = 10**9
    jobs = [
        dict(start_ns=0, end_ns=5 * second, loop_start_ns=second, loop_end_ns=3 * second),
        dict(start_ns=second, end_ns=6 * second, loop_start_ns=2 * second, loop_end_ns=4 * second),
    ]
    trial = contention._summarize(jobs, 12)
    assert trial["common_loop_seconds"] == 1
    assert trial["valid_overlap"]
    assert trial["makespan_seconds"] == 6
    assert trial["steps_per_second"] == 4
    jobs[1]["loop_start_ns"] = 3 * second
    assert not contention._summarize(jobs, 12)["valid_overlap"]


@pytest.mark.parametrize("jobs", [[], [0], [1, 1], [True]])
def test_invalid_counts_leave_no_output(tmp_path, jobs):
    with pytest.raises(ValueError):
        contention.run_contention_campaign(tmp_path / "out", jobs=jobs)
    assert not (tmp_path / "out").exists()


def test_campaign_retains_invalid_trials(tmp_path, monkeypatch):
    def trial(config, path, count):
        assert config.world_size == 2 and config.device == "cpu" and config.max_restarts == 0
        return {"directory": path.name, "valid_overlap": count == 1}

    monkeypatch.setattr(contention, "_trial", trial)
    root = tmp_path / "run"
    report = contention.run_contention_campaign(root, jobs=[1, 2], repeats=2)
    assert not report["passed"]
    assert len({row["directory"] for row in report["trials"]}) == 4
    assert json.loads((root / "contention.json").read_text()) == report
    with pytest.raises(FileExistsError):
        contention.run_contention_campaign(root)


@pytest.mark.integration
def test_two_real_gloo_jobs(tmp_path):
    root = tmp_path / "run"
    report = contention.run_contention_campaign(root, jobs=[2], steps=30, repeats=1)
    (trial,) = report["trials"]
    assert len(trial["jobs"]) == 2
    assert report["passed"] and trial["common_loop_seconds"] > 0
    assert trial["steps_per_second"] == pytest.approx(60 / trial["makespan_seconds"])
    for job in trial["jobs"]:
        assert job["start_ns"] <= job["loop_start_ns"] < job["loop_end_ns"] <= job["end_ns"]
        assert job["checkpoint_seconds"] > 0
        folder = root / trial["directory"] / job["job"]
        complete = json.loads((folder / "lifecycle-attempt-0.jsonl").read_text().splitlines()[-1])
        writes = complete["checkpoint_writes"]
        assert [w["next_step"] for w in writes] == [0, 20, 30]
        assert job["checkpoint_count"] == 3
        assert writes[-1]["bytes"] == (folder / "checkpoint.pt").stat().st_size
        assert job["checkpoint_bytes"] == sum(w["bytes"] for w in writes)
        assert all(w["bytes"] > 0 for w in writes)


def test_memory_pressure_counter_scope_and_resets(tmp_path):
    assert contention._memory_counters(tmp_path) == {}
    (tmp_path / "memory.events").write_text("high 12\nmax 9\noom 1\noom_kill 0\nlow 1\n")
    (tmp_path / "memory.stat").write_text("anon 999\npgscan_direct 17\n")
    (tmp_path / "memory.pressure").write_text(
        "some avg10=0.01 avg60=0.00 avg300=0.01 total=103\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=4\n"
    )
    before = contention._memory_counters(tmp_path)
    assert before == dict(
        high=12, max=9, oom=1, oom_kill=0, pgscan_direct=17, some_stall_us=103, full_stall_us=4
    )
    after = dict(high=15, max=1, oom=1, pgscan_direct=35, some_stall_us=115)
    assert contention._memory_delta(before, after) == dict(
        high=3, oom=0, pgscan_direct=18, some_stall_us=12
    )
    assert contention._memory_delta({}, after) is None
    assert contention._memory_delta(before, {"high": 1}) is None


def test_unified_cgroup_scope(tmp_path):
    membership = tmp_path / "cgroup"
    assert contention._current_cgroup(membership, tmp_path) is None
    assert contention._memory_counters(None) == {}
    membership.write_text("0::/\n")
    assert contention._current_cgroup(membership, tmp_path) == tmp_path
    membership.write_text("1:cpu:/old\n0::/user.slice/session.scope\n")
    assert contention._current_cgroup(membership, tmp_path) == tmp_path / "user.slice/session.scope"
    membership.write_text("0::/../foreign\n")
    assert contention._current_cgroup(membership, tmp_path) is None
