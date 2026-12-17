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
        assert (root / trial["directory"] / job["job"] / "checkpoint.pt").is_file()
