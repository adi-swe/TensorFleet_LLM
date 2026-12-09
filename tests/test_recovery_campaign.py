import json

import pytest

from tensorfleet.experiments.recovery import run_recovery_campaign


@pytest.mark.integration
def test_recovery_campaign_keeps_failed_holdout_out_of_calibration(tmp_path):
    output = tmp_path / "campaign"
    report = run_recovery_campaign(
        output,
        steps=4,
        repeats=1,
        world_size=1,
        calibration_cadences=(2,),
        calibration_failure_steps=(3,),
        holdout_cadences=(3,),
        holdout_failure_steps=(0,),
    )

    profile = json.loads((output / "recovery-profile.json").read_text())
    assert profile["calibration_runs"] == ["calibration-c2-s3-r0"]
    assert profile["restart_seconds"] == report["calibration"][0]["observation"]["recovery_seconds"]
    (holdout,) = report["holdouts"]
    assert holdout["run"] == "holdout-c3-s0-r0"
    assert not (output / holdout["run"] / "metrics-attempt-0.jsonl").exists()
    assert holdout["observation"]["replayed_steps"] == 0
    assert holdout["observation"]["resumed_at_step"] == 0
    assert report["all_holdout_replay_counts_match"]
    assert json.loads((output / "recovery-report.json").read_text())["holdouts"] == [holdout]


def test_recovery_campaign_rejects_overlapping_settings_before_creating_output(tmp_path):
    output = tmp_path / "campaign"
    with pytest.raises(ValueError, match="must be disjoint"):
        run_recovery_campaign(output, holdout_cadences=(2,), holdout_failure_steps=(7,))
    assert not output.exists()
