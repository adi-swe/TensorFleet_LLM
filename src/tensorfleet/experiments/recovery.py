"""Fit recovery costs from injected failures and evaluate on separate settings."""

import json
import statistics
from dataclasses import replace
from itertools import product
from pathlib import Path

from tensorfleet.experiments.failure_scenarios import with_worker_failure
from tensorfleet.simulator.calibration import load_timing_profile, predict, read_records


def _settings(cadences, failure_steps, steps):
    if not cadences or not failure_steps:
        raise ValueError("each split needs checkpoint cadences and failure steps")
    if any(type(n) is not int or not 1 <= n <= steps for n in cadences):
        raise ValueError("checkpoint cadences must be integers between 1 and steps")
    if any(type(n) is not int or not 0 <= n < steps for n in failure_steps):
        raise ValueError("failure steps must be integers between 0 and steps minus one")
    pairs = list(product(cadences, failure_steps))
    if len(set(pairs)) != len(pairs):
        raise ValueError("duplicate recovery settings")
    return pairs


def _observe_recovery(directory):
    events = read_records(directory / "events.jsonl")
    if len(events) != 2 or not events[0]["failed"] or events[1]["failed"]:
        raise ValueError(f"{directory}: expected one failed and one successful attempt")
    failed, recovered = events
    (injection,) = read_records(directory / "failure-attempt-0.jsonl")
    lifecycle = read_records(directory / "lifecycle-attempt-1.jsonl")
    ready = next(record for record in lifecycle if record["event"] == "ready")
    first_metrics = directory / "metrics-attempt-0.jsonl"
    # A failure before step zero has no successful first-attempt updates.
    completed = (
        {record["step"] for record in read_records(first_metrics)}
        if first_metrics.exists()
        else set()
    )
    resumed = read_records(directory / "metrics-attempt-1.jsonl")
    replayed = [record for record in resumed if record["step"] in completed]
    recovery = {
        "detection_seconds": failed["monitor_seconds"] - injection["seconds_since_start"],
        "worker_teardown_seconds": failed["worker_teardown_seconds"],
        "decision_seconds": failed["decision_seconds"],
        "replacement_startup_seconds": ready["startup_seconds"],
    }
    return {
        "kind": "measured",
        "failure_rank": injection["rank"],
        "resumed_at_step": ready["next_step"],
        "attempt_seconds": failed["elapsed_seconds"] + recovered["elapsed_seconds"],
        "replayed_steps": len(replayed),
        "replay_step_wall_seconds": sum(record["step_wall_seconds"] for record in replayed),
        "recovery_components": recovery,
        "recovery_seconds": sum(recovery.values()),
    }


def _predictions(profile, config, observation, restart_seconds):
    results = {}
    for label, estimate in (("baseline", None), ("calibrated", restart_seconds)):
        predicted = predict(profile, config, restart_seconds=estimate)
        measured = observation["attempt_seconds"]
        results[label] = {
            "kind": "simulated",
            "attempt_seconds": predicted.total_seconds,
            "replayed_steps": predicted.replayed_steps,
            "replay_matches": predicted.replayed_steps == observation["replayed_steps"],
            "absolute_relative_error": abs(predicted.total_seconds - measured) / measured,
        }
    return results


def run_recovery_campaign(
    output,
    steps=20,
    repeats=3,
    device="cpu",
    world_size=None,
    calibration_cadences=(2, 4),
    calibration_failure_steps=(7, 10),
    holdout_cadences=(3, 5),
    holdout_failure_steps=(0, 13),
):
    from tensorfleet.controller.executor import run_training
    from tensorfleet.training.device import resolve_config

    if type(repeats) is not int or repeats < 1 or type(steps) is not int or steps < 2:
        raise ValueError("campaign needs at least two steps and one repeat")
    if device not in {"cpu", "mps"}:
        raise ValueError("recovery campaign supports cpu or mps")
    calibration = _settings(calibration_cadences, calibration_failure_steps, steps)
    holdouts = _settings(holdout_cadences, holdout_failure_steps, steps)
    if set(calibration).intersection(holdouts):
        raise ValueError("calibration and holdout recovery settings must be disjoint")
    base = resolve_config(device=device, world_size=world_size, steps=steps)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)

    profiles = {}
    for cadence in sorted({cadence for cadence, _ in calibration + holdouts}):
        path = output / f"clean-c{cadence}"
        run_training(replace(base, checkpoint_every=cadence), path)
        profiles[cadence] = load_timing_profile(path)

    def run_split(label, settings):
        for cadence, step in settings:
            config = with_worker_failure(replace(base, checkpoint_every=cadence), step)
            for repeat in range(repeats):
                path = output / f"{label}-c{cadence}-s{step}-r{repeat}"
                run_training(config, path)
                yield {
                    "run": path.name,
                    "checkpoint_every": cadence,
                    "failure_step": step,
                    "repeat": repeat,
                    "observation": _observe_recovery(path),
                }

    samples = list(run_split("calibration", calibration))
    recovery_profile = {
        "kind": "measured_recovery_profile",
        "estimator": "median of observed recovery intervals",
        "restart_seconds": statistics.median(
            sample["observation"]["recovery_seconds"] for sample in samples
        ),
        "calibration_runs": [sample["run"] for sample in samples],
    }
    (output / "recovery-profile.json").write_text(json.dumps(recovery_profile, indent=2) + "\n")

    evaluation = list(run_split("holdout", holdouts))
    for case in evaluation:
        profile = profiles[case["checkpoint_every"]]
        config = {**profile.config, "fail_step": case["failure_step"]}
        case["predictions"] = _predictions(
            profile, config, case["observation"], recovery_profile["restart_seconds"]
        )
    report = {
        "kind": "recovery_validation",
        "device": base.device,
        "world_size": base.world_size,
        "steps": steps,
        "repeats": repeats,
        "clean_references": {
            cadence: Path(profile.source).name for cadence, profile in profiles.items()
        },
        "recovery_profile": recovery_profile,
        "calibration": samples,
        "holdouts": evaluation,
        "holdout_mean_absolute_relative_error": {
            label: statistics.mean(
                case["predictions"][label]["absolute_relative_error"] for case in evaluation
            )
            for label in ("baseline", "calibrated")
        },
        "all_holdout_replay_counts_match": all(
            prediction["replay_matches"]
            for case in evaluation
            for prediction in case["predictions"].values()
        ),
    }
    (output / "recovery-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
