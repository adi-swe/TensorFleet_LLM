# TensorFleet phase checklist

**Phase 2 complete. Phase 3 is next.**

**Last updated: 2026-12-09**

Check off a task when it has been verified. Link the relevant test, run, or
documentation when recording a result. Phases 3 and 4 are proposed.

## Phase 1 — Training and simulation foundation · Complete

- [x] Run training on CPU/Gloo and single-worker Apple MPS.
- [x] Verify checkpoint recovery after an injected worker failure.
- [x] Capture training measurements, simulate checkpoint and failure scenarios,
  and validate successful-run predictions against held-out runs.
- [x] Add offline checkpoint cadence search and guarded restart and stop decisions.
- [x] Run Linux and macOS CI, including virtual MPS recovery.

See the [architecture and verification history](architecture.md#architecture-maintenance-log).

## Phase 2 — Recovery calibration · Complete

- [x] Run a clean and an injected-failure CPU/Gloo baseline. Verify final model
  tensors and replay count. [Kickoff experiment](profiling.md#phase-2-recovery-calibration)
- [x] Measure failure detection, worker teardown, restart decision, and replacement
  worker startup separately. Track replay work on its own.
- [x] Collect repeated failure runs across injection steps and checkpoint cadences.
- [x] Fit a pilot simulator recovery cost and test it on separate runs. Report
  replay accuracy and elapsed-time error against the clean-profile baseline.
  [Pilot results](profiling.md#cpu-recovery-pilot)
- [x] Repeat the pilot on a single Apple MPS worker and check numerical recovery,
  replay counts, and timing against MPS clean runs.
  [MPS results](profiling.md#single-worker-apple-mps-pilot)
- [x] Package the campaign and recovery report as a repeatable experiment.
- [x] Repeat validation across more runs and failure settings, including settings
  excluded from calibration. [Expanded CPU and MPS results](profiling.md#expanded-recovery-campaign)

The packaged campaign produced a measured recovery profile and a held-out
report for each backend. The results describe injected failures on one Mac.

## Phase 3 — Contention and controller evaluation · Proposed

- [ ] Measure overlapping local jobs and validate the contention model against them.
- [ ] Compare checkpoint cadences and guarded controller policies offline using
  calibrated recovery and contention costs.
- [ ] Add a provider-backed LLM adapter and evaluate it against the rule-based
  controller within the existing restart and stop limits.

## Phase 4 — Workloads and distributed scale · Proposed

- [ ] Validate CUDA/NCCL recovery on a two-GPU Linux host and add GPU CI coverage.
- [ ] Add a real dataset and verify reproducible recovery with data loading and
  prefetching.
- [ ] Define and validate multi-node execution and recovery contracts.
