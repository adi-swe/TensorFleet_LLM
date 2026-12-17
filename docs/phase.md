# TensorFleet phase checklist

**Phase 2 complete. Phase 3 is in progress.**

**Last updated: 2026-12-17**

Check off a task when it has been verified. Link the relevant test, run, or
documentation when recording a result. Phase 4 is proposed.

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

## Phase 3 — Contention and controller evaluation · In progress

Does simulator access help an LLM controller complete more training runs or
reduce elapsed time enough to justify inference latency and cost? Compare it
with deterministic policies and the same LLM without simulator access.
The tools and thresholds below are proposed. Record results even when a
baseline wins or a target is missed.

- [x] **3.1 Measure contention.** Run 1, 2 and 4 concurrent local CPU/Gloo
  jobs at least five times per configuration. Verify overlap from timestamps.
  Record per-job duration, overall makespan, throughput, CPU utilization,
  memory pressure and checkpoint I/O. The [CPU pilot](profiling.md#phase-3-local-contention-pilot)
  established the baseline. The [resource campaign](profiling.md#phase-3-resource-measurements)
  verified cgroup reclaim and limit counters and checkpoint bytes across 35 jobs.
  Stall timing was unavailable on this host.
- [ ] **3.2 Validate predictions.** Before fitting, reserve unseen concurrency
  levels, workloads and failure steps following the [holdout protocol](adr/0003-recovery-campaign-calibration-split.md).
  Compare the calibrated model with the current FIFO model and an uncontended
  baseline. Target ≤15% median absolute percentage error in held-out makespan.
- [ ] **3.3 Integrate costs.** Feed calibrated contention and Phase 2 recovery
  costs into offline checkpoint search. Test that checkpoint writes, restart
  time and replay are each charged once. Require exact replay counts on all
  completed injected-failure runs.
- [ ] **3.4 Establish baselines.** Compare fixed and simulator-selected checkpoint
  intervals offline. At each fixed interval, compare the rule-based controller
  and a simulation-guided policy on identical seeds, observations and restart
  budgets. Use a future-aware oracle only for offline scoring. Hide future
  failures from every evaluated policy and its tools.
- [ ] **3.5 Evaluate agents.** Use Inspect AI to run paired scenarios and score
  outcomes deterministically. Connect LiteLLM through the existing JSON command
  adapter and validate proposals with Pydantic. Compare the same model with and
  without bounded, read-only TensorFleet simulator calls. Keep the supervisor
  responsible for validating every `restart` or `stop` proposal. Use pytest
  fixtures to verify zero unsafe approvals, zero budget violations and safe
  stops on every malformed response, provider error or timeout.
- [ ] **3.6 Verify on real workers.** Preselect held-out cases and rerun the
  competing policies on CPU/Gloo. Compare final model tensors with clean
  references and measured times with predictions. Rank by correct completion
  rate first, then compare makespan including decision latency on paired
  successes. Count early stops and failures explicitly.
- [ ] **3.7 Publish reproducible results.** Version scenarios, seeds, profile
  splits, prompts, model settings and rerun commands. Track trials in MLflow
  and export separate measured and simulated reports with paired 95% confidence
  intervals. Include oracle agreement and time regret on comparable successes,
  recovery time, replay, wasted compute, decision consistency, invalid proposals,
  timeouts, safe stops, tool calls, latency, tokens and inference cost.

- [x] **Dashboard foundation.** Browse measured campaigns, trials and training
  attempts in the [local dashboard](ui.md). See the [browser tests](../ui/tests/dashboard.spec.ts).
- [ ] **Dashboard extensions.** Add monitoring, predictions and policy
  comparisons as the corresponding data becomes available.

## Phase 4 — Workloads and distributed scale · Proposed

- [ ] Validate CUDA/NCCL recovery on a two-GPU Linux host and add GPU CI coverage.
- [ ] Add a real dataset and verify reproducible recovery with data loading and
  prefetching.
- [ ] Define and validate multi-node execution and recovery contracts.
