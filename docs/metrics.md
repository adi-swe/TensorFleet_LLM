# Metrics reference

- **Per-step measurements** in `metrics-attempt-N.jsonl` include global mean loss,
  the slowest worker's step latency, and global tokens per second. Step latency
  includes training compute and any DDP synchronization. Checkpoint I/O and
  metrics overhead are recorded separately.
- **Lifecycle and supervisor measurements** in `lifecycle-attempt-N.jsonl` and
  `events.jsonl` describe training-loop time and attempt wall time, respectively.
  Supervisor events also separate monitoring, worker teardown, and decision
  times. The worker's injected-failure marker and the next attempt's ready record
  provide the points needed to estimate detection delay and replacement startup.
  Keep the attempt number when comparing records because a failed attempt can
  include progress that was later replayed.
- **Memory samples** include summed worker RSS and, for accelerator runs,
  device-specific allocator metrics. Summed RSS can double count shared pages.
  Apple MPS tensor and driver memory samples should be reported separately from
  RSS.
- **Simulation output** reports predicted elapsed time and replayed steps.
  A validation report compares those predictions with held-out measured runs.
  Report errors for the training loop and the full attempt separately.

Read [measurement scope](architecture.md#measurement-scope) for timing
boundaries and [profiling](profiling.md) for an example campaign.
