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

## Contention resource metrics

Rank zero reports `checkpoint_writes` on successful attempt completion in
`lifecycle-attempt-N.jsonl`. Each entry pairs the saved `next_step` with
serialized `bytes` from the temporary file. The writer returns the count
after syncing the file, replacing the checkpoint and syncing the directory.
A fresh job includes the initial save at step zero. Resume does not rewrite
that initial checkpoint. Failed attempts can lack a completion record.

In `contention.json`, each job sums those entries into `checkpoint_count`
and `checkpoint_bytes`. These count logical bytes across all committed saves.
Physical device traffic can differ due to caching, metadata and compression.

Each trial records `cgroup_memory` as changes in Linux cgroup v2 counters
between worker launch preparation and completion of the supervisors. These
include any other work in the same cgroup and its descendants.

| Key | Kernel source | Meaning |
| --- | --- | --- |
| `pgscan_direct` | `memory.stat` | Pages scanned in direct reclaim |
| `high`, `max` | `memory.events` | High-limit throttling and hard-limit events |
| `oom`, `oom_kill` | `memory.events` | Out-of-memory events and processes killed |
| `some_stall_us`, `full_stall_us` | `memory.pressure` | Microseconds when at least one or all non-idle tasks stalled for memory |

Missing or decreasing counters are omitted. The field is null if no counter
pair is usable, including on macOS. A measured zero applies only to the
specific counter and time window. Host memory utilization is reported
separately. The dashboard shows unavailable values as dashes or a missing
data message and accepts reports from before these fields were added.
