# Profiling and simulation validation

Run a calibration campaign in a fresh directory after installing TensorFleet
with the [README setup instructions](../README.md#quick-start-macos-apple-silicon).

```sh
tensorfleet benchmark-simulation --output runs/profile-campaign --steps 100 --repeats 3
```

The campaign uses two CPU/Gloo workers. It profiles one successful calibration
run and compares its predictions with independent baseline, frequent checkpoint,
and controlled straggler runs. Read `profile.json` for the measured cost inputs
and `validation.json` for measured and predicted times and per-run errors. The
default 25% error threshold applies to both timing scopes in every case. The CLI
returns exit code 2 if a case exceeds it.

Use the calibration run to try a checkpoint cadence offline:

```sh
tensorfleet search-candidates --profile runs/profile-campaign/calibration \
  --checkpoint-intervals 1 2 4 8 --fail-step 5
```

Keep the model, device, worker count and data settings fixed for comparisons.
Collect new calibration data if those settings change. The injected delays
exercise a controlled straggler scenario. Real shared resource contention and
restart warm-up still need separate calibration.

See the [metrics reference](metrics.md) and
[accuracy validation contract](architecture.md#accuracy-validation).

## Phase 2 recovery calibration

The first experiment compares a clean training run with the same workload
under one injected worker failure. Use fresh output directories:

```sh
tensorfleet train --device cpu --world-size 2 --steps 20 --checkpoint-every 4 \
  --output runs/phase2-clean
tensorfleet train --device cpu --world-size 2 --steps 20 --checkpoint-every 4 \
  --fail-step 7 --fail-rank 1 --output runs/phase2-recovery
tensorfleet simulate --profile runs/phase2-clean --cost-profile --steps 20 \
  --checkpoint-every 4 --fail-step 7
```

In the kickoff trial, recovery resumed at step 4, replayed steps 4–6, and
produced the same final model tensors as the clean run. The simulator also
predicted three replayed steps. The two measured recovery attempts took
3.50 seconds in total, while the simulator projected 8.02 seconds using
lifecycle costs from the clean run. These figures come from one pair of runs.

### CPU recovery pilot

The pilot used two CPU/Gloo workers and 20 steps per run. It paired failure
steps 7 and 10 with checkpoint cadences of 2 and 4 steps. Each pairing ran twice,
with one clean reference run per cadence. All eight failed runs recovered the
same final model tensors as their corresponding clean run, and the simulator
matched the replay count in all eight.

The median replacement startup was 887 ms across the eight failure runs.
Median detection delay was 37 ms, worker teardown was 5.8 ms, and the restart
decision took 0.094 ms. Detection includes writing the injection marker and
supervisor polling. Replay work is accounted for separately from these costs.

For each pairing, use the first failure run for calibration and the second for
evaluation. Sum detection, teardown, decision and replacement startup for each
calibration run, then use the median of those four sums as the simulator's
`restart_seconds` override. The pilot estimate was 0.953 seconds.

Mean absolute relative elapsed-time error on the four holdout runs fell from
**29.8%** with the clean-profile restart assumption to **8.9%** with the measured
override. The measured comparison sums the two attempt durations. The holdouts
were separate executions of the same four settings on one host. The next
campaign should include failure settings excluded from calibration.

### Single-worker Apple MPS pilot

The local Apple GPU ran the same eight 20-step failure trials with one MPS
worker and failure injection on rank 0. The simulator matched all eight replay
counts. The stochastic MPS recovery integration test passed. Across the pilot,
optimizer state stayed within the existing tolerance and MPS RNG state matched
exactly.

Five of eight recovered models exceeded the existing parameter tolerance in
the attention key projection bias, with a maximum absolute parameter
difference of `6.15e-5`. One of two clean-to-clean comparisons also exceeded the
tolerance in that bias. Evaluating the checkpoints on four fixed CPU batches per
trial gave a maximum logit difference of `4.77e-7`, within tolerance in all eight
trials. This shows the drift can occur without a restart, while the parameter
comparison still fails in some runs.

The four MPS holdouts had mean elapsed-time error of **9.3%** with the
clean-profile restart assumption and **10.3%** with the measured MPS restart
override of 1.312 seconds. Keep both baselines in future evaluations.

### Expanded recovery campaign

Run the packaged experiment once per device in a fresh output directory:

```sh
tensorfleet benchmark-recovery --device cpu --output runs/recovery-cpu
tensorfleet benchmark-recovery --device mps --output runs/recovery-mps
```

By default, each campaign runs 20 steps with three repeats for every
checkpoint cadence and failure-step pair. Calibration uses cadences 2 and 4
and failure steps 7 and 10. Holdouts use cadences 3 and 5 and failure steps 0
and 13. The first-step failure exercises recovery before any optimizer update.
The CLI accepts custom splits and rejects a cadence and failure-step pair that
appears in both.

Each tested cadence has its own clean timing reference. Only failed calibration
runs contribute to the median restart estimate in `recovery-profile.json`.
`recovery-report.json` includes the measured recovery breakdown, observed replay,
baseline and calibrated predictions, and per-run absolute relative error.
Elapsed time is the sum of the two measured attempt durations. Raw training
artifacts are kept in the same output directory.

On the local Mac, each backend completed 12 calibration failures and 12 holdout
failures, plus four clean references. The simulator matched all 24 holdout
replay counts. On two-worker CPU/Gloo, the fitted restart estimate was
0.934 seconds and mean holdout timing error fell from **17.9% to 5.6%**.
On single-worker MPS, the estimate was 0.886 seconds and mean error fell from
**6.4% to 3.3%**. These results cover unseen combinations, cadences, and
failure steps on the same host. The earlier MPS pilot worsened with calibration,
so both predictions remain useful in the reports.

## Phase 3 local contention pilot

On 2026-12-17, a Linux cloud instance with a four-CPU quota ran the following
campaign with two Gloo workers per job and one compute thread per worker.

```bash
GLOO_SOCKET_IFNAME=lo tensorfleet benchmark-contention --output runs/phase3-sync
```

All 15 trials completed. Each of the 35 jobs recorded 200 steps, saving
initially and every 20 steps. All ten multi-job trials had a positive common
training interval. Values below are medians across five trials per row,
except checkpoint time, which is the median total per job at each concurrency.

| Jobs | Makespan (s) | Job steps/s | Common loop (s) | Host CPU (%) | Peak host memory (%) | Checkpoints (s/job) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.852 | 34.179 | 1.136 | 42.1 | 4.7 | 0.087 |
| 2 | 6.033 | 66.306 | 1.437 | 72.5 | 5.7 | 0.088 |
| 4 | 12.716 | 62.912 | 2.544 | 75.6 | 8.3 | 0.151 |

The two-job configuration had the highest median throughput in this pilot.
Startup and synchronization contribute to makespan. Host utilization includes
other processes. Checkpoint time includes synchronization and serialization.
See the [measurement definitions](architecture.md#local-contention-measurements).
Keep these exploratory observations separate from future holdout results.

## Phase 3 resource measurements

On 2026-12-17, a Linux CPU/Gloo run with a four-CPU quota and 32 GiB cgroup
memory limit used the default campaign settings.

```bash
GLOO_SOCKET_IFNAME=lo tensorfleet benchmark-contention --output runs/phase3-resource-metrics
```

All 15 trials passed. All ten multi-job trials shared a training interval
across every job. Each concurrency level had five repetitions. The timing
columns below show medians. Checkpoint volume was constant across repetitions
at a given concurrency.

| Jobs | Makespan (s) | Job steps/s | Saves per trial | Serialized bytes per trial |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11.621 | 17.210 | 11 | 2,036,239 |
| 2 | 17.166 | 23.303 | 22 | 4,072,478 |
| 4 | 31.786 | 25.168 | 44 | 8,144,956 |

Each of 35 jobs wrote an initial checkpoint of 77,549 bytes followed by
ten saves of 195,869 bytes at steps 20 through 200. The 385 saves totaled
71,268,365 serialized bytes. For each job we checked the write sequence,
summed sizes from the lifecycle record and matched the last size to the
retained checkpoint. The [integration test](../tests/test_contention_campaign.py)
also covers a final step outside the periodic schedule.

All trials reported zero direct reclaim scans, high and hard limit events,
out-of-memory events and kills. The high threshold was disabled. The kernel
did not expose memory pressure stall times, so stall duration is unknown.
See the [counter definitions](metrics.md#contention-resource-metrics).
These exploratory measurements cannot isolate instrumentation overhead or
establish an optimal job count. Reserve new settings for held-out evaluation.
