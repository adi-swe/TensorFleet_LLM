# Phase 3 dashboard plan

**Proposed.** Start with a local, read-only dashboard for people running
[Phase 3 experiments](phase.md). The first question it should answer is
“Did adding more jobs improve throughput, and did those jobs actually overlap?”

## First release

Open **Experiments**, select a campaign, compare concurrency levels, then
open a trial and inspect an individual job. Preserve filters in the URL so
Back returns to the same comparison. Keep the CLI responsible for launching jobs.

| View | What the user sees | Evidence |
| --- | --- | --- |
| Experiments | Filter by campaign type, backend and completion state. Show trials recorded versus expected and flag incomplete data. | Nested run directories, `run.json`, `contention.json` |
| Contention | Compare median job steps/s and makespan by job count. Show individual trials, sample counts, host CPU and peak host memory. | Trial summaries in `contention.json` |
| Trial | Align job bars to the earliest supervisor start. Mark training windows and shade the common interval. Show checkpoint duration per job. | Job timestamps and overlap flag |
| Run | Plot loss and tokens/s by step. Separate attempts, mark checkpoint writes and correlate failures with restart or stop decisions. | [Step metrics, lifecycle records and supervisor events](metrics.md) |

Put the campaign name, backend, **Measured** label and last refresh time above
the charts. Show invalid trials in the table with the exclusion reason. Exclude
them from comparison medians and display the denominator. A single job is the
baseline. Missing measurements show as unavailable. Never infer that a job is
running from an incomplete file alone.

Use a left navigation rail on desktop and a compact menu on mobile. Stack charts
on narrow screens. Provide keyboard navigation, visible focus, chart data tables
and text labels for status. Keep units on axes and distinguish host utilization
from worker memory and job steps/s from tokens/s.

## Delivery sequence

- [ ] **1. Read artifacts.** Add an optional FastAPI service with typed summaries
  and paginated detail endpoints. Index a configured runs directory. Use opaque
  IDs for runs, campaigns and trials. Test empty, malformed and partially written
  files, including a truncated final JSONL line. Keep unaffected runs browsable.
- [ ] **2. Ship the first release.** Build the four views above with Next.js,
  TypeScript, Tailwind, shadcn/ui and Recharts. Add `make ui` for local startup
  and `make test-ui` for API, component and browser tests. Document installation,
  readiness checks and shutdown. Keep Python-only workflows independent of Node.
- [ ] **3. Monitor training.** Add incremental polling with pause, resume and stale
  data indicators. Identify records by run, attempt and step so replay remains
  visible. Test reconnects without duplicated points. Consider WebSockets only
  if polling cannot meet a five-second refresh target.
- [ ] **4. Compare predictions.** Once Phase 3.2–3.3 provides calibrated profiles,
  let users vary checkpoint cadence, failures and concurrency in bounded offline
  simulations. Show assumptions, calibration source and held-out error. Separate
  **Simulated** predictions from **Measured** outcomes. Keep calculations in Python.
- [ ] **5. Compare agents.** After Phase 3.4–3.7 exports versioned trial records,
  pair policies by scenario, seed and budget. Show correct completion first,
  then paired makespan, latency, unsafe proposals, safe stops, tokens and cost.
  Distinguish missing costs from zero. The current model smoke checks print
  decisions only and cannot support an agent leaderboard.
- [ ] **6. Explore architecture.** Render the [canonical diagram](architecture.md)
  with zoom and links to module contracts. Keep one diagram source.

## Boundaries and verification

Bind locally and serve the API through the same origin. Allow only known JSON
and JSONL artifacts and explicitly selected response fields. Reject paths and
symlinks escaping the runs directory. Never load checkpoints, serve environment
files, accept shell commands or expose provider credentials. Keep original
files authoritative. Defer SQLite indexing until scans become a bottleneck and
make MLflow integration optional once its exports exist.

Use small checked-in fixtures for routine tests. Verify the first release with
a fresh contention campaign and a recovery run. The [recorded pilot](profiling.md#phase-3-local-contention-pilot)
provides a reference for replaying existing data, with 15 trials and 35 jobs.
Compare displayed aggregates with independently computed values from the same
files. New runs will have different timings. Include a failed overlap case,
a repeated step after restart, a missing metric and a blocked path traversal.
Verify desktop and mobile layouts, keyboard access and read-only behavior.
