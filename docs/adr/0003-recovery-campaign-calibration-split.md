# ADR-0003: Separate recovery calibration from failure holdouts

- **Status:** Accepted
- **Date:** 2026-12-09
- **Related:** [ADR-0002](0002-modular-package-boundaries.md)

## Context

The simulator estimates restart cost from clean-run startup and teardown by
default. Phase 2 needs a repeatable comparison with costs measured during
injected failures. Reusing the same failure settings to fit and evaluate the
cost would hide how well the estimate generalizes.

## Decision

Use the experiments layer to launch clean references and two disjoint sets of
failure scenarios. A scenario is a checkpoint cadence and zero-based failure
step. Collect clean timing inputs for every tested cadence. Fit one restart cost
per campaign from the median recovery interval in the calibration failure runs.
That interval includes detection, worker teardown, guarded decision, and
replacement startup. Keep replayed work in the simulator's step accounting.

Evaluate the fitted cost and the clean-profile default on the same held-out
failure executions. Store measured observations, simulated predictions, and
replay and timing errors separately. Each campaign uses CPU or MPS, with CPU
as the default. The experiment never feeds its estimate into live supervision.

## Consequences

The experiment tests unseen failure settings on one hardware and software
configuration. Clean timing inputs for a holdout cadence come from a successful
reference run at that cadence. An estimate can perform worse than the baseline,
so keep both in the report. Cross-host transfer and production failure types
need separate evidence.

## Validation

See the [expanded campaign](../profiling.md#expanded-recovery-campaign) for run
settings and results.
