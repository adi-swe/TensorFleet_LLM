# ADR-0004: Synchronize local training loops before measuring contention

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Launching supervisors together can leave no common training interval. In a
four-job CPU pilot, one loop finished 7.30 seconds after launch and another
started at 8.41 seconds. Concurrent process lifetimes alone overstate overlap.

## Decision

The [contention campaign](../../src/tensorfleet/experiments/contention.py)
uses independent two-worker CPU/Gloo groups. All ranks share one local
multiprocessing barrier after the initial checkpoint. The wait uses the
collective timeout and counts toward startup. Restarts are disabled so that
no replacement group can wait for peers from a previous attempt.

Validate the intersection of rank-zero loop intervals independently of the
barrier. Preserve failed overlap measurements and return a failing CLI status.

## Alternatives and consequences

Longer workloads reduce startup skew relative to loop time but cannot guarantee
overlap. A timed barrier constrains the experiment to one host and includes
waiting in end-to-end makespan. These trials measure synchronized workloads.
They cannot establish performance under naturally staggered arrivals.

## Validation

[Campaign tests](../../tests/test_contention_campaign.py) cover disjoint loops,
incomplete overlap, separate checkpoints and real concurrent workers. See the
[measurement contract](../architecture.md#local-contention-measurements).
