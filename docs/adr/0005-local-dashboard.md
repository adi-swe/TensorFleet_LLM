# ADR-0005: Serve the local dashboard from a read-only artifact API

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

The [Phase 3 dashboard](../ui.md) needs to compare real training and contention
records while preserving the CLI workflow and the simulator boundary.

## Decision

Serve a static Next.js export and a FastAPI application on one loopback port.
The [API](../../src/tensorfleet/dashboard.py) enumerates a trusted runs root
on demand. It maps opaque IDs to known reports and projects selected fields
into responses. The browser has no endpoint for arbitrary files, controller
commands, training, inference or credentials. Training remains independent of
the optional dashboard dependencies.

## Alternatives and consequences

A separate frontend server would require another runtime process. A database
would require synchronization with append-only files. Scanning keeps local
files authoritative but adds latency for large archives. Paging limits the
step payload while the API still scans records to compute the total. IDs
depend on the artifact path and change when the root moves. The local service
has no authentication and assumes trusted, locally owned artifact directories.

## Validation

[API tests](../../tests/test_dashboard.py) exercise path isolation, malformed
records and replay. [Browser tests](../../ui/tests/dashboard.spec.ts) cover
the comparison and drill-down flow at desktop and mobile widths.
