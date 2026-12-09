# Contributing to TensorFleet

## Branch and integration workflow

Use GitHub Flow: keep `main` releasable and create a short-lived branch from the
latest `main` for each focused change. Use `feat/<topic>`, `fix/<topic>`,
`docs/<topic>`, or `chore/<topic>`. Do not use a permanent `develop` branch.

Open a pull request targeting `main`. Keep the scope reviewable, describe behavior
and verification, and complete the architecture review required by
[AGENTS.md](AGENTS.md). Squash merge after the `CI` check passes and review
feedback is resolved. Delete the feature branch after merge. Avoid force-pushing
`main`; coordinate before rewriting a shared feature branch.

Use Conventional Commit titles for squash commits, for example
`feat: add failure-profile calibration` or `fix: restore checkpoint cursor`.
Use `feat!:` or `fix!:` and explain the breaking change when compatibility changes.
Other useful types are `docs`, `refactor`, `test`, `ci`, and `chore`.

Repository administrators should configure GitHub to require pull requests and
the aggregate `CI` check on `main`, block force pushes and deletion, and enable
squash merging. This document states the policy; it does not configure server-side
protection. A solo maintainer may self-review; do not require another reviewer
until the project has additional maintainers.

## Issue and dependency workflows

The first-interaction workflow asks for reproduction details relevant to
TensorFleet. GitHub Models summarizes newly opened issues in a labeled comment.
Review the original issue for commands, logs, and measured results.

Dependency review runs when a pull request changes `pyproject.toml` or GitHub
Actions workflow files. It relies on the repository's GitHub Dependency Graph
and checks the dependency information that GitHub has indexed.

## Versions and releases

Use Semantic Versioning (`MAJOR.MINOR.PATCH`). The source of truth is
`project.version` in [pyproject.toml](pyproject.toml), currently `0.1.0`.
Version changes are deliberate release PRs, not automatic bumps on every commit.

- During `0.x`, increment MINOR for features or breaking public API, CLI,
  checkpoint, or metrics changes; increment PATCH for compatible fixes.
- At `1.0.0`, establish a stable public contract. Afterwards, breaking changes
  increment MAJOR, compatible features MINOR, and compatible fixes PATCH.
- Use prerelease versions such as `0.2.0rc1` in Python metadata and matching
  `v0.2.0rc1` Git tags when a release candidate is needed.

For each release:

1. Prepare a release PR updating the package version and release notes covering
   changes, compatibility/migration requirements, and verified platforms. Review
   architecture documentation and ADRs as required for every implementation step.
2. Merge only after CI passes. Tag that exact tested `main` commit with an annotated
   tag matching the package version, for example `v0.2.0`.
3. Push that tag and create a GitHub Release containing the reviewed notes. Publish
   packages only when explicitly intended; no package publishing is automated here.

Never move or reuse a published version tag. Correct a faulty release with a new
patch version. Do not tag the current dirty working tree or imply that the existing
`0.1.0` metadata represents an already published release.
