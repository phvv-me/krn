## [~] Development system {#coordination}
Gate: The manager can run a round of parallel implementers with commands that survive a lost response and a restart: no duplicate submission, no conflicting write, no accepted result without its evidence.
Files: `src/krn/_internals/round/` (new package: `__init__.py`, `__main__.py`, `snapshot.py`, `ledger.py`, `brief.py`, `submit.py`, `accept.py`, `review.py`), `src/krn/_internals/round/provenance.py` (new), `src/krn/_internals/round/sources.toml` (new), `tests/spec/test_round_*.py` (new), `tests/spec/test_provenance.py` (new), `CONTRIBUTING.md` ("Coordinate work", "Keep reusable context"), `.github/workflows/ci.yml` (a `concurrency` block only), root `mb.toml` (the `krn-round` task)

### [x] Integration authority {#workflow-authority .decision}
Refs: 43, 9, 42

### [x] Set up source history {#release-jj}
Refs: 42

### [x] Task records {#dev-claims}
Refs: 43, 9, 42

### [x] Source refresh {#dev-research}
Refs: 43, 9, 42

### [x] Initial baseline {#dev-baseline}
Refs: 43, 9, 42

### [x] Static repairs {#baseline-lint}
Refs: 43, 9, 42

### [x] Typing repairs {#baseline-types}
Refs: 43, 9, 42

### [x] Coverage gate {#baseline-coverage}
Refs: 43, 9, 42, 252

### [x] Source provenance {#mod-source-provenance .contract}
Refs: 184, 185

#### [x] Check a source before it enters a brief {#mod-source-check}
Depends: #dev-brief
Refs: 184, 185

#### [x] Permitted context {#mod-source-boundary .contract}
Depends: #mod-source-check
Refs: 184, 185

### [x] Meaningful contract tests {#test-contract-cleanup}
Refs: 9

### [x] Lake task records {#dev-record-location}
Refs: 9

### [~] Isolated snapshots {#dev-snapshot}
Refs: 256, 9

### [~] One coordinator {#dev-coordinator}
Depends: #dev-snapshot
Refs: 257

### [~] Concrete brief {#dev-brief}
Depends: #dev-coordinator #dev-snapshot
Refs: 256, 253

### [x] Receipt reuse {#dev-reuse}
Depends: #dev-brief
Refs: 256

### [~] Recover attempts {#dev-recovery}
Depends: #dev-coordinator
Refs: 257, 256

### [~] Verify delivery {#dev-delivery}
Depends: #dev-recovery
Refs: 256

### [~] Prove a round {#dev-round-proof}
Depends: #dev-coordinator #dev-reuse #dev-brief #dev-recovery #dev-delivery #dev-snapshot
Refs: 257, 256

### [~] Review coverage {#dev-review-manifest .verify}
Depends: #dev-coordinator
Refs: 256, 253

### [x] Independent Codex review {#dev-codex-review}

Accepted 2026-11-06 by the manager: the `krn-codex-review` task takes an instructions file (an injected `echo` line in it does not run), refuses a missing `Files:` line or path with exit 2, and the three-file trial exits 0 with a per-check list that names what verified each check; its evidence is in the lake under `evidence/krn/dev-codex-review/`.

### [x] Route by cost and risk {#runner-tiers}

Avoid the full Cartesian product on every pull request. Four gates, each a row of one table in `CONTRIBUTING.md` ("Gates") that names the exact command and where it runs; the next four items write their rows and nothing here is scheduled.

#### [x] Pull request gate {#runner-pr}
Refs: 79, 103, 121, 257

#### [x] Integration gate {#runner-merge}
Depends: #tooling-hosts #runner-pr
Refs: 79, 103, 121

#### [x] Scheduled campaign {#runner-scheduled}
Depends: #runner-merge
Refs: 79, 103, 121

#### [~] Release gate {#runner-release}
Depends: #release-install-tool #runner-pr
Refs: 79, 103, 121
