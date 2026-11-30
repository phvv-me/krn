## [~] Development system {#coordination}
Gate: The manager can run a round of parallel implementers with commands that survive a lost response and a restart: no duplicate submission, no conflicting write, no accepted result without its evidence.
Deleted on 2026-11-29 (owner: "you can delete the unused things"): the `krn-round` tool, 24k tokens in `src/krn/_internals/round`, unused since one session does the work. Its code is in git before that day; the CUDA hosts' batch it held is `tests/hardware/cuda.toml`.

### [x] Integration authority {#workflow-authority .decision}

### [x] Set up source history {#release-jj}

### [x] Task records {#dev-claims}

### [x] Source refresh {#dev-research}

### [x] Initial baseline {#dev-baseline}

### [x] Static repairs {#baseline-lint}

### [x] Typing repairs {#baseline-types}

### [x] Coverage gate {#baseline-coverage}

### [x] Source provenance {#mod-source-provenance .contract}

#### [x] Check a source before it enters a brief {#mod-source-check}
Depends: #dev-brief

#### [x] Permitted context {#mod-source-boundary .contract}
Depends: #mod-source-check

### [x] Meaningful contract tests {#test-contract-cleanup}

### [x] Lake task records {#dev-record-location}

### [~] Isolated snapshots {#dev-snapshot}

### [~] One coordinator {#dev-coordinator}
Depends: #dev-snapshot

### [~] Concrete brief {#dev-brief}
Depends: #dev-coordinator #dev-snapshot

### [x] Receipt reuse {#dev-reuse}
Depends: #dev-brief

### [~] Recover attempts {#dev-recovery}
Depends: #dev-coordinator

### [~] Verify delivery {#dev-delivery}
Depends: #dev-recovery

### [~] Prove a round {#dev-round-proof}
Depends: #dev-coordinator #dev-reuse #dev-brief #dev-recovery #dev-delivery #dev-snapshot

### [~] Review coverage {#dev-review-manifest .verify}
Depends: #dev-coordinator

### [x] Independent Codex review {#dev-codex-review}

Accepted 2026-11-06 by the manager: the `krn-codex-review` task takes an instructions file (an injected `echo` line in it does not run), refuses a missing `Files:` line or path with exit 2, and the three-file trial exits 0 with a per-check list that names what verified each check; its evidence is in the lake under `evidence/krn/dev-codex-review/`.

### [x] Route by cost and risk {#runner-tiers}

Avoid the full Cartesian product on every pull request. Four gates, each a row of one table in `CONTRIBUTING.md` ("Gates") that names the exact command and where it runs; the next four items write their rows and nothing here is scheduled.

#### [x] Pull request gate {#runner-pr}

#### [x] Integration gate {#runner-merge}
Depends: #tooling-hosts #runner-pr

#### [x] Scheduled campaign {#runner-scheduled}
Depends: #runner-merge

#### [~] Release gate {#runner-release}
Depends: #release-install-tool #runner-pr
