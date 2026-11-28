## [~] Development system {#coordination}
Gate: The manager can run a round of parallel implementers with commands that survive a lost response and a restart: no duplicate submission, no conflicting write, no accepted result without its evidence.
Files: `src/krn/_internals/round/` (new package: `__init__.py`, `__main__.py`, `snapshot.py`, `ledger.py`, `brief.py`, `submit.py`, `accept.py`, `review.py`), `src/krn/_internals/round/provenance.py` (new), `src/krn/_internals/round/sources.toml` (new), `tests/spec/test_round_*.py` (new), `tests/spec/test_provenance.py` (new), `CONTRIBUTING.md` ("Coordinate work", "Keep reusable context"), `.github/workflows/ci.yml` (a `concurrency` block only), root `mb.toml` (the `krn-round` task)

### [~] Isolated snapshots {#dev-snapshot}
Refs: 256, 9

### [~] One coordinator {#dev-coordinator}
Depends: #dev-snapshot
Refs: 257

### [~] Concrete brief {#dev-brief}
Depends: #dev-coordinator #dev-snapshot
Refs: 256, 253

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
