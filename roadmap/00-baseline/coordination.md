## [~] Development system {#coordination}
Gate: The manager can run a round of parallel implementers with commands that survive a lost response and a restart: no duplicate submission, no conflicting write, no accepted result without its evidence.
Files: `src/krn/_internals/round/` (new package: `__init__.py`, `__main__.py`, `snapshot.py`, `ledger.py`, `brief.py`, `submit.py`, `accept.py`, `review.py`), `src/krn/_internals/round/provenance.py` (new), `src/krn/_internals/round/sources.toml` (new), `tests/spec/test_round_*.py` (new), `tests/spec/test_provenance.py` (new), `CONTRIBUTING.md` ("Coordinate work", "Keep reusable context"), `.github/workflows/ci.yml` (a `concurrency` block only), root `mb.toml` (the `krn-round` task)

Feature summary: the roadmap reader (`src/krn/_internals/round/roadmap.py`: `ready`, `brief`, `status`, `check`) says what is ready; the new `src/krn/_internals/round/` package says who holds it. A ledger of events under `evidence/krn/coordination/` records every assignment, reservation, submission and acceptance, so a restart replays state instead of guessing it. A snapshot copy of the tree isolates each worker, a brief and manifest carry the context, submission writes its intent before it calls Mainboard and names the job by its attempt token, and acceptance demands the named cases and the hash-verified artifacts. A bounded trial proves it, then the gates by cost are written down. The roadmap folder stays manager-only; workers receive briefs and never edit it.

Order of the package: #dev-snapshot creates `src/krn/_internals/round/__init__.py`, `__main__.py` and the `krn-round` task, then #dev-coordinator; #dev-brief, #dev-recovery, #dev-delivery and #dev-review-manifest each add their own module and one import plus one `APP.command` line to `__init__.py` (the manager merges those lines); #mod-source-check extends #dev-brief (which also holds the reuse key). Every task that edits `CONTRIBUTING.md` owns its own section. Nothing here touches the public modules, the compiler files or `runtime/runtime.py`. The code is private maintenance code in `krn._internals.round`, which no public module imports; tests live in `tests/spec/` beside the other tool tests. Whether this package stays in the repository is the owner's decision (2026-11-06): the owner ruled that the roadmap tool does not belong in it, and this package carries a roadmap reader.

### [x] Integration authority {#workflow-authority .decision}
Refs: 43, 9, 42

Local integration after checks is approved; the owner authorized the first local commits only, while later commits, pushes, tags, releases, deployment and publication still need approval.

### [x] Set up source history {#release-jj}
Refs: 42

Create the authorized initial local commits after scoped checks, then establish jj colocated Git workflows without automatic commits or pushes; record source identities before parallel work.

### [x] Task records {#dev-claims}
Refs: 43, 9, 42

Install the task, blocker and handoff templates with one writer per file and a coordinator-owned dependency index.

### [x] Source refresh {#dev-research}
Refs: 43, 9, 42

Require each implementation task to verify its exact vendor docs, upstream source revision, license and relevant new papers before changing code.

### [x] Initial baseline {#dev-baseline}
Refs: 43, 9, 42

Recorded 41 focused local test passes and the existing 12 Ruff findings, two formatting failures, 13 ty diagnostics and 12 pyrefly errors without claiming a clean release or full coverage. This is the historical first baseline; the later cleanup receipt supersedes these diagnostic counts.

### [x] Static repairs {#baseline-lint}
Refs: 43, 9, 42

Local cleanup checks passed Ruff and formatting; retain their source-scoped receipt rather than treating historical lint counts as current failures.

### [x] Typing repairs {#baseline-types}
Refs: 43, 9, 42

Local cleanup checks passed ty and pyrefly; optional target support still needs its own execution receipts.

### [x] Coverage gate {#baseline-coverage}
Refs: 43, 9, 42, 252

Removed the fake 100% gate and broad unsupported-path exclusions; report line and branch coverage separately from target execution and numerical/performance evidence.

### [x] Source provenance {#mod-source-provenance .contract}
Refs: 184, 185

Record the exact upstream file license before placing competitor material in an agent task and exclude MAX-licensed internals as input for generating a MAX replacement or reimplementation. Delivered by the two subtasks below: the check, then the policy.

#### [x] Check a source before it enters a brief {#mod-source-check}
Depends: #dev-brief
Refs: 184, 185

**Do.** Given the upstream URLs a task cites, fetch the first lines of each file at its pinned revision, classify its license from the header, and put the verdict into the brief's manifest; a file that is not clearly permitted is refused with its reason.

**Needs.** `src/krn/_internals/round/brief.py` (#dev-brief: the manifest and the place the brief collects URLs from the task's Needs and Refs), `https://github.com/modular/modular/blob/main/LICENSE` (verified 2026-11-05: "Mojo and its contributions are licensed under the Apache License v2.0 with LLVM Exceptions ... Portions of the MAX source code and its binary distribution are licensed under the MAX License ... The remainder of the source is under the Apache License v2.0", so the license is per file), the MAX license `https://www.modular.com/legal/max-license`. Files such as `max/kernels/src/linalg/matmul/gpu/__init__.mojo` and `max/python/max/nn/__init__.py` carry the header `Licensed under the Apache License v2.0 with LLVM Exceptions`.

**Deliver.** `src/krn/_internals/round/provenance.py`: `License` (`StrEnum`: `APACHE`, `MIT`, `BSD`, `OTHER`, `UNKNOWN`), `Verdict` (frozen dataclass: `url`, `revision`, `path`, `license`, `header_sha256`, `admitted: bool`, `reason`), `check(url, fetch=fetch_head) -> Verdict`. It accepts `github.com/<owner>/<repo>/blob/<rev>/<path>` and `raw.githubusercontent.com` URLs, fetches the first 40 lines through `urllib` with a 20 s timeout (injectable for tests), and reads `SPDX-License-Identifier:` or the phrases `Apache License`, `MIT License`, `BSD`. A branch name instead of a commit is resolved to its commit with the GitHub API (`gh api repos/<o>/<r>/commits/<rev> --jq .sha`) so the verdict names a revision. Any header it cannot place, a failed fetch and a repository with `admit = false` in `src/krn/_internals/round/sources.toml` are not admitted, with the reason. `brief.py` calls `check` for every such URL and writes the verdicts into `manifest.json` under `licenses`; a brief containing a refused URL is not written (exit 2, the URL and the reason). `tests/spec/test_provenance.py`: injected fetchers for an Apache header, a header with no license, and a refused repository.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_provenance.py -q -p no:cacheprovider --no-cov` passes. This task also adds the verb `krn-round provenance URL` (one import and one `APP.command` line in `__init__.py`). Live: `mb run --env krn krn-round provenance https://github.com/modular/modular/blob/main/max/python/max/nn/__init__.py` prints `license=APACHE admitted=True` with a pinned commit. Failure: a URL to a file with no header prints `admitted=False reason=no license header in the first 40 lines`, and `krn-round brief` on a task citing it exits 2 without writing a brief.

#### [x] Permitted context {#mod-source-boundary .contract}
Depends: #mod-source-check
Refs: 184, 185

**Do.** State, in one table the checker reads, which upstreams may enter a brief as source text, which only as documented integration APIs, and which not at all, so permission to analyze MAX is never read as permission to reimplement it from restricted inputs.

**Needs.** `src/krn/_internals/round/provenance.py` (#mod-source-check), `src/krn/_internals/round/sources.toml` (new), the license texts in #mod-source-check, `CONTRIBUTING.md` ("Keep reusable context": "Preserve licenses when copying source").

**Deliver.** `src/krn/_internals/round/sources.toml` (Proposed shape): `[[upstream]]` rows with `repo`, `context` (`source` or `api`), `admit_licenses`, `note`. Rows: `modular/modular` with `context = "source"` and `admit_licenses = ["Apache-2.0"]` for files whose own header is Apache-2.0 with LLVM Exceptions (a file with the MAX license, or no header, is refused); the MAX package and Mojo pip binaries as `context = "api"` (documented public APIs and docs pages only, never decompiled or restricted source, and never as input to generating a MAX replacement). Any repository without a row defaults to `source` for permissive headers (Apache-2.0, MIT, BSD) and is refused otherwise. A paragraph in `CONTRIBUTING.md` ("Keep reusable context") restates the rule: Apache-licensed components are readable as source, MAX-licensed components are used through documented integration APIs only, and the verdict of the checker is recorded in every manifest. `provenance.check` reads the table; `context = "api"` makes a source URL not admitted with the reason `documented API only`.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_provenance.py -q -p no:cacheprovider --no-cov` passes (the table is parsed, an `api` upstream refuses a source URL, an unlisted permissive repository is admitted). Failure: a brief whose Needs cite a file under an `api` upstream is refused with `documented API only: ...`.

### [x] Meaningful contract tests {#test-contract-cleanup}
Refs: 9

Remove module-docstring truth tests and retain only independently meaningful public behavior checks that are absent from existing suites.

### [x] Lake task records {#dev-record-location}
Refs: 9

Keep task packets, source snapshots, blocker reasons and handoff receipts in the Mainboard lake; ROADMAP.html remains the only feature specification and agents receive one plain-text task packet with its parent contracts.

### [~] Isolated snapshots {#dev-snapshot}
Refs: 256, 9

**Do.** Give each worker its own copy of the working tree, named by a digest, and bring its result back as a patch the manager can check against changes made meanwhile, so isolation works on a dirty tree without a commit.

**Needs.** Verified 2026-11-05: `git ls-files -co --exclude-standard` filtered to existing files lists 776 files (5.9 MB; deleted tracked files appear in the raw list and must be filtered); a copy of that list in `/tmp/x` runs with `mb run --env krn env PYTHONPATH=/tmp/x/src python ...` (the copy's `krn` wins over the editable install) and with `mb run --env krn python -m pytest -c /tmp/x/pyproject.toml --rootdir /tmp/x /tmp/x/tests/arithmetic -p no:cacheprovider --no-cov` (6 passed). `src/krn/_internals/round/roadmap.py` for the module style; `.gitignore` already ignores `tmp/` and `evidence/` in `krn/krn.py`; root `mb.toml` `krn-spec` for the task shape; `src/krn/_internals/spec/build.py` `git_sha` (the `uncommitted` convention).

**Deliver.**
- Root `mb.toml` `[envs.krn.tasks]`: `krn-round = { run = "python -m krn._internals.round", dir = "krn/krn.py" }`.
- `src/krn/_internals/round/__init__.py` (a cyclopts `APP`, `LOG`), `__main__.py`, and `snapshot.py`: `Snapshot` (frozen dataclass: `head`, `files: dict[str, str]` path to sha256, `digest`) with `take(root)`, `copy_to(dest)`, `conflicts(paths) -> list[str]` (files whose main-tree hash differs from the snapshot), and `diff(base, work, paths) -> str` (`diff -ruN`, limited to the paths). Digest is the sha256 of the sorted `path\0hash\n` lines; the head is `git rev-parse HEAD` and the dirty files are those whose hash differs from `git ls-tree`.
- Verbs: `snapshot --out DIR` (writes `DIR/base` and `DIR/work`, prints the digest, the file count and the two isolated commands for tests and tools: the `PYTHONPATH` form and the `pytest -c` form above), `patch DIR --paths P...` (prints the diff of `work` against `base` for those paths only), `apply DIR --paths P...` (runs `patch -p1` in `krn/krn.py` after `conflicts` is empty).
- `tests/spec/test_round_snapshot.py`: digest independent of file order and sensitive to one byte; copy equals the listed files; a diff applies with `patch --dry-run`; `apply` refuses on a changed main file.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_round_snapshot.py -q -p no:cacheprovider --no-cov` passes. `mb run --env krn krn-round snapshot --out /tmp/s1` prints a digest, the file count (776 today) and the two commands, and running the printed `pytest -c` command on `tests/arithmetic` passes. Failure: edit a tracked file in the main tree after `snapshot`, then `krn-round apply /tmp/s1 --paths <that file>` exits 1 with `conflict: <file> changed since snapshot <digest>` and applies nothing.

### [~] One coordinator {#dev-coordinator}
Depends: #dev-snapshot
Refs: 257

**Do.** Keep one append-only ledger of assignments outside the package repositories, and refuse an assignment that would duplicate work or write a file or device another live attempt holds. Mainboard batches do not enforce roadmap dependencies and a repeated submission can run twice, so the ledger is the only authority.

**Needs.** `src/krn/_internals/round/roadmap.py` `Roadmap.load()`, `.ready()` (open leaves whose own and ancestors' dependencies are accepted), `.items`, `.parents`, `Item.value("Files")`; `src/krn/_internals/round/snapshot.py` (#dev-snapshot); the queue states in `CONTRIBUTING.md` ("Use queue states `waiting`, `ready`, `running`, `review`, `accepted`, `blocked`, `superseded`") and its attempt path `evidence/krn/coordination/<repository>/<task-id>/<attempt-id>/`, the workspace root being `ROOT.parents[1]`, with `ROOT` the repository (`snapshot.py`); the reservation rule "reserve the physical device for correctness and the whole host for timing".

**Deliver.**
- `src/krn/_internals/round/ledger.py`: `Event` (frozen dataclass: `at` UTC ISO, `kind`, `task`, `attempt`, `data: dict[str, str | list[str]]`), `Attempt` (the replayed state: `task`, `token`, `snapshot`, `worker`, `files`, `devices`, `state`, `handle`, `deadline`), `Ledger(path)` with `append(event)` (one JSON line, written and flushed whole) and `attempts() -> dict[str, Attempt]` (replay). Kinds: `assigned`, `intent`, `submitted`, `uncertain`, `settled`, `accepted`, `rejected`, `released`; the last three end an attempt. The default path is `evidence/krn/coordination/ledger.jsonl` at the workspace root (never committed).
- The token of an attempt is `<task>.<snapshot digest[:8]>.<n>` with `n` counting attempts of that task and snapshot.
- Verbs: `ready` (the roadmap's ready leaves, minus tasks with a live attempt, in roadmap order, then the greedy file-disjoint subset against live reservations; a task with no `Files:` of its own or of its feature is listed as `needs Files:` and never picked), `assign TASK --worker NAME [--files P...] [--device HOST:CARD...] [--deadline 2h]` (defaults to the task's or feature's `Files:`; records the snapshot digest of #dev-snapshot; refuses a task that is not ready, a second live attempt for the same task and snapshot, a path that is a prefix of or prefixed by a path of a live attempt, a device held by one; the message names the holder's token), `status` (one row per live attempt), `release ATTEMPT --reason TEXT` (ends it and frees its reservations).
- `tests/spec/test_round_ledger.py`: a Hypothesis state machine over `assign` and `release` checking that live reservations stay pairwise disjoint and that replaying the same lines in a fresh `Ledger` gives equal state; plus the refusals above.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_round_ledger.py -q -p no:cacheprovider --no-cov` passes. With a scratch ledger (`--ledger /tmp/l.jsonl`, a flag every verb takes so tests and trials never write the real one), `krn-round assign tooling-green-suite --worker a` records `tooling-green-suite.<8hex>.1`; assigning it again exits 1 with `tooling-green-suite is held by tooling-green-suite.<8hex>.1`; assigning another task whose `Files:` overlaps exits 1 naming the path and the holder.

### [~] Concrete brief {#dev-brief}
Depends: #dev-coordinator #dev-snapshot
Refs: 256, 253

**Do.** Write, for one assigned attempt, a plain-text brief and a manifest from the roadmap and the ledger, and refuse a task that is not ready to hand out.

**Needs.** `src/krn/_internals/round/roadmap.py` `Roadmap.brief(id)` (the context pack: ancestors' contracts, the task's subtree, dependency states, sources: reuse it, do not rewrite it), the brief template and manifest list in `CONTRIBUTING.md` ("Example brief template", "Agents receive `brief.txt`, a short context manifest ..."), `src/krn/_internals/round/ledger.py` and `snapshot.py`.

**Deliver.** `src/krn/_internals/round/brief.py` and `krn-round brief ATTEMPT`, writing into the attempt folder `evidence/krn/coordination/krn.py/<task>/<attempt>/`:
- `brief.txt`: a header of the filled template fields (repository `krn.py` and task id, snapshot digest, writable paths, source locations from the task's **Needs.**, the **Check.** commands, the time budget `--budget` default `2h`, the evidence destination, the sentence "No commits, publication, paid compute or environment changes are authorized.") followed by the task's **Do / Needs / Deliver / Check** paragraphs verbatim and `Roadmap.brief(id)`.
- `manifest.json`: `repository`, `task`, `attempt`, `snapshot` (head, digest, and the dirty files with hashes), `roadmap_digest` (sha256 of the sorted contents of `roadmap/**/*.md`), `dependencies` (the accepted attempts of each `Depends:` id with their receipt paths), `writable`, `required` (the test files and node ids named in the task's **Check.** commands, found as backticked `tests/...py` paths, which `accept` uses as its default `--require`), `licenses` (#mod-source-check), `lock_digest` (sha256 of `mb.lock` and of `krn/krn.py/pyproject.toml`), `target` (`--target`, default `cpu`), `budget`, `evidence`. `--tree DIR` (the snapshot copy of #dev-snapshot) puts the isolated test and tool commands into the header.
- "Unresolved placeholders mean the task is not ready": exit 2 naming the empty field when a field cannot be filled (no `Files:`, no live attempt for the token, a dependency without an accepted attempt, a task body missing one of the four paragraphs). The task body itself may contain `<angle>` text; only generated fields are checked.
- The reuse key (the receipt-reuse rule of `CONTRIBUTING.md`: "Reuse requires matching meaning"), in `src/krn/_internals/round/brief.py`: `Key` (frozen dataclass: `question` = sha256 of the task's Do and Check paragraphs, `closure` = sha256 over the manifest's file hashes restricted to the task's writable paths, its **Needs.** paths and the test files named in its **Check.**, `lock`, `device` = host alias and card UUID or `none`, `policy` = the numerical-policy string or `none`, `kind` in `research | correctness | performance`, and for `performance` also `clock`, `isolation`, `sampling`) stored in `manifest.json`, `Key.differs(other) -> list[str]`, and `krn-round reuse TASK --kind correctness`, which prints `reuse <attempt>` for an accepted attempt with an equal key, else `rerun: <fields that differ>` for the nearest one. A performance key requires the three extra fields, a correctness attempt never satisfies a performance request, and an edit outside the closure does not invalidate.
- `tests/spec/test_round_brief.py` over a three-task fixture roadmap in `tmp_path`, including: equal manifests reuse; each key field changed alone forces a rerun naming it.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_round_brief.py -q -p no:cacheprovider --no-cov` passes. `krn-round brief tooling-green-suite.<8hex>.1` (scratch ledger) writes both files, `brief.txt` begins `Implement krn.py/tooling-green-suite on <digest>` and `manifest.json` parses. Failure: briefing a task whose dependency has no accepted attempt exits 2 with `dependency #<id> has no accepted attempt`, and nothing is written. Reuse failure: asking to reuse a correctness receipt with `--kind performance` prints `rerun: kind, clock, isolation, sampling` and exits 1.

### [x] Receipt reuse {#dev-reuse}
Depends: #dev-brief
Refs: 256

Merged into #dev-brief. The manifest it writes carries the reuse key, and `krn-round reuse` is the lookup over it; the manager marks this item accepted when #dev-brief is.

### [~] Recover attempts {#dev-recovery}
Depends: #dev-coordinator
Refs: 257, 256

**Do.** Submit work to Mainboard so that a lost response or a restart can never start the same job twice or lose a handle: write the intent first, name the job by the attempt token, and treat a missing handle as uncertain until reconciled.

**Needs.** `mb job submit --name NAME ... ` (the run's label; prints handles), `mb job list --json` (rows: `state`, `host`, `name`, `handle`, `submitted_at`), `mb proc list <pattern>`, `src/krn/_internals/round/ledger.py`, the recovery rules in `CONTRIBUTING.md` ("Persist submission intent before calling Mainboard ...", the blocker report template).

**Deliver.** `src/krn/_internals/round/submit.py` with `--mb` (the Mainboard command, default `mb`, so trials use a fake) and:
- `submit ATTEMPT [--wait] -- <mb job submit arguments>`: appends an `intent` event (command line and token) and only then runs `mb job submit --name <token> <arguments>` with a 120 s timeout; success with a parsed handle appends `submitted` (handle, host); a non-zero exit, a timeout or output with no handle appends `uncertain`. It refuses an attempt whose state is `intent`, `submitted` or `uncertain` (never resubmit automatically): `attempt is uncertain; run reconcile`.
- `reconcile`: for every attempt in `intent` or `uncertain`, finds `mb job list --json` rows whose `name` equals the token; one row becomes `submitted` with its handle, several are a conflict reported for the manager, none stays `uncertain` with the exact command to look on the host (`mb proc list <token>` on the target) because a missing handle does not prove that no job started. `resolve ATTEMPT --started HANDLE | --not-started --evidence TEXT` is the manager's decision, recorded.
- `block ATTEMPT --class dependency|decision|contract|implementation|environment --next TEXT`: appends `released` with the blocker report fields of `CONTRIBUTING.md` and frees the reservations only after `reconcile` shows no live job for the token.
- `tests/spec/test_round_submit.py` with a fake `mb` script: intent precedes the call; a lost response gives `uncertain`; a second `submit` is refused; `reconcile` adopts the job; `block` with a live job is refused.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_round_submit.py -q -p no:cacheprovider --no-cov` passes. Failure: with the fake `mb` set to exit 3 after recording the call, `submit` prints `uncertain` and a second `submit` for the same attempt exits 1 with `attempt is uncertain; run reconcile`, and the fake's call log shows one `job submit --name <token>`.

### [~] Verify delivery {#dev-delivery}
Depends: #dev-recovery
Refs: 256

**Do.** Accept an attempt only when its named cases passed and its fetched artifacts hash correctly, then keep the attempt record in the lake and say whether the second copy exists.

**Needs.** The pytest junit XML the checks write (`--junitxml`), `mb job show <handle> --json`, `mb data lake ingest|check|replicate|evict` and `mb data query` (`CONTRIBUTING.md`: "Retrieve and retain"; the replica path `/Volumes/PORTABLE/lake-replica`), `src/krn/_internals/round/ledger.py`.

**Deliver.** `src/krn/_internals/round/accept.py`:
- `accept ATTEMPT --junit FILE [--require NODEID_OR_FILE...] [--fetched DIR]` (default `--require` is the manifest's `required` list): each required test file or node id must appear in the junit file with at least one case, none failing, erroring or skipped (a skipped required case fails: "skips nothing silently"); every file under `--fetched` must be listed with a sha256 in `DIR/SHA256SUMS` and match it, and the folder must not be empty when the task's **Deliver.** names fetched output; then appends `accepted` with the junit digest and the list of verified files. Otherwise it appends `rejected` with the first reason and exits 1. A zero exit code of the job alone is never enough.
- `retain ATTEMPT`: runs `mb data lake ingest <attempt folder>`, then `mb data lake check`, records `replica: present` only when `/Volumes/PORTABLE` is mounted and `mb data lake replicate /Volumes/PORTABLE/lake-replica` succeeded (else `replica: absent`, never claimed), and runs `mb data lake evict <attempt folder>` only for an `accepted` attempt whose check passed.
- `tests/spec/test_round_accept.py` with junit fixtures and a fake `mb`.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_round_accept.py -q -p no:cacheprovider --no-cov` passes. Failure: a junit file where a required case is skipped makes `accept` exit 1 with `required case <id> was skipped`, appending `rejected`; a changed byte in a fetched file exits 1 with `<file>: sha256 differs`.

### [~] Prove a round {#dev-round-proof}
Depends: #dev-coordinator #dev-reuse #dev-brief #dev-recovery #dev-delivery #dev-snapshot
Refs: 257, 256

**Do.** Exercise two disjoint worker tasks plus one dependent task in a bounded local trial, inject a blocked attempt, a lost submission response and a coordinator restart, and verify no duplicate submission, changing test input, conflicting write or lost receipt before any unattended round.

**Needs.** Every verb of the package above, a fixture roadmap folder with three tasks (A and B with disjoint `Files:`, C depending on B), a fake `mb` script that records each call and can lose a submit response, `src/krn/_internals/round/roadmap.py` `Roadmap.load(folder)`.

**Deliver.** `tests/spec/test_round_trial.py`, one scripted run through the CLI entry with `--ledger`, `--roadmap` and `--mb` pointing into `tmp_path`, with every verb a separate invocation (each one is a restart):
1. `ready` lists A and B; `assign` both; `assign C` is refused as not ready.
2. `snapshot`, `brief` and `submit` A (clean); `submit` B with the fake losing its response, so B is `uncertain`.
3. A new invocation: `ready` offers neither A nor B; `submit B` is refused; `reconcile` adopts B's job by its token.
4. A third task attempt is `block`ed with class `environment`, its reservation freed only after `reconcile`.
5. `accept` A and B from junit fixtures; `ready` now lists C; the manifest of C names the accepted attempts of its dependency.
Assertions: the fake's log shows exactly one `job submit` per token; no two live attempts ever hold overlapping files (checked after every step); the snapshot digest of a task's inputs is unchanged between `assign` and `accept` unless the test edits a file on purpose, which then makes `accept` report the changed input; the ledger line count never decreases; replaying the ledger in a fresh process reproduces `status`. Finally replace the "Coordinate work" commands of `CONTRIBUTING.md` with the verified `krn-round` forms (the only edit this feature makes to that section after the verbs land).

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_round_trial.py -q -p no:cacheprovider --no-cov` passes in under 60 s. Failure: removing the "refuse a second submit of an uncertain attempt" line from `submit.py` in a scratch copy makes the trial fail on step 3 with two `job submit` calls for one token.

### [~] Review coverage {#dev-review-manifest .verify}
Depends: #dev-coordinator
Refs: 256, 253

**Do.** Make a feature lead's review a checkable record of every leaf it covered, so a structural scan or a reference count is never read as semantic approval.

**Needs.** `src/krn/_internals/round/roadmap.py` `Roadmap.items`, `.parents`, `Item.children`; the review rules in `CONTRIBUTING.md` ("Before implementation, a design reviewer traces one successful input and one failure through each assigned leaf ...", "never mark an entire milestone reviewed because one feature was examined"); the review state in the roadmap README ("The lead returns `review`, `blocked` or `needs-decision`").

**Deliver.** `src/krn/_internals/round/review.py`: `krn-round review FEATURE` writes `evidence/krn/coordination/krn.py/<feature>/review/<n>/review.md`, a table with one row for every leaf under the feature (id, parent contract headings) and empty cells `success trace`, `failure trace`, `unresolved`, `conclusion`; `krn-round accept-review FEATURE --file review.md` exits 1 listing every leaf row with an empty trace or a conclusion outside `approve | changes | blocked`, every leaf of the feature missing from the table, and every id in the table that is not a leaf of the feature; on success it appends a ledger event with the file digest, and prints that this approves exactly those leaves and nothing else. `tests/spec/test_round_review.py` over a fixture roadmap.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_round_review.py -q -p no:cacheprovider --no-cov` passes. Failure: a table that covers four of five leaves exits 1 with `leaf #<id> is missing from the review`.

### [x] Independent Codex review {#dev-codex-review}

Accepted 2026-11-06 by the manager: the `krn-codex-review` task takes an instructions file (an injected `echo` line in it does not run), refuses a missing `Files:` line or path with exit 2, and the three-file trial exits 0 with a per-check list that names what verified each check; its evidence is in the lake under `evidence/krn/dev-codex-review/`.

**Do.** Add a reviewer from another model family as an extra step: after the peer review of a task and before the manager's milestone review, the OpenAI Codex CLI reviews the task's changes with model `gpt-6-astra` at reasoning effort `xhigh`, read-only. It reports findings and never edits; the task's builder or peer reviewer fixes them, and a finding they dispute goes to the manager. Asked by the owner on 2026-11-06.

**Needs.**
- Codex CLI 0.160.1 (`~/.pixi/arm64/bin/codex`, a pixi global tool on PATH; the owner's login lives in `~/.codex`). Measured 2026-11-06: `codex exec --skip-git-repo-check --ephemeral -m gpt-6-astra -c 'model_reasoning_effort="xhigh"' -c 'sandbox_mode="read-only"' "<prompt>" < /dev/null` answers in about 10 s, and its header prints `model: gpt-6-astra`, `reasoning effort: xhigh`, `sandbox: read-only`. `codex exec review` reviews the repository's changes (`--uncommitted`, `--base BRANCH` or `--commit SHA`), but 0.160.1 refuses `--uncommitted` together with custom instructions ("the argument '--uncommitted' cannot be used with '[PROMPT]'", measured by the trial), so the review is a plain `codex exec` whose instructions name the files and the `git diff` that shows each one. That also reaches the root `mb.toml`, which a review scoped to `krn/krn.py` cannot see.
- A background `codex exec` hangs reading stdin, so it always runs `< /dev/null` and under a timeout. An MCP server in the Codex configuration that needs a login prints an `rmcp` transport error at start; it is harmless.
- About ten agents edit krn at once, so the working tree holds all their edits: the instructions name the task's id, its roadmap file and its changed files, and ask for findings on those files only. The scope is held by the instructions, not by the sandbox, which is read-only over the whole tree.
- The trial's lesson: Codex answered "no findings" without running the checks it was asked for, so a review must show its work.
**Deliver.**
- A task `krn-codex-review` in `[envs.krn.tasks]` of the root `mb.toml` (directory `krn/krn.py`) that takes the path of an instructions file, never the text: pixi appends a task's arguments to its command line, so the task shell parses them, and in the trial each line of a multi-line prompt ran as a command. It runs `codex exec --ephemeral -m gpt-6-astra -c model_reasoning_effort=xhigh -c sandbox_mode=read-only - < "$1"`, so stdin is the file. It refuses a missing file, a file without a `Files:` line, or a named path that does not exist, with exit 2 and the reason. The caller keeps stdout as `codex-review.md` and stderr, which carries the header, as `codex-transcript.txt`.
- A "Codex review" section in `CONTRIBUTING.md`: when it runs; an instruction template (the task id, its roadmap path, its files with the `git diff` of each, the checks to rerun, and "for each file, list every check named here with the command or read that verified it and its result; then each finding as `path:line`, severity and reason; change nothing"); and where its output goes (`evidence/krn/<task-id>/`, kept with `mb data lake ingest`).
- One trial on a task accepted in round 3, such as #tooling-rules-gate, with its review and the fixes it led to recorded in the trial's evidence.
**Check.** `mb run --timeout 1800 --env krn krn-codex-review "<instructions naming the trial task's files>"` exits 0, its header shows `gpt-6-astra` and `xhigh`, its output names files only from the instructions, and its checklist names a command or read for every check. The trial's evidence is in the lake (`mb data query` finds `evidence/krn/dev-codex-review/codex-review.md`). Failure case: a run whose instructions name no files is refused by the task with a message asking for them, rather than reviewing every agent's edits at once.

### [x] Route by cost and risk {#runner-tiers}

Avoid the full Cartesian product on every pull request. Four gates, each a row of one table in `CONTRIBUTING.md` ("Gates") that names the exact command and where it runs; the next four items write their rows and nothing here is scheduled.

#### [x] Pull request gate {#runner-pr}
Refs: 79, 103, 121, 257

**Do.** Lint, types, the device-free suite and an installed-wheel smoke on every pull request, with a superseded run cancelled; the owned-hardware backends are never part of it.

**Needs.** `.github/workflows/ci.yml` (jobs `test` on `ubuntu-24.04`, `ubuntu-24.04-arm`, `macos-15` and a free-threaded 3.14t; it has no `concurrency` key; `publish.yml` calls it with `workflow_call`), `.github/workflows/hardware.yml` (manual `workflow_dispatch` only, so hardware is already out of pull requests), GitHub concurrency semantics (`https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency`), `mb run --env krn krn-ci`.

**Deliver.** In `ci.yml` a workflow-level `concurrency: { group: ${{ github.workflow }}-${{ github.ref }}, cancel-in-progress: ${{ github.event_name == 'pull_request' }} }` (a release run through `workflow_call` or `push` is never cancelled); in `CONTRIBUTING.md` a "Gates" section whose first row is `Pull request: mb run --env krn krn-ci locally; ci.yml on GitHub; no hardware`. This is a development workflow contract: applying it to a task still needs that task's own hardware and environment receipts.

**Check.** `rg -c "cancel-in-progress: \\$\\{\\{ github.event_name == 'pull_request' \\}\\}" krn/krn.py/.github/workflows/ci.yml` prints 1, and `rg -n "^Pull request:" krn/krn.py/CONTRIBUTING.md` prints the row. Failure: a plain `cancel-in-progress: true` makes the first command print 0, because it would also cancel a release run; the owner's first push after approval confirms on GitHub that the workflow still loads.

#### [x] Integration gate {#runner-merge}
Depends: #tooling-hosts #runner-pr
Refs: 79, 103, 121

**Do.** Write the row that says what must pass before a semantic change is integrated: the affected backend cases on owned hardware plus the shared compiler regression set, every advertised affected target.

**Needs.** `src/krn/_internals/round/batches/cuda.toml` (#tooling-hosts: `--set select=...`, `--only`), `krn-hardware`, `krn-test`, `CONTRIBUTING.md` "Gates" (#runner-pr).

**Deliver.** The row `Integration: krn-test, then the batch with --set select="<feature marker>" on the hosts whose architecture the change affects; a change to a semantic of a target needs every advertised target that has hardware in the batch`. The same development-workflow caveat as the pull request row.

**Check.** `rg -n "Integration:" krn/krn.py/CONTRIBUTING.md` prints the row; every command in it exists: `rg -n "^krn-test|^krn-hardware" mb.toml` prints both tasks and `mb job submit --batch krn/krn.py/src/krn/_internals/round/batches/cuda.toml --estimate` exits 0. Failure: a row naming a task absent from `mb.toml` makes the `rg` print one line instead of two.

#### [x] Scheduled campaign {#runner-scheduled}
Depends: #runner-merge
Refs: 79, 103, 121

Merged into #runner-merge. This roadmap creates no schedules; the "Gates" table has one line `Scheduled: none exists; a campaign is dispatched by hand through the batch file with the exact revision recorded in its manifest`, written by #runner-merge.

#### [~] Release gate {#runner-release}
Depends: #release-install-tool #runner-pr
Refs: 79, 103, 121

**Do.** Write the row for a release candidate: a clean install, the supported-platform conformance and the evidence export on the exact candidate, and no GPU benchmark fleet for a docs-only change.

**Needs.** `tests/release/test_clean_install.py` (#release-install-tool), the candidate lanes of #release-candidate, `.github/workflows/publish.yml` (CI gate, then upload, then tag).

**Deliver.** The row `Release: verify_install.py on the Mac and silo lanes of #release-candidate, krn-ci, krn-hardware on the declared lanes; docs-only changes run krn-test and the site build only`, in `CONTRIBUTING.md` "Gates".

**Check.** `rg -n "Release:" krn/krn.py/CONTRIBUTING.md` prints the row and `mb run --env krn python krn/krn.py/tests/release/test_clean_install.py --help` exits 0. Failure: a row naming a command that `--help` does not list fails the review.
