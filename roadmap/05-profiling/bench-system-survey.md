# krn benchmark, compatibility and docs survey (2026-11-11)

Read-only. Prefixes: K = `/Users/pedro/Developer/projects/krn/krn.py`, D = `.../krn/krn.dev`, B = `research/backend-study`, M = `packages/mainboard`, R = `K/roadmap`. Line numbers are from the working tree at survey time. Scratch only in `/tmp/krn/study/`.

## 1. Inventory

| System | Where | Measures | Output | State |
|---|---|---|---|---|
| Compat matrix | K/src/krn/_internals/compat (1,600 lines), K/tests/helpers/compat | per feature x target: native, composed, refused; device runs for 2 test names | D/data/compat/matrix.json | stale: file is schema v3, reader is v5 |
| Docstring blocks | K/src/krn/_internals/compat/docstrings.py (250) | "Supported on" blocks, 115 in math, fast, intrinsics | source docstrings | generator cannot load its input; no test checks freshness |
| Spec | K/src/krn/_internals/spec/build.py (706) | API, milestones, example headers and source | D/data/spec/krn-spec-0.0.1.json | stale: file is krn.spec/4, builder writes /6 |
| Receipts | K/src/krn/_internals/compat/receipt.py, K/src/krn/_internals/receipts/export.py | one case's provenance; numeric fields oracle, metric, threshold, observed | D/data/receipts | numeric fields never set; one legacy receipt at level cpu |
| Examples as tests | K/tests/examples, K/examples/working (80 files) | pass or fail by assert, plus `[device]` line | none | no metric values recorded |
| Profile timing | K/src/krn/profile/bench | warm median, spread, drift, device time | memory | core built; examples do not use it |
| Benchmark study | B/bench, B/conftest.py, B/test_examples.py, B/test_precision.py | correctness vs NumPy, pytest-benchmark time, size, complexity, ULP | B/results/bench/<machine>/*.json | runs on cards and M4 per AIZK; no lake writer |
| Lake | M/state/views.py, `mb data lake` | DuckLake events and views; kept files | state lake on PORTABLE | works; no markdown output |

## 2. Findings

**1. Compat.** The recorder writes `DIR/<machine>/<case>.json` (K/tests/helpers/compat/plugin.py:101-129). Only two test names yield device receipts, `test_general_packed_runs_on_the_card` and `test_every_name_runs_on_the_card` (plugin.py:35-36, 236-251). No test uses the `receipt` marker (rg count 0). Catalog rows have no probe source, so their evidence is DECLARED (analyze.py:144-148, 546-549). Only probe functions compile. The "Supported on" text is written only by `docstrings.py --write`, which calls `loads` (docstrings.py:239). The committed matrix is schema v3 with vendor `nvidia` (D/data/compat/matrix.json:6-7). The model accepts only v5 (model.py:20, 291) and docstrings.py expects vendor `nv` (docstrings.py:33). `krn-compat` (workspace `mb.toml:672`) would refuse to regenerate: `_regenerate` raises when the committed file holds more measured runs than the measured folder yields (plugin.py:79-90). The file holds 907 runs (machines.json runs sum to 907), and `D/data/compat/measured/` does not exist. The analysis also runs before that check. I did not run the task.

**2. Spec.** `krn-spec` (mb.toml:671) writes API, milestones and examples (build.py:638-653) to D/data/spec by default (build.py:43). It holds no compat, benchmark or receipt data. The site reads it only for the example list (D/src/lib/receipts.ts). Committed schema is `krn.spec/4`, builder is 6 (build.py:39). The committed file has 68 example entries against 83 example files now.

**3. Backend study.** `bench/` (about 2,800 lines) holds the metric library: tokenizer size and zstd, Halstead, cyclomatic, concepts (metrics.py:24-50, minimize.py), tie bands (compare.py:14-17; its docstring cites rule 5, the bands are rule 6), NumPy checks (check.py), Hypothesis strategies, 17 language classes (languages.py), a GPU clock (gpu.py). `test_examples.py` runs one test per example and version: correctness, then pytest-benchmark. `test_precision.py` runs one test per function and form. The conftest JSON hook adds `krn_bench` settings (conftest.py:158-171). Precision uses a float64 reference (precision.py:1-12), while roadmap math-coverage.md:131 specifies CORE-MATH. The four converted folders in B/examples (000, 100, 520, 600) carry the same stems as K/examples/working, so kernels are duplicated. CONTRIBUTING rule 31 (K/CONTRIBUTING.md:73-80) asks for the folder layout for every example; about 4 of 80 are done. The card batches `cards.toml` and `cards-krn.toml` write JSON to `/tmp/krn/bench` on hosts and say "the lake ingest reads them there" (cards.toml:1-7). No ingest code exists in B. The tables in B/results/bench/tables/*.md were made by `python -m bench table` (rtx4090.md:3). That command is gone (no `bench/__main__.py`), so those tables are orphaned output from 2026-11-08. A legacy cyclopts harness (B/harness/study.py:1-10) writes `results/<host>/` JSON. Status counts in B/results/bench: rtx3090 43 ok, 10 failed; rtx4090 45 ok, 8 failed; rtx5080 43 ok, 10 failed; m4pro 25 ok, 1 failed, 8 env_pending.

**4. Profile.** `krn.profile.bench` is the rigorous timer: a TOML-loadable Protocol with warmup until two windows agree, seeded interleaved passes, median with robust spread, p10 and p90, and drift (protocol.py:58-103, 135-180). It has a thermal guard (thermal.py) and CUDA, Metal and CPU timers (timers.py). `krn.profile.benchmark` (benchmark.py:12-82) is a plain timer with no record type. Persistence is `Profile.save` and `load` as JSON (result/core.py:232-249) and Perfetto traces (result/perfetto.py:80). There is no Parquet writer. FLOP fields exist only in peak tables (core.py:112, 245) and bandwidth in launch efficiency (result/efficiency.py:90-130). The WorkModel, peak tables, meters and speed-of-light items are all open (R/05-profiling/metrics.md:1-16).

**5. Lake.** `mb data lake` verbs are ingest (keeps files byte for byte), materialize, replicate, check, compact and forget. `mb data query` reads views `runs`, `trials`, `events`, `metrics`, `artifacts`, `jobs`, and `lake.<table>`. `--out` writes csv, parquet or json only; there is no markdown writer. Rows come in through mainboard trials: `Log.metrics(**values)` (M/trials/running/log.py) and a `@job` test with a `log` fixture (research/thoughtlens/experiments/native/test_native.py, `test_reports`). The `metrics` view is the events with topic `metrics` (M/state/views.py:96-101). The rule for evidence is in M/.agents/skills/mainboard/SKILL.md:194-245: produce, ingest, evict. My `DESCRIBE` of the views ran past 120 seconds and I killed it, so their column types beyond that SQL are unverified.

**6. Examples.** `tests/examples/test_examples.py` runs each `working/*.py` and notebook in a fresh interpreter and requires exit 0 and a `[device <arch>]` line (test_examples.py:48, 95-122). `contract.py` enforces A2, A5 and A6 statically (contract.py:51-107). Headers are parsed from the docstring: Milestone, Topics, Needs (build.py:437-463). Example 000 prints its device line by hand. `tests/helpers/example_launch.py` counts capture and device launches through `sys.monitoring` and prints an `observed:` line (example_launch.py:27-71). The card table in K/examples/README.md is hand-written: 77 rows, 47 with a pass in some column, 22 "not run on the cards yet", 4 "not re-run". No script generates it.

## 3. Where the decided metrics live

- CONTRIBUTING rule 6 (K/CONTRIBUTING.md:96-130) is the decision: size (geometric mean of DeepSeek V4.1 and Kimi K3.1 token counts after the minimizer, zstd as a check), complexity (Halstead volume and difficulty, cyclomatic, concepts), lines (secondary), speed (warm host median, vendor kernel time, copies, cold compile), work (a formula, krn's count, Nsight counters), cost (rule 21), correctness and strictness. Tie bands are fixed there.
- R/05-profiling/metrics.md: work, peaks, speed of light, MFU and HFU, energy, temperature. All open.
- R/01-language/math-coverage.md:126-134: measured ULP per function and target against CORE-MATH. The numbers in that section are typed by hand.
- Receipt fields `oracle`, `metric`, `threshold`, `observed` (receipt.py:83-86) are reserved for the example contract's C3 and C4. No code sets `oracle`, `metric` or `observed`.

## 4. Gaps, most important first

1. Nothing writes benchmark or numeric-claim rows into the lake. The trial route exists and no krn code uses it.
2. Every committed krn.dev data file is stale or legacy: matrix v3, spec /4, C-backend conformance rows dated 2026-11-01 (D/data/conformance.json, "mac/c"), gemm.json, machines.json v1, and a receipt at level `cpu`. The site renders these.
3. The compat matrix cannot be regenerated until the 907 measured runs are restored or re-measured.
4. Docstring blocks have no freshness check, and their writer cannot load the matrix.
5. The study and krn's examples duplicate the same four kernels; the study's 17 languages are not tied to krn's 80 examples.
6. No code turns lake rows into markdown.

## 5. Proposed design

1. **Record.** One lake event per example, version, machine and metric, through `log.metrics`. Columns: project, run, example, group, version, machine, arch, device, driver, toolchain, metric, value, unit, bound (text formula), oracle (text), status (pass, fail, unsupported, na, skipped), n, rcv, drift, stable, seed, commit, source_sha256. A `krn.receipt` JSON with its existing `oracle`, `metric`, `threshold` and `observed` fields filled goes in as an artifact.
2. **Reporting.** The example keeps its assert and its readable log line. One added call, `observe(name, value, bound=...)`, placed after the assert, logs the existing observation line and records the value. The runner reads it through the seam in `example_launch.py`. Parsing prose is the alternative and is brittle. This touches about 80 files: an owner decision.
3. **Runner.** Run each card example as a trial in a mainboard batch, one job per host, following the `cards.toml` pattern. Time it with the `krn.profile.bench` protocol. Results go through the trial route, never `/tmp`. Other languages stay in B until moved.
4. **Generators.** One maintenance module under `src/krn/_internals/report/` with SQL files and a `krn-report` task in mb.toml. Input: `mb data query --file ... --out` as csv. Outputs: D/data/compat/matrix.json (v5), and committed `K/docs/compatibility.md` and `K/docs/benchmarks/<machine>.md`. The docstring writer reads the same matrix. Compat coverage: each example declares `Covers:` catalog ids in its header, parsed like Topics and Needs, so device runs attach through `measured.attach` (measured.py:29-47).
5. **First slice, real data, no new runs.** One table: GEMM 600 per machine from `B/results/bench/{m4pro,rtx3090,rtx4090,rtx5080}/600_*.json` (8 files on M4, 13 per card). Ingest the directory with `mb data lake ingest`, read it with `mb data query` (`read_json` over kept files), and render `K/docs/benchmarks/gemm-600.md` with size, zstd, Halstead, time, and explicit "not run" cells. This exercises the record, the lake and the renderer on both the M4 and the cards. Slice 2: the compat table for the four example stems through `Covers:`.
6. **Retire.** `B/harness/study.py` and `results/<host>/` after ingest. `B/results/bench/tables/*.md` (orphaned). The duplicate kernels in B/examples once K's examples carry the krn version. D/data/conformance.json and gemm.json (C backend, pre-ban; D/README.md:20 says do not promote). D/data/compat/machines.json. The `cpu`-level receipt. D/README.md:19-22 names tools that do not exist. The compare.py docstring cites the wrong rule.
7. **Risks.** Lake views are slow (my probe), so generators must filter `lake.events` by project. `krn-compat --compat-write` is blocked until the 907 runs return. The cards are busy with owner campaigns (AIZK) and crimson GPU 0 is reserved. Metal flushes float32 subnormals (CONTRIBUTING rule 20), which changes correctness. Offline size needs the tokenizer files kept in the lake (mb.toml:981). `cards.toml` writes to `/tmp`, which breaks the evidence rule. Rewriting 80 examples carries readability risk.

## 6. Unverified

- Lake view column types, query times, and whether the krn env exposes mainboard's `trial` fixture.
- Exit status of `krn-compat` after the refusal; I did not run it.
- The B/results/bench JSON reports about 43 to 45 ok rows per card, while AIZK says the card round did not run. File times were not checked.
- AIZK claims: tie-band notes and the hardware.py table layout; the 2026-11-08 card and M4 figures; the Mac-launch sentence in the README. None were checked in repo files.
- Whether `precision.py` references CORE-MATH anywhere.
- Whether tokenizer files are in the lake.
