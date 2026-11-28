# krn benchmark, compatibility and docs survey (2026-11-11)

Read-only. Prefixes: K = `/Users/pedro/Developer/projects/krn/krn.py`, D = `.../krn/krn.dev`, B = `research/backend-study`, M = `packages/mainboard`, R = `K/roadmap`. Line numbers are from the working tree at survey time. Scratch only in `/tmp/krn/study/`.

## 1. Inventory

| System | Where | Measures | Output | State |
|---|---|---|---|---|
| Compat matrix | K/src/krn/_internals/compat (1,600 lines), K/tests/helpers/compat | per feature x target: native, composed, refused; device runs for 2 test names | D/data/compat/matrix.json | stale: file is schema v3, reader is v5 |
| Docstring blocks | K/src/krn/_internals/compat/docstrings.py (250) | "Supported on" blocks, 115 in math, fast, intrinsics | source docstrings | generator cannot load its input; no test checks freshness |
| Spec | K/src/krn/_internals/spec/build.py (706) | API, milestones, example headers and source | D/data/spec/krn-spec-0.0.1.json | stale: file is krn.spec/4, builder writes /6 |
| Receipts | K/src/krn/_internals/compat/receipt.py, K/src/krn/_internals/receipts/export.py | one case's provenance; numeric fields oracle, metric, threshold, observed | D/data/receipts | numeric fields never set; one legacy receipt at level cpu |

## 2. Findings

**1. Compat.** The recorder writes `DIR/<machine>/<case>.json` (K/tests/helpers/compat/plugin.py:101-129). Only two test names yield device receipts, `test_general_packed_runs_on_the_card` and `test_every_name_runs_on_the_card` (plugin.py:35-36, 236-251). No test uses the `receipt` marker (rg count 0). Catalog rows have no probe source, so their evidence is DECLARED (analyze.py:144-148, 546-549). Only probe functions compile. The "Supported on" text is written only by `docstrings.py --write`, which calls `loads` (docstrings.py:239). The committed matrix is schema v3 with vendor `nvidia` (D/data/compat/matrix.json:6-7). The model accepts only v5 (model.py:20, 291) and docstrings.py expects vendor `nv` (docstrings.py:33). `krn-compat` (workspace `mb.toml:672`) would refuse to regenerate: `_regenerate` raises when the committed file holds more measured runs than the measured folder yields (plugin.py:79-90). The file holds 907 runs (machines.json runs sum to 907), and `D/data/compat/measured/` does not exist. The analysis also runs before that check. I did not run the task.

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

## 6. Unverified

- Lake view column types, query times, and whether the krn env exposes mainboard's `trial` fixture.
- Exit status of `krn-compat` after the refusal; I did not run it.
- The B/results/bench JSON reports about 43 to 45 ok rows per card, while AIZK says the card round did not run. File times were not checked.
- AIZK claims: tie-band notes and the hardware.py table layout; the 2026-11-08 card and M4 figures; the Mac-launch sentence in the README. None were checked in repo files.
- Whether `precision.py` references CORE-MATH anywhere.
- Whether tokenizer files are in the lake.
