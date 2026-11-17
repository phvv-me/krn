## [~] Benchmark harness on pytest {#bench-harness}

Owner decisions of 2026-11-09 (Benchmark rule 7): no CLI, the simplest design. Benchmarks are pytest tests with pytest-benchmark and Mainboard trials; krn adds only the GPU pieces. Clock locking is not required (interleaving, drift rejection, recorded clocks).

### [x] `krn.profile.bench` core {#bench-core}
Protocol (TOML-loadable), measure and interleaved measure, in-process and pipe callees, CUDA, Metal and CPU timers, thermal guard, capture window. Lane P1. The statistics engine is retired in favor of pytest-benchmark.

### [~] pytest-benchmark integration {#bench-pytest}
Built by lane H1 (2026-11-09).
- research/backend-study runs as a pytest suite: one parametrized test per example and version; correctness on Hypothesis cases, then pytest-benchmark timing.
- krn's GPU clock runs in pedantic setup, and krn is imported only for krn versions, so the card env collects without it.
- On devices that flush float32 subnormals, correctness is checked against a flushed reference, and strict error is reported beside it (rule 20).
- [unsupported] is per machine. Julia runs in process through juliacall; Mojo stays a child process (its versions are driver binaries with no Python module).
- The CLI and bench.toml are deleted.
- Mac: 25 passed, 0 failed, 14 skipped, 1 xfailed; numba on the CPU 4 of 4.
- Fixes found on the way:
  - TileLang bakes the scalar `a` into the Metal source as a 7-digit literal, one float32 ulp off, so `a` now passes as a tensor;
  - _numpy.py's fused reference now uses float32(a).
- Left: the card round (the krn env for krn rows; the bench env, numpy<2.5 for numba-cuda, for the rest), CUDA device time (the perf extra clashes cupti-python with torch cu132), and the static metrics, since bench-metal lacks tokenizers.

Original task:
**Do.** Benchmarks run through pytest-benchmark's pedantic mode: krn's timers in setup, GPU readings in `extra_info`, a JSON hook to the lake. Settings live in `conftest.py`; inputs come from Hypothesis (correctness) and fixed seeds (timing). Ship as the `krn[bench]` extra. Drop `clocks_locked`; Apple thermal limits 100/90 C; NVML throttle reasons.

### [ ] Other languages in process {#bench-callees}
**Do.** Mojo and Julia versions callable from pytest (Python interop, juliacall), so every version is one pytest case.

### [ ] Retire the bench tool's CLI {#bench-cli-retire}
**Do.** `research/backend-study/bench/` runs through pytest only; `bench.toml` folds into `conftest.py`.

### [ ] Benchmark v1 tables {#bench-v1}
**Do.** Correct versions in every language on the M4 Pro and the cards; tables per machine with minimized-token, size, Halstead, complexity, concepts, time, work and FLOPs columns, and "unsupported" cells. Depends: #bench-pytest.

### [ ] Record, report, generate {#bench-report}
Depends: #bench-pytest #bench-kernelbench
Refs: bench-system-survey.md

Owner direction of 2026-11-11: examples are the benchmarks; compatibility and benchmark tables and a `docs/` folder are generated from measurements kept in the mainboard lake, committed in the repository for now (visible on GitHub) and served by a dynamic site later. The survey (`bench-system-survey.md`) found the pieces and one gap: nothing writes benchmark rows into the lake, and every committed `krn.dev` data file is stale.

- **Record.** The launch layer records each timed launch of an example run on a card (kernel, shape, device, time by the `krn.profile.bench` protocol, bytes and FLOPs from `#work-model`), so the 80 working examples change nowhere; examples ported from KernelBench state their reference and bound in the header and call the harness once. One lake event per example, version, machine and metric through `Log.metrics`, with the columns of the survey (machine, arch, driver, toolchain, metric, value, unit, bound, oracle, status, seed, commit, source hash).
- **Run.** One mainboard trial per host and example group, dispatched as a card round (`/tmp/krn/lanes` recipe), results by the trial route, never `/tmp`.
- **Generate.** One module `src/krn/_internals/report/` with SQL files and a `krn-report` task: reads `mb data query`, writes `docs/compatibility.md`, `docs/benchmarks/<machine>.md` and the site's JSON (matrix v5, spec v6). Cells that were not run read "not run", never blank. Docstring "Supported on" blocks read the same matrix, and a freshness check fails when the matrix is older than the sources.
- **First slice.** GEMM 600 per machine from the `research/backend-study` pytest-benchmark JSON of the M4 Pro and three cards: ingest the folder with `mb data lake ingest`, query it, render `docs/benchmarks/gemm-600.md`, with no new runs.
- **Retire.** The stale `krn.dev` data (`conformance.json`, `gemm.json`, `compat/machines.json`, the `cpu` receipt), `research/backend-study/results/bench/tables`, and the duplicated study kernels once krn's examples carry the krn version.
- **Blocked.** `krn-compat --compat-write` waits for the 907 measured runs, which must be re-measured.

First slice built (2026-11-11): `mb run --env krn krn-report` (through `ssh localhost`, which holds the lake's disk access) reads the GEMM 600 pytest-benchmark JSON of the M4 Pro and three cards from the lake with `src/krn/_internals/report/sql/gemm600.sql` and writes `docs/benchmarks/gemm-600.md` (47 rows; failed or unsupported versions print their status and reason, with `not run` cells). Findings: the study measured a 50 x 38 x 70 GEMM, so every call is microseconds and launch overhead dominates, which is why KernelBench-sized problems (#bench-kernelbench, a size table per target) come next; the canonical CUDA files read `failed` (a `numpy.row_stack` error) while seven sync-conflict copies hold successful runs, so the study's card env needs a re-run; four CPU numba files were kept by the ingest.
