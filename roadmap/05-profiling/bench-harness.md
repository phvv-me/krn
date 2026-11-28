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

### [ ] Other languages in process {#bench-callees}
**Do.** Mojo and Julia versions callable from pytest (Python interop, juliacall), so every version is one pytest case.

### [ ] Retire the bench tool's CLI {#bench-cli-retire}
**Do.** `research/backend-study/bench/` runs through pytest only; `bench.toml` folds into `conftest.py`.

### [ ] Benchmark v1 tables {#bench-v1}
**Do.** Correct versions in every language on the M4 Pro and the cards; tables per machine with minimized-token, size, Halstead, complexity, concepts, time, work and FLOPs columns, and "unsupported" cells. Depends: #bench-pytest.

### [ ] Record, report, generate {#bench-report}
Depends: #bench-pytest #bench-kernelbench
Refs: bench-system-survey.md
