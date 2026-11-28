## [~] Benchmark examples: one folder, one test per language {#bench-examples}
Depends: #bench-pytest #bench-kernelbench
Refs: bench-system-survey.md, kernelbench.md

### Layout
The leaderboard is `tests/bench/` (owner, 2026-11-27: "we dont own kernel bench by the way. What we have is to put our
kernel leaderboard under krn/tests/bench/"; "it should be part of the repo itself, including the competition code"):
every folder with every competitor's version is in krn's repository, and the folders that come from KernelBench keep
its problem numbers as their provenance. It was `examples/kernelbench/` until then, which the dated entries below name.
```
tests/bench/L1_047_sum_over_a_dimension/
  common.toml      declarative facts: KernelBench id, Milestone, Topics, [inputs], [sizes.*], [tolerance], [work], [unsupported], [provenance]
  common.py        reference(*inputs) -> expected, plain NumPy in float64 (the oracle); only when the toml cannot say it

### A version file
```python
@kernel
def row_sum(x: Matrix[T.f32]) -> Vector[T.f32]:
    return x.sum(axis=1)

### Sizes
`[sizes.kb]` is KernelBench's own shapes, `[sizes.mid]` about one eighth of their bytes (the same row length with an eighth of the rows, so the kernel keeps kb's structure; a bandwidth-bound run lasts about 4 ms on the M4 Pro and under 1 ms on a 3 TB/s card, which is why a card round may need a larger mid), and `[sizes.small]` a smoke size that fits any device. The rule, stated once: a run times the largest of `kb` and `mid` whose `[work]` bytes are at most 40 percent of the device's memory, and `small` always runs too, against the full reference. The class that ran is recorded, so a table shows which machines ran which size and never mixes them.

### Records and tables
Each run is one row: example, level, language, version hash, machine, vendor, arch, size class, correctness verdict and error, median, spread, drift, achieved rate, tokens (kernel and implementation), bytes and FLOP. It goes to the lake through the trial route, and `krn-report` writes `docs/benchmarks/`: a page per example (rows languages, columns machines, achieved rate and speedup over torch eager), a page per machine and one per vendor, a leaderboard (geometric mean over examples, correct versions only, "not run" and "unsupported" cells explicit), and a token table. The token table is a to-do list: wherever krn's implementation is longer than the shortest competitor, the gap names the missing helper or math function, and adding it shrinks the version. Helpers and math functions are added as the ports need them.

### Priority, kinds and what is compared
Owner, 2026-11-11: correctness and the smallest code first; the profiler explains the slow versions later. And: "we should not be comparing krn length with libs that are not kernel based like torch, jax or numpy."
- Every language has a `kind`. **Kernel** languages write the device code: krn (`_krn.py`), Triton, numba-cuda (`_cuda.py`), CuTe DSL, cuTile, TileLang, Tilus, Helion, Mojo, Julia's Metal.jl. **Library** languages call someone else's kernels: torch, jax, numpy, cupy, and krn's own host-side library route (`_krn_library.py`, language `krn_library`: `x.sum(axis=1)`, `x.softmax(axis=1)`).
- Token rankings, the token-gap table and 'shortest' claims compare kernel languages only. Library rows stay in the tables as references: speed is reported as a speedup over torch eager (the common baseline, marked a reference), and a library row never counts as a competitor's length.
### Order
1. `kbench` (extracted from `krn.bench`, 2026-11-11) and one vertical slice, L1_047 (sum over a dimension) in krn, torch and NumPy, on the M4 Pro.
2. Ports of the assignable problems of `kernelbench.md` section 6 (47, 23, 89, 40, 26 and 88, 1, 16), three folders at a time.
3. The report generator and the token table.
4. A card round with the same folders on silo, pedro-cvlab and crimson; Triton, CuTe and cuTile versions on the cards.

### Running on many machines
One command, `kbench run` (2026-11-24, `kbench.run`, settings in `krn/krn.py/kbench.toml`): `mb run kbench run <examples> --on crimson,pedro-cvlab,silo --languages ...` submits one mb job per host, all before it waits on any, each running the languages' environments one after another (krn's in `krn`, the competitors in `bench`), held to the card `kbench.toml` names (crimson's GPU 1 by UUID) and its device labels; the rows come home into `tmp/bench/runs/<UTC time>-<host>/` through the lake and the table prints, each row's steady time beside its ratio to the fastest correct competitor. `--size small,kb` runs exactly those classes, `--set n=4096` one size over the largest, `--seed` other inputs, `--profile` the kernels. Without `--on` it runs here. `mb run krn-bench-hosts` is that command over every example. The hand-written batches it replaces (`bench.toml`, `bench-competitors.toml`, `bench-tuned.toml`) are gone. gold (GB10) and purple join when their `mb host setup <host> --env krn` passes; miyabi-g for the big sizes through its PBS queue once unlocked.

### Which hardware ran it
Owner, 2026-11-11: "We need to be clear on the results of each benchmark the hardware it ran, cpu or gpu." Every record says what executed the measured code, not only what machine it sat on: `ran_on` (`gpu`, `cpu`, or `unknown` where no probe can tell) and `device` (the device name, e.g. `Apple M4 Pro GPU`, `Apple M4 Pro CPU, 12 cores`, `NVIDIA GeForce RTX 4090`), beside the machine's `cpu` and `gpu` facts. The language adapter reads it from the framework after the call, never from the file name: torch from the tensor's device, JAX from the result's device (`cpu` on a Mac), CuPy, Triton, CuTe, cuTile, Helion, numba-cuda and Pallas are GPU, numba and NumPy are CPU, MLX and Metal.jl are the Apple GPU, TileLang from the device its output tensor lives on (the device its kernel compiled for, since its JIT object is not reachable from the call), Taichi from the arch it initialized and Warp from the device of the array it wrote, Mojo and Julia as their drivers report. Every table prints a `Runs on` column beside each row; the leaderboards partition by it, so a CPU row is never ranked against a GPU row without the label, and a page states at its head the machine's CPU and GPU. A version that silently fell back to the CPU is a failed row (`ran_on` differs from what the version declared for the machine), not a slow one.
