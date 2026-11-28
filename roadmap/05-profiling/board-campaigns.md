# [~] Leaderboard campaigns: the live list {#board-campaigns}

**From the owner, 2026-11-27.** "We need to keep track of our benchmarking and leaderboard. Running it for fp4/8/16/32
on all devices." This page records every campaign that feeds the leaderboard: what ran where, at which number types,
where its records are, and what is left. The leaderboard is BEST (`python -m kbench.report best`, `leaderboard.md`)
and the pages `krn-report` writes in `docs/benchmarks/`. The manager updates this file as each campaign moves.

Marks: `[x]` done, `[~]` running, `[ ]` not started.

## The axes {#board-axes}
- **Types.** fp32 is the inputs' own float32; fp16 is float16 and bfloat16; fp8 is float8_e4m3fn; fp4 is
  float4_e2m1fn. A folder runs at a type when the `[types]` table of its `common.toml` names it, and a language runs
  there when that table's `languages` lists it, its version being written once for every type.
- **Devices.** The owned GPUs: the M4 Pro (`apple_m4`, the Mac), the RTX 5080 (silo, `sm_120`), the RTX 4090
  (pedro-cvlab, `sm_89`) and the RTX 3090 (crimson's GPU 1, `sm_86`). Not in this round: gold's GB10 (another user's
  vLLM held it at 90 percent on 2026-11-27), purple (shared, never set up), miyabi (its unlock budget), rented cards
  (an owner-approved campaign and cap first, CONTRIBUTING rule 35) and the CPUs (krn's versions are written for GPUs).
- **Size.** `mid`, a sixteenth of `kb`'s bytes. The scaling grid and ladder stay with the foundation-kernel campaigns.

## Type coverage {#board-types}
57 folders of 169 run at narrow types (in the working copy, merged after the board); the other 112 run at float32
alone. The typed round (`campaigns/typed-1.toml`, krn against torch and torch_compile on the 57) runs on every device
after the board round. A family batch ends with its folders typed (its family kernel is generic over the element type) and a typed
campaign of them on every device ([family batches](../20-foundation-kernels/family-batches.md)). A folder takes a type
only where its inputs and outputs fit that type's largest value, so a typed row compares the function, not an overflow
convention (Apple's float-to-half conversion saturates, krn's fp8 saturates as NVIDIA's `cvt.satfinite` does, and
ml_dtypes gives NaN).

| Folders | Typed | fp16 | fp8 | fp4 |
|---|---|---|---|---|
| L1_001 matmul, 023 softmax, 026 gelu, 040 layernorm, 089 cumsum | 5 of 5 | float16 and bfloat16 | yes | yes |
| Maps on `each` (29 E1 and E2, 11 activations) | 40 of 40 | bfloat16 in 40, float16 in 31 | 27 | 17 |
| Normalize (log-softmax, instance, group, RMS, Frobenius, L1, L2) | 7 of 8 | both | yes | no (values pass 6) |
| Losses on `mean_of` (MSE, cross entropy, Huber, triplet, hinge) | 5 of 6 | both | yes | yes |
| Batch norm, KL divergence (its setup normalizes in NumPy), attention, everything else | none yet | | | |

## Campaigns {#board-runs}
- [~] **board-1 to board-4** (2026-11-27): all 169 folders in four alphabetical parts of 43, 43, 43 and 40
  (`src/krn/_internals/round/campaigns/board-<n>.toml`), every language of each host's environments, the unrecorded
  round that fills the compile caches (a compile may take 600 s there), then two recorded rounds in drawn orders (kbench
  needs two to see the variance between processes), a sitting held to 3600 s. Records go to
  `tmp/bench/campaigns/board-<n>/`, the hosts' fetched home.
  - silo and pedro-cvlab: the four parts queued in each host's pueue, one at a time (silo handles 511 to 514,
    pedro-cvlab 1915 to 1918), dispatched from the tree of 2026-11-27 11:25 JST.
  - The Mac: part 1 from the tree, 11:30 to 15:13 JST (1,419 sittings, `/tmp/krn/il/manager/board-1-mac.log`). In the
    gap the copy was merged (the leaderboard to `tests/bench`, the fixes below; `mb run` re-solved the workspace lock
    for krn's dropped dependency), the device checks passed, and parts 2 to 4 run one after another from 15:20
    (`/tmp/krn/il/manager/board-mac-rest.sh`, its log `board-mac-rest.log`), about 3.7 h a part. While they run, krn
    changes only in the copy (`/tmp/krn-work/krn.py`) and nothing else is timed on the Mac.
  - silo and pedro-cvlab: about 817 sittings a round on Linux, about 7 h a part; crimson slower.
  - crimson: the four parts queued from 2026-11-27 11:58 JST (handles 2398 to 2401), on GPU 1 (`GPU-2971eddb`),
    after a cleanup the owner allowed: 16.4 GB free became 25.7 (below).
  - 2026-11-28 01:40 JST: the Mac's part 2 ended at 22:50 (exit 0) and part 3 runs; silo (511) and pedro-cvlab (1915)
    finished part 1, and their part 2 (512, 1916) runs; crimson's part 1 (2398) runs.

## Results so far {#board-results}
A DuckDB summary of the recorded rows (`/tmp/krn/il/manager/board_r1.sql`, `board_r2.sql`): per folder, type and arch,
the median of krn's two rounds against the fastest correct other row, kernel or library; the BEST report follows once
the devices are idle.
- **M4 Pro, part 1** (43 folders, 15:13 JST, the tree before the erfinv fix): krn correct in all 36 timed cells (two
  more are documented skips), 15 within 1.10, 1 faster (log2), geometric mean 1.91. Slowest: j0 22.4 and j1 21.4
  (torch, MLX), erfinv 19.5 (fixed since, 1.0), i1 10.3, i0 9.7, i0e 9.2, erfc 4.0, ndtr 3.1, gamma 2.1, digamma 1.5,
  expm1 1.5, gammaln 1.3; the integer folders 1.15 to 1.25 at 0.14 ms against 0.12, launch-bound (dispatch).

## What the board found {#board-found}
The owner's order, 2026-11-27: "get the current leader board results, fix the final issues and then we can commit krn
and publish the new version." Each krn failure goes here with its fix; fixes are made in `/tmp/krn-work/krn.py` while
the Mac runs and merged into the tree between its parts (`/tmp/krn/il/manager/merge-back.txt` lists the files).
- [x] E1_log fails on every NVIDIA card (9e-7 against the folder's 5e-7): krn's default `log` there is the approximate
  `lg2.approx.f32` times ln 2. Fix: `method="precise"`, as E1_exp writes it; merged 15:15 (the hosts' part 1 ran the
  old file). Part 1 has no other krn failure on any device; the Mac's part 1 has none at all.
- [x] erfinv, 19.6x Mojo on the M4 Pro: `RealVersioned`, its approximate version on an Apple GPU Giles's estimate with
  no Newton step. kbench mid 0.352 ms (6.88 before; Mojo 0.35), 1.0x. Over every f32 in (-1, 1) whose result is at
  least twice the smallest normal: approximate 3.756 units, precise 2.252
  (`erfinv.within(f32, approx={Apple: 3.76}, precise={Apple: 2.26})`); the erf family tests (relative 1e-6) pass.

- [~] N2_rounding_modes, uint16 (the patterns read as f16, outputs f32), on the M4 Pro: `math.round_away` gave +0
  for every negative x that rounds to zero (14,336 patterns, -0 included), since Metal's round loses the sign of a zero
  result. Apple now takes the composite (the truncation, moved one step at half a unit), which keeps it; NVIDIA keeps
  libdevice's round. kbench also stops holding an integer output to a zero's sign. Correct in both copies (2026-11-28).
- [~] E2_erfinv, float8_e4m3fn: the inputs, uniform in (-0.999, 0.999), round to +-1.0 in e4m3fn, where erfinv is
  infinite. krn saturates as NVIDIA's `cvt.rn.satfinite` does; the reference rounds infinity to NaN as ml_dtypes does.
  kbench now takes either for an infinite reference in a format with no infinity, both being OCP conversions
  (`Data._reference_in`). Correct in both copies (2026-11-28).
- [~] The RTX 5080 examples (2026-11-28): eight failed in the 0.0.2 copy as in the conv copy, and pass in both now.
  The card test reads a host-only example by the tag it reports (`HOST_ONLY`: 008, 022, 027 and 808 `[inspect]`, 305
  and 315 `[capture]`); 136 and 293 put the device tag first; 104 checks the cluster refusal only on a device with no
  clusters (sm_120a has them); 823 checks the share refusal by its remedy, since each backend words the reason; a
  DLPack element krn reads no type for is refused by DLPack's name (`float8_e4m3b11fnuz`, not code 9). The sparse
  product's refusal names its dtypes as NumPy does (`float16 and float32`), which its test asked.

## The release after this round {#board-release}
Publishing is a version bump pushed to `main`: `publish.yml` runs `ci.yml` (ruff, format, pyrefly, ty, the tests that
need no device, a wheel smoke test; Linux x86 and arm, macOS, 3.14t; installed by `uv sync --extra dev`, so no torch),
then uploads to PyPI and tags. `math-surface` is 63 commits ahead of `origin/main` and none behind.
- [~] The gate on Linux without torch (gold, `/tmp/krn-ci`, 2026-11-27): ruff, format and the tests pass. pyrefly
  and ty failed on 228 and 232 unresolved torch imports (commit 4925a60 of 11-17 dropped main's tolerance, and krn now
  has `lib/torch_ops.py`): restored for torch alone in both (`ignore-missing-imports`, `allowed-unresolved-imports`),
  so macOS, which installs the extra, still checks those files. ty also rejected `mpmath.mpf` as a type under mpmath
  1.4 (37 test annotations; macOS has 1.3 under torch's sympy): `Real`, `Complex` and `Exact` in
  `tests/helpers/exact_grid.py` name its classes. That made it worse: mpmath attaches its operators at run time, so
  both checkers then rejected the arithmetic (pyrefly 78 errors). Kept instead: the original annotations, ty's
  `invalid-type-form` relaxed in the 11 test files that annotate with mpmath's classes (an untyped library), and
  `torch.**` for ty (its `torch.*` matches one level). pyrefly and ty pass on gold.
- [x] **kbench** (owner, 2026-11-27: keep it private; the version is 0.0.2). krn's base dependencies held
  `kbench[report]>=0.0.1,<0.1`, but kbench lives only in the private monorepo and the `kbench` on PyPI is an unrelated
  Kubernetes tool (0.2.1 to 0.5.0), so a published krn would not install. krn's runtime never imports it (only the
  harness plugin `krn.profile.bench`, which kbench loads, and the maintenance tool `_internals/report/gemm600.py`).
  Done in the copy: the dependency removed (kbench's `report` extra is cyclopts, which `dev` carries; the workspace
  adds kbench to the krn environment itself), both checkers take kbench as they take torch, and the two test modules
  that need it skip by name (`pytest.importorskip("kbench")`). On gold as the public CI installs krn (no torch, kbench
  unimportable): ruff, format, pyrefly, ty and the tests pass, and `import krn` loads no kbench.
- [~] **kbench moves into krn** (owner, 2026-11-27: "Yes, fix this", on running the leaderboard from a krn checkout
  alone): the harness goes to `tests/bench/harness/` as its own package (its pyproject, its checker settings; krn's
  root ty and pyrefly leave it out, ruff reads its own config there). Copied into the working copy; the tree moves when
  the Mac's board ends (its environments install kbench from `packages/kbench`), with the 13 workspace references in
  `mb.toml`, the 9 of `krn/py315/mb.toml` and a re-lock (the edit is scripted and counted). krn's published metadata
  does not name it, and the CI keeps skipping what needs it.
- [~] **The maps at every type** (batch 2): `krn.lib.maps.each(x, y, fn, acc)`, `fn` computed in `acc` and rounded
  once. 40 folders (the 29 E1 and E2 functions and 11 L1 activations) call it, their torch versions take kbench's
  Codec, and each declares float16, bfloat16, float8_e4m3fn and float4_e2m1fn for krn, torch and torch_compile; in the
  copy, checked at small on the M4 Pro, then a typed campaign on every device after the board.
- [ ] README for 0.0.2 (done in the copy): the version, the extras note, the 19 functions that take `method=`.
- [~] **The leaderboard moves to `tests/bench/`** (owner, 2026-11-27: "we dont own kernel bench by the way. What we have
  is to put our kernel leaderboard under krn/tests/bench/"; "it should be part of the repo itself, including the
  competition code"). Done in the copy: the 169 folders moved with every competitor's version (most were untracked,
  so they enter the repository at the new path); `kbench.toml`, the checkers' excludes and two test docstrings point
  there; `tests/conftest.py` takes `tests/bench` as a fourth suite with its own conftest and keeps it out of the fake
  scan (it holds other projects' code); AGENTS.md and CONTRIBUTING.md (decision 31, the test folders) say so. kbench now
  passes `--confcutdir=<examples>` to every sitting (`Environment.script` takes the project), so the tests' fixtures
  and guards never reach a timed version. The dated roadmap entries keep the old path. The Mac moves at its next gap;
  the NVIDIA hosts run trees pinned at dispatch, and every record keys by folder name, so the board joins across.
- [ ] The same gate on the Mac (torch, mpmath 1.3), between two parts.
- [ ] GitHub's gate on the four platforms, from a pull request, before `main` moves.
- [~] The board's krn failures fixed (above, in the 0.0.2 copy, 2026-11-28; the gate there: ruff, format, pyrefly,
  ty and the device-free tests pass); then README and the site, the commit, the version and the push.

- [x] The special functions of part 1 (in the copy, 2026-11-27): each `RealVersioned` with an approximate f32 version
  on an Apple GPU, fitted here against scipy in float64 and swept on the M4 Pro. kbench mid, f32, against the fastest
  competitor of the board: j0 0.470 ms (11.65; torch 0.521, 0.90), j1 0.434 (11.63; MLX 0.543, 0.80), i0 0.428 (3.27;
  Mojo 0.336, 1.27), i0e 0.429 (3.32; MLX 0.359, 1.19), i1 0.465 (3.48; Mojo 0.339, 1.37), erfc 0.342 (1.43; torch
  0.361, 0.95), ndtr 0.383 (1.47; Mojo 0.474, 0.81), gamma 0.375 (0.91; MLX 0.437, 0.86), gammaln 0.357 (0.47; MLX
  0.354, 1.01), digamma 0.429 (0.52; MLX 0.347, 1.24), expm1 0.325 (0.48; Mojo 0.328, 0.99). Forms: J0 and J1 on
  Cephes's plan (a polynomial below 2, modulus times the cosine of a phase above; 4.6e-7 and 2.9e-7 absolute); I0 and
  I1 below 8 as power series in x**2 of positive terms, the scaled ones past 8 as Chebyshev series in 16 / x - 1
  (5e-7 to 7.6e-7 relative); erfc and ndtr from erf's near polynomial and `_erfc_far`, exp(-z) (1 - e) S(1/x) / x
  with x**2 split exactly (6.4e-7 and 6.8e-7); gammaln by eight steps and three Stirling terms, gamma as gammasgn
  times its exponential (1.45e-5 relative); digamma by six steps; expm1 by a polynomial below 1/2 and the precise
  exponential beyond (2.7e-7). Found on the way: `math.fmax` drops a NaN, so each far arm keeps it explicitly; the
  exponential of I0 and I1 is taken in two halves so it does not overflow before they do; a negative zero keeps the
  sign the precise versions give. The gamma test names `method="precise"`, whose bounds it states. The shared tables
  (erf's near polynomial, I0's and I1's series) live in `math/core/constants.py`.
- [x] k0 and k1 claimed 3 units and the commit 9f27c1e fails its own test the same way (4.2220452e-10 against
  4.222044e-10): over 2**22 values each on [2**-10, 1] and [1, 100] on the M4 Pro, k0 is 3.5 and 4.7 units, k1 3.1 and
  4.3, and the parts are the precise exponential alone 1.4, 1 / sqrt(x) 1.5 and the rational 0.9, so the bound was
  never met. Dividing once ((P + Q) / (Q sqrt x)) measured 6.2 and multiplying by `rsqrt` 5.1, so the form stays;
  the docstrings state the measurement and the test's bound is 5 (no leaderboard folder uses either).
- [ ] M4 Pro, part 2 warm-up: krn's written matmul overruns kbench's 3 s run at mid in L1_003 (batched), L1_006 (large
  K), L1_014 and L1_015 (triangular): too slow, not wrong. It is the `@` route of batch 7 (library, device library or
  krn's own matrix code, measured); the library version (`_krn_library.py`) is the fast path today.
- [ ] krn's Metal disk cache holds 512 libraries, and a board part compiles more: it evicts during the round, so a
  recorded sitting can compile again (inside the 10 s bound). Raise the bound for campaigns, or key it by size.

## Open {#board-open}
- [x] crimson's disk (owner, 2026-11-27: "you can clean crimson"): removed the environment left from before the `.mb`
  rename (`research/reproducibility/.mainboard/envs`), the patos kernel cache, the cutok tiers, the CVPR method-source
  cache and uv's cache, 25.7 GB free after. Deleting the package cache would free about 9 GB only (its files are
  hardlinked into the environments), so it stays. AIZK's nine containers stayed healthy throughout.
- [ ] crimson, left for the owner: `~/.cache/huggingface` (22 GB of Qwen3 reranker and embedding and Gemma weights, a
  copy AIZK no longer mounts; it reads `~/.aizk/hf-cache`) is owned by root, written by a container in July, so it needs
  `sudo rm -rf /home/crimson/.cache/huggingface`. `research/reproducibility/datasets/experiments` (257 GB) stays until
  the lake answers: the center holds 51 of its 137 GB of multi_gpu_batch_survey, 3.5 of 20 of multi_gpu_remedy and none
  of the 101 GB methods_full_roster, so crimson may hold the only reachable copy; `mb host evict crimson
  research/reproducibility/datasets` then removes what the lake holds.
- [ ] The lake gives no answer: `/Volumes/PORTABLE` is mounted but a read fails with "Interrupted system call", through
  `ssh localhost` too, so the drive needs a look. Records stay under `tmp/bench/campaigns/`; ingest when it answers.
- [ ] silo's part 2 (512) shared the RTX 5080 with the manager's test runs from about 23:20 on 2026-11-27 to 01:40
  on 2026-11-28 JST: re-time those sittings or leave them out of the BEST report.
- [ ] The two locks: krn's hardware tests take Mainboard's card lease, kbench's sessions `/tmp/kbench.lock`, so a test
  run on a host waits for no kbench sitting; one lock for both, or a check of the host's running campaign first.
- [ ] Rebuild the board (`kbench.report best`, `krn-report`) as each part lands, and update the state above.
- [ ] A confirmation round on the contested cells after the screening.
- [ ] MLX at float16 and bfloat16: its versions are generic over the type but not listed in `[types]`.
- [ ] `krn_library` matmul at bfloat16: krn's library kernel takes f16, f32 or f64 and MPS f16 or f32 (`NoCandidate`).
- [ ] The CPU lines: krn's CPU backend against NumPy and numba, once the versions run there.
