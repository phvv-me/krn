# [~] Leaderboard campaigns: the live list {#board-campaigns}

**From the owner, 2026-11-27.** "We need to keep track of our benchmarking and leaderboard. Running it for fp4/8/16/32
on all devices." This page records every campaign that feeds the leaderboard: what ran where, at which number types,
where its records are, and what is left. The leaderboard is BEST (`python -m kbench.report best`, `leaderboard.md`)
and the pages `krn-report` writes in `docs/benchmarks/`. The manager updates this file as each campaign moves.

## The axes {#board-axes}
- **Types.** fp32 is the inputs' own float32; fp16 is float16 and bfloat16; fp8 is float8_e4m3fn; fp4 is
  float4_e2m1fn. A folder runs at a type when the `[types]` table of its `common.toml` names it, and a language runs
  there when that table's `languages` lists it, its version being written once for every type.
- **Devices.** The owned GPUs: the M4 Pro (`apple_m4`, the Mac), the RTX 5080 (silo, `sm_120`), the RTX 4090
  (pedro-cvlab, `sm_89`) and the RTX 3090 (crimson's GPU 1, `sm_86`). Not in this round: gold's GB10 (another user's
  vLLM held it at 90 percent on 2026-11-27), purple (shared, never set up), miyabi (its unlock budget), rented cards
  (an owner-approved campaign and cap first, CONTRIBUTING rule 35) and the CPUs (krn's versions are written for GPUs).

## Type coverage {#board-types}
57 folders of 169 run at narrow types (in the working copy, merged after the board); the other 112 run at float32
alone. The typed round (`campaigns/typed-1.toml`, krn against torch and torch_compile on the 57) runs on every device
after the board round. A family batch ends with its folders typed (its family kernel is generic over the element type) and a typed
campaign of them on every device ([family batches](../20-foundation-kernels/family-batches.md)). A folder takes a type
only where its inputs and outputs fit that type's largest value, so a typed row compares the function, not an overflow
convention (Apple's float-to-half conversion saturates, krn's fp8 saturates as NVIDIA's `cvt.satfinite` does, and

## Campaigns {#board-runs}
- [~] **board-1 to board-4** (2026-11-27): all 169 folders in four alphabetical parts of 43, 43, 43 and 40
  (`src/krn/_internals/round/campaigns/board-<n>.toml`), every language of each host's environments, the unrecorded
  round that fills the compile caches (a compile may take 600 s there), then two recorded rounds in drawn orders (kbench
  needs two to see the variance between processes), a sitting held to 3600 s. Records go to
  `tmp/bench/campaigns/board-<n>/`, the hosts' fetched home.
  - silo and pedro-cvlab: the four parts queued in each host's pueue, one at a time (silo handles 511 to 514,
    pedro-cvlab 1915 to 1918), dispatched from the tree of 2026-11-27 11:25 JST.
  - The Mac: part 1 from the tree, 11:30 to 15:13 JST (1,419 sittings, `/tmp/krn/il/manager/board-1-mac.log`). In the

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

- [~] N2_rounding_modes, uint16 (the patterns read as f16, outputs f32), on the M4 Pro: `math.round_away` gave +0
- [~] E2_erfinv, float8_e4m3fn: the inputs, uniform in (-0.999, 0.999), round to +-1.0 in e4m3fn, where erfinv is
- [~] The RTX 5080 examples (2026-11-28): eight failed in the 0.0.2 copy as in the conv copy, and pass in both now.

## The release after this round {#board-release}
Publishing is a version bump pushed to `main`: `publish.yml` runs `ci.yml` (ruff, format, pyrefly, ty, the tests that
need no device, a wheel smoke test; Linux x86 and arm, macOS, 3.14t; installed by `uv sync --extra dev`, so no torch),
then uploads to PyPI and tags. `math-surface` is 63 commits ahead of `origin/main` and none behind.
- [~] The gate on Linux without torch (gold, `/tmp/krn-ci`, 2026-11-27): ruff, format and the tests pass. pyrefly
  and ty failed on 228 and 232 unresolved torch imports (commit 4925a60 of 11-17 dropped main's tolerance, and krn now
  has `lib/torch_ops.py`): restored for torch alone in both (`ignore-missing-imports`, `allowed-unresolved-imports`),
  so macOS, which installs the extra, still checks those files. ty also rejected `mpmath.mpf` as a type under mpmath
- [x] **kbench** (owner, 2026-11-27: keep it private; the version is 0.0.2). krn's base dependencies held
- [~] **kbench moves into krn** (owner, 2026-11-27: "Yes, fix this", on running the leaderboard from a krn checkout
- [~] **The maps at every type** (batch 2): `krn.lib.maps.each(x, y, fn, acc)`, `fn` computed in `acc` and rounded
- [ ] README for 0.0.2 (done in the copy): the version, the extras note, the 19 functions that take `method=`.
- [~] **The leaderboard moves to `tests/bench/`** (owner, 2026-11-27: "we dont own kernel bench by the way. What we have
- [ ] The same gate on the Mac (torch, mpmath 1.3), between two parts.
- [ ] GitHub's gate on the four platforms, from a pull request, before `main` moves.
- [~] The board's krn failures fixed (above, in the 0.0.2 copy, 2026-11-28; the gate there: ruff, format, pyrefly,

- [x] The special functions of part 1 (in the copy, 2026-11-27): each `RealVersioned` with an approximate f32 version
- [x] k0 and k1 claimed 3 units and the commit 9f27c1e fails its own test the same way (4.2220452e-10 against
- [ ] M4 Pro, part 2 warm-up: krn's written matmul overruns kbench's 3 s run at mid in L1_003 (batched), L1_006 (large
- [ ] krn's Metal disk cache holds 512 libraries, and a board part compiles more: it evicts during the round, so a

## Open {#board-open}
- [x] crimson's disk (owner, 2026-11-27: "you can clean crimson"): removed the environment left from before the `.mb`
  rename (`research/reproducibility/.mainboard/envs`), the patos kernel cache, the cutok tiers, the CVPR method-source
  cache and uv's cache, 25.7 GB free after. Deleting the package cache would free about 9 GB only (its files are
  hardlinked into the environments), so it stays. AIZK's nine containers stayed healthy throughout.
- [ ] crimson, left for the owner: `~/.cache/huggingface` (22 GB of Qwen3 reranker and embedding and Gemma weights, a
  copy AIZK no longer mounts; it reads `~/.aizk/hf-cache`) is owned by root, written by a container in July, so it needs
  `sudo rm -rf /home/crimson/.cache/huggingface`. `research/reproducibility/datasets/experiments` (257 GB) stays until
- [ ] The lake gives no answer: `/Volumes/PORTABLE` is mounted but a read fails with "Interrupted system call", through
- [ ] silo's part 2 (512) shared the RTX 5080 with the manager's test runs from about 23:20 on 2026-11-27 to 01:40
- [ ] The two locks: krn's hardware tests take Mainboard's card lease, kbench's sessions `/tmp/kbench.lock`, so a test
- [ ] Rebuild the board (`kbench.report best`, `krn-report`) as each part lands, and update the state above.
- [ ] A confirmation round on the contested cells after the screening.
- [ ] MLX at float16 and bfloat16: its versions are generic over the type but not listed in `[types]`.
- [ ] `krn_library` matmul at bfloat16: krn's library kernel takes f16, f32 or f64 and MPS f16 or f32 (`NoCandidate`).
- [ ] The CPU lines: krn's CPU backend against NumPy and numba, once the versions run there.
