# [~] Leaderboard campaigns: the live list {#board-campaigns}

**From the owner, 2026-11-27.** "We need to keep track of our benchmarking and leaderboard. Running it for fp4/8/16/32
on all devices." This page records every campaign that feeds the leaderboard: what ran where, at which number types,
where its records are, and what is left. The leaderboard is BEST (`python -m kbench.report best`, `leaderboard.md`)
and the pages `krn-report` writes in `docs/benchmarks/`. The manager updates this file as each campaign moves.

## The aim {#board-aim}
The owner, 2026-11-30: "What I wanted is to aim to have 70% of the examples where krn is fastest in every device." A
cell is one machine, problem and type, read at the largest size class another language ran correctly on the steady
series; krn wins it when its best correct row (written or library) is the fastest. The aim is that krn wins at least
70% of the cells of every device, with no tolerance band.

## The oracle of a product {#board-product-oracle}
The owner, 2026-11-30: "for matmul and mat-vec mul cases, our reference oracle should be cublas / nvmath. It is likely
very hard to beat it, but if we can match it should be enough, so we should not even need triton or torch in these
cases if it is indeed faster, maybe just serve as comparison for number of tokens." So a cell of a matrix product or a
matrix-vector product on an NVIDIA card is judged against the vendor library alone: the `nvmath` row (nvmath-python,
cuBLAS and cuBLASLt underneath), and krn wins the cell when its best correct row is as fast as that row. Triton's and
torch's rows stay in those folders as the comparison of how many tokens a version takes, not as the time to beat. Where
another row is faster than the library (a fused kernel the library lacks), the library still sets the cell and the
faster row is named beside it. Not yet in BEST or `krn-report`, which still take the fastest other.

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

- [~] **board-6** (2026-11-29) {#board-6}: the 63 folders at every type a problem names, one plain pytest session a
  folder. The other languages ran once in each host's bench environments (silo, pedro-cvlab, the Mac at small, kb and
  then mid); krn's rows ran in the krn environment, on the Mac from a worktree at `cedc694` and on the two cards from
  copies of the tree as it changed, the last rows at `29f7e30`. The rows are in the lake under
  `krn/krn.py/tmp/bench/board6`, `board6b` and `board6c`. A cell is a problem, a type and a machine; krn's best correct
  row (written or library) is read at the largest size class another language ran correctly, on the steady series.
  - **RTX 5080**: 324 cells, krn correct in 324 and the fastest in 142 (44%). The widest gaps: 8 forward convolutions against Triton's implicit GEMM (1.48x to 2.08x; cuDNN and krn's own kernel are level), the
    cross entropy at float16 and bfloat16 (2.4x, the row tile is staged in shared memory for two reductions), the
    layer norm at fp8 and fp4 (2.1x to 2.4x, the conversions), the two scans of R1 (6.5x, 31 us of host time a scan
    call), the pipelined tile loop of M1 (6.5x: the host queues it in 3 us, and the device takes 26 us against 10
    for the loop with no stages, so the 128 steps of the three-stage ring cost about 125 ns each in barriers; each
    thread reads only the element it copied, so the barrier of such a stage can go, or the copy be a true
    asynchronous one) and one small fp4 loss (the triplet
    margin at 3 by 70, 6.3x at `29f7e30` and 1.5x after it: its term is a partial that binds a device tensor, which
    no kept launch held; it takes the repeated launch now, 26 us a call, and a batch of the steady series is then
    16 calls, so the device's wake after the synchronize, about 0.75 ms, is most of each sample).
  - **RTX 4090**: 211 cells (the other languages' first pass), krn correct in 210; how many it was the fastest in was
    not counted. The widest gaps: digamma at float16 and bfloat16 (1.47x), the layer norm at fp8 (2.4x), and the cluster problem, which sm_89 cannot run.
    The normalization, layer norm, reduction and softmax folders were measured again at `29f7e30`: the same counts.
  - **M4 Pro**: 332 cells, krn correct in 289 and the fastest in 127 (38%), at `cedc694`. No correct row in 43 (27
    time out at mid: krn's own convolutions, poolings and written products; 7 need hardware the Apple GPU lacks). The
    widest gaps among the rest are krn's Metal kernels against MPS and MLX: products 1.6x to 2.3x, reductions over a
    dimension 4x, scans 2.8x, the half-float maps 1.4x to 2.4x.
  - Found and fixed on the way (`8f03b02` to `29f7e30`): the register route of a float product (6 to 20 TFLOP/s on
    the RTX 5080 for krn's own kernel), the launch paths of struct arguments, failing kernels whose checks cannot
    fail, plans of several launches, and two regressions the board caught that no test did (a cut row's check before
    a barrier; a masked vote on a one-lane warp).
  - What the remaining cells need, each a feature and not a tuning: asynchronous copies ahead of the product
    (`num_stages`), a strided tile read, one pass for several reductions of a row, table codecs for fp8, and a
    leaner call path for host operations that allocate their result.
  - **Later the same day** (after `74bd692`), from full passes of krn's rows on both cards and the cheap folders on
    the Mac: RTX 5080 312 of 324, RTX 4090 210 of 211 (the one left is the cluster problem, which sm_89 cannot run).
    What moved them:
    - **Vector accesses to global memory.** The fp8 and fp4 layer norms cost what float16 did, 0.45 ms, because every
      element was its own load: a vector load printed with the element's alignment is split by the NVIDIA backend.
      A CUDA launch now passes every tensor pointer on 16 bytes (`Target.tensor_alignment`; a pointer off 16 bytes
      goes down to one and the difference into the offset, so imported memory at any address still launches), and
      a run that starts on a multiple of its width is one `ld.global.v4.b32`: fp8 0.45 to 0.195 ms (Triton 0.186).
      "Table codecs for fp8" was a wrong guess; the conversions were never the cost.
    - **digamma on NVIDIA at f32**: the six recurrence steps are one division (the sum of 1 / (y + i) as P'(y) /
      P(y)) and the series stops where an f32 does. 0.81 to 0.66 ms on the RTX 5080, and the two half-float cells of
      the RTX 4090 pass (they were 3% over the bound).
    - **A partial that binds device tensors on the prepared and the hot launch**: 26 to 4.6 us a call, which closes
      the small fp4 triplet loss.
    - **A value that is a function of its coordinates is computed where it is read** (a cast of a range under a
      broadcast was staged in shared memory, 16 KB and a barrier, in the cross entropy); measured next.
    - `Tensor.cumsum` on NVIDIA holds its scan object and scratch: 32 to 22 us a call. R1 is still 4.4x: torch runs
      one scan and a subtraction where the krn version runs two scans.
  - **The Mac's vendor route**: `lib_mps` declared the MPS product and declined every problem. It runs now (the
    stream commits a command buffer the vendor kernel encodes into), takes operands held transposed by MPS's own
    flags, and is the target's first choice: 512 by 4096 by 4096 at f32 in 3.4 ms where krn's own kernel takes 61
    (torch 3.3). Two things the board found on the way: the tuning file held winners stored when MPS declined, so
    those sizes kept krn's kernel (the candidate's version now carries the adapter's revision), and the timing
    contest ran a contender's two calls whatever they cost, which on the Mac held the GPU for seconds and timed out
    the rows around it (a contender whose warm call has not finished in twice the fastest has lost, and a problem
    whose static choice takes over 5 ms a call is not contested).
  - **MPSGraph on the Mac** (after `ace060a`; the binding joined krn's `apple` extra): `lib_mpsgraph` builds a graph
    of one operation a problem and encodes it over krn's own Metal buffers, operands and result, with no copy.
    `Conv` takes it for every rank, stride, dilation, group and transpose (15 cases against the definition in
    `tests/integration/test_convolution.py`, which krn had no test for), and so do the host reductions of values
    over an axis and the scans. A convolution of 16 by 64 by 128 by 128 by 128 filters of 3 by 3 takes 5.4 ms
    (torch on MPS 5.3). Positions stay with krn's kernel: MPSGraph's argmax breaks a tie otherwise than NumPy.
    What the board found on the way: a stream held every library result until a marker 256 launches later, tens of
    gigabytes of convolution outputs on the Mac (a marker is now due by bytes held too); and a row that overruns
    leaves its work on the GPU under the next rows of the session, so the Mac's heavy folders were measured one
    problem a session.
  - **The Mac's half-float maps and activations** (about 32 cells) were not bound by krn's function bodies, as the
    line above this one said for a few hours: `abs` took the same 1.65 ms for 67 M float16 values as the others,
    against MPSGraph's 1.3 ms. The maps family kernel ran an element a thread; as tiles (a block a run of 4096) it
    takes 1.21 ms, and sin, log1p and the rest follow (1.3 to 1.5 ms). `maps.each` runs tiles on an Apple GPU and
    an element a thread elsewhere, since on the RTX 5080 the tile form is level for light functions and slower for
    gamma and gammaln. Computing in float16 itself was tried first and withdrawn: it gained four cells and put elu
    and selu outside their tolerance. M4 Pro: 264 of 332.
  - **Still open on the Mac**: 3-D convolutions through MPSGraph are 2x to 3x behind MLX's own kernels; the smallest
    problems pay MPSGraph's 100 us a call against MLX's 32 us; normalizations (11 cells) and scans (1.5x behind
    MLX); poolings and positions have no library call in krn.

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
