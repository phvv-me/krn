# Four lanes, December 10 {#lanes-1210}

The owner, 2026-12-10, first: "focus on 6 lanes and create detailed plans and goals for all of them, explaining how
they will all be worked at the same time and together"; then: "There are also blog posts explaining the answers and we
should follow them but notice they might exploit how the benchmark works, so we need to ensure our leaderboard is fair
... Maybe we should have SOL measurements in krn.hw? We can also link the open solutions in the reference to start from
them and use them as competitors ... think if we need to introduce more feature to krn itself, IL or compiler ... Looks
also for potential bugs ... breakdown the problems more but work on less things. Be realistic." So the six lanes became
four, each cut into pieces an agent finishes and a reviewer checks in a few hours. The day's state and the owner's
devices are in [README.md#plan-1210](README.md#plan-1210).

## What GPU MODE runs {#lanes-gpumode}

Read on December 10 (gpumode.com, `gpu-mode/reference-kernels`):

- **Open:** the eight PMPP v3 practice problems (vectorsum, vectoradd, sort, prefixsum, matmul, histogram, grayscale,
  conv2d; leaderboards 777 to 784) on B200, H100, A100 and L4. The `GM_*` folders mirror most of them; sort has none.
  NVIDIA's CCCL team holds most first places with `cuda.compute` (CUB from Python; its sort is two to four times the
  next entry, NVIDIA blog, February 18, 2026).
- **Ended in July:** Linear Algebra, B200: batched Cholesky (776), compact Householder QR (773, 774), `eigh` (775), all
  float32, checked by properties. Winners: QR 10billiontokens, gau.nernst, dhu.randhar; eigh teelaitila; Cholesky
  zhongmingee. Write-ups: gau-nernst's panel QR on B200, ml-mike's "QR Decomp at the Speed of Light", fishmingyu's
  `qrv2-gpu-mode`, two autoresearch posts. An outside audit (tnpg.io) tried about a thousand inputs an entry and broke
  every top-five QR and Cholesky entry on some.
- **Ended in February:** NVIDIA's NVFP4 hackathon on B200: `nvfp4_gemv`, `nvfp4_gemm`, `nvfp4_dual_gemm`,
  `nvfp4_group_gemm`, each with a speed-of-light table (GEMV 7168 x 16384: 8.6 µs). A team's agent won a day by timing
  one launch over all of a benchmark's problems while the correctness run saw them one at a time; GPU MODE disqualified
  it and moved to `eval_better_bench.py`, which draws 50 input sets a benchmark, times the 50 calls together and checks
  every output. A grouped-GEMM entry of 11.19 µs was struck the same way.
- **Ended in April:** AMD's MI355X problems (`amd-mxfp4-mm`, `amd-moe-mxfp4`, `amd-mixed-mla`), for when the AMD card
  arrives.

What the winning code can be to us: the submissions (`GPUMODE/kernelbot-data`) carry the license "other" and
`reference-kernels` none, so we link them and learn from them but copy none into krn.s tree. The licensed ones can
be competitor versions: `Dao-AILab/quack` (Apache-2.0, has `gemm_sm120.py`), `RIKEN-RCCS/GEMMul8` (MIT, Ozaki II),
`cuda.cccl` (a package we already carry). Most winning entries target sm_100 (`tcgen05`), which none of our cards has:
the RTX 5080 and GB10 are sm_120 and sm_121 (`mma.sync` only), the GH200 is sm_90, and whether Thor (sm_110) runs them
is a thing to check, not to assume.

## MLSys 2026 papers beside the lanes {#lanes-mlsys}

The owner, 2026-12-10, asked that papers of the MLSys 2026 proceedings
(`proceedings.mlsys.org/paper_files/paper/2026`) be considered; the setup session read them and placed them so:

- **FlashInfer-Bench**: a trace schema (kernel definition, workload, implementation, evaluation), a harness aware of
  correctness and speed, and a comparison across languages. Lane A reads it for its fairness rules.
- **ProfInfer**: eBPF probes on runtime functions, for Lane B's host path. eBPF needs root, so rootless `perf` comes
  first: odin, Thor and loki run at `perf_event_paranoid` 2 since December 10.
- **Event Tensor** (dynamic megakernels): an idea for B3.
- **Wave** (a Python kernel DSL): a candidate competitor, later.
- **HipKittens** (AMD kernels): for loki's R9700, later. **FlashAttention-4**: for the attention item, later.
  **AccelOpt** (agentic kernel optimization): later.
- **SpecDiff-2** (speculative decoding) does not bear on today's kernels.

## Is our board fair? {#lanes-fair}

Each way GPU MODE's board was gamed, and what kbench does today (read in `kbench/plugin.py`, `data.py`, `callee.py`):

| Exploit | kbench today | Change |
|---|---|---|
| Work shared across calls (the NVFP4 super-batch; a cache keyed on the input's address) | checks the first call's output only, then times repeated calls on the same arrays | check the last timed call's output too, and time over several input sets drawn apart, as `eval_better_bench` does |
| Inputs and checked rows known in advance | the seed is in each `common.toml`, and the sampled rows follow it | a seed drawn per board session (`--bench-seed` exists), recorded in every row |
| A weak checker (the linear algebra audit) | an f64 reference, whole where it fits, sampled rows past `MAX_WHOLE_BYTES` | property checks for factorizations, and a Hypothesis search for an input that breaks a version |
| Work outside the timed call | krn's `plan_matmul` and nvmath's `Matmul` are timed as prepared plans, torch as a whole call | a row records that it is a prepared call; the owner decides whether a plan ranks against a call |
| Lazy evaluation or a second stream | MLX versions call `async_eval`, every JAX version `block_until_ready`, the clock synchronizes the device | none |
| An impossible time | nothing bounds a row | the share of speed of light, below |
| Cache warmth | a flush before each sample, then a batch of calls of at least 1 ms, so small cells run in a warm L2 for every language alike | none; GPU MODE's numbers flush before every call, so a comparison with theirs says so |

The same rules hold for krn's own versions: an agent that makes krn faster by any of these is the case GPU MODE
disqualified. One reviewer question on every lane is whether a change computes the answer on every call.

## Speed of light in krn.hw {#lanes-sol}

`krn.hw.peaks.PeakRates` already holds a device's memory bandwidth and each dtype's FLOP rate, with their source
(library, table or measured), and every kbench row already carries `achieved_gb_s` and `achieved_tflop_s` from its
folder's `[work]` (`ops`, `bytes`). What is missing is the join: a row's share of speed of light, the larger of its
achieved rate over the peak bandwidth and over the dtype's peak FLOP rate, at the clock the gate records. A row above
1.05 is impossible and marked so, which catches a skipped computation as well as a wrong `[work]` formula. The report
shows the share beside each cell, so a cell krn "holds" at 8% of speed of light reads as unfinished. Where the table is
wrong (Thor and GB10 clocks move; the M4 Pro's DVFS sits at 338 or 1,578 MHz), a measured peak (a stream copy and a
matrix-unit loop) replaces it with the source `measured`.

## The lanes {#lanes-four}

| Lane | Owns | Devices for timing | Pieces |
|---|---|---|---|
| A. Fair board | `tests/bench/harness/`, `src/krn/hw/peaks.py`, `src/krn/facts/peaks.py` | any idle card, one A/A | 5 |
| B. The call | `src/krn/runtime/`, `src/krn/lib/general.py`, the held-call modules | RTX 4090 (cvlab), M4 Pro | 3 |
| C. NVFP4 GEMV | the NVIDIA block-scaled lowering, `lang/nv/instructions.py`, a new `B1_nvfp4_gemv` folder | RTX 5080 (cvlab) | 4 |
| D. Batched Cholesky | a new `la/factor/`, a new `LA1_cholesky` folder | Thor, GH200 (`debug-g`) | 4 |

### Lane A: fair board {#lane-fair}

- **A1.** Check the output of the last timed call, every size class.
- **A2.** Time over two to four input sets drawn from the session seed at large sizes (memory allows four at mid),
  the sets rotated between batches; rows record how many.
- **A3.** A seed a board session, recorded; the sampled rows drawn from it.
- **A4.** The speed-of-light share as above, with `impossible` as a row status no ranking counts.
- **A5.** A field `prepared` on a row whose timed call reuses a plan.

**Done when** an A/A of three folders (`L1_001`, `GM_02`, `L1_023`) on the RTX 4090 and the M4 Pro shows the steady
times unchanged within the gate's ROPE, and a planted cheat (a version that returns a cached output) fails. Lane A
changes what every lane measures, so it merges last, after its own A/A, and the other lanes are gated on the base
kbench.

### Lane B: the call {#lane-call}

The largest count of cells: several hundred are floor-bound.

- **B1.** One held launch for each allocating library call (`la.softmax` 28 to 35 µs against 6.3 into a kept output),
  the scans (31 µs against CUB's 4.3 alone), cuDNN convolution.
- **B2.** `Hot.take` flattened: one context token for `_current` (1.46 µs), the match compiled into the held launch
  (`_match` 1.26), one lock taken once.
- **B3.** (stretch) Graph replay as the body of a held call of several kernels.

**Done when** on the RTX 4090 `each cos` at 1,000 values is at most 3.0 µs (4.15 now, torch 2.37) and held softmax,
layer norm, sum and cumsum at most 5 µs; the gate shows no cell slower on any device.

### Lane C: NVFP4 GEMV on the RTX 5080 {#lane-nvfp4}

GEMV before GEMM: memory-bound, so its speed of light is the DRAM's and a first kernel can reach it.

- **C1.** `consumer-mx.diff` checked on the RTX 5080: MXFP4, MXFP6 and MXFP8 native rows correct against the decoded
  product.
- **C2.** The folder `B1_nvfp4_gemv`: GPU MODE's shapes (7168 x 16384 x 1, 4096 x 7168 x 8, 7168 x 2048 x 4), e2m1
  K-major operands, e4m3 scales per 16 values, fp16 out; versions torch `_scaled_mm`, nvmath (cuBLASLt's block-scaled
  modes) and quack's sm_120 path if it runs.
- **C3.** krn's NVFP4 product through `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` with
  `ue4m3` scales. First question, answered by reading the IL before writing code: does the block-scaled op that
  `consumer-mx.diff` added take the scale vector size and scale type as parameters, or only `1X` and `ue8m0`?
- **C4.** The GEMV schedule: the 16-byte loads and scale staging of "Twelve Attempts at an FP4 Kernel", against its
  table of shapes.

**Done when** the three shapes are correct and krn's row is at least 80% of the RTX 5080's DRAM speed of light.

### Lane D: batched Cholesky {#lane-cholesky}

One factorization done properly, since every entry that won GPU MODE's broke on some input.

- **D1.** The folder `LA1_cholesky`: GPU MODE's grid (thousands of small matrices up to one 32768 x 32768; 16 MiB of
  input from n = 32 to 1,024), a property check (residual, lower triangle, positive diagonal), and a Hypothesis search
  over planted spectra, near-singular, scaled and tridiagonal inputs; versions torch (cuSOLVER and MAGMA), JAX, CuPy,
  MLX.
- **D2.** `la.cholesky` for small n: one matrix a warp or a block, held in registers or shared memory. First question,
  answered from `KRN_DEBUG_KEEP=steps`: does the compiler keep a 32 x 32 tile in registers through loops of constant
  bound, or spill it to local memory?
- **D3.** Blocked right-looking `la.cholesky` for large n, the trailing update through `@`.
- **D4.** (stretch) The same Cholesky with the trailing update in bf16, refined to f32, on Thor: the first rung of the
  ladder from fp4 up.

**Done when** every device is correct on D1's search, and the GH200 and Thor rows exist for every size.

## Later {#lanes-later}

QR, Ozaki II f64 products (GEMMul8 as the competitor), NVFP4 GEMM, element and row code, the primitives and the sort
folder, Hopper attention, strings, and the devices arriving on Friday. Each waits for one of these four to close.

A view of the whole machine (owner, 2026-12-10: "is there any tool like nvitop / nvtop that could show all the
cpus/gpus/system at the same time including the driver versions ... krn should have that tool if possible"). On the
hosts it is nvtop 3.4 (NVIDIA, AMD, Intel xe and Apple GPUs, each with its driver) and btop 1.4.8 (CPUs, memory, disks,
network), both in the dotfiles toolbox on every machine from December 10. In krn it is not a program, since krn has
no command line: `krn.hw` already reads each device's clocks and memory through its adapter (NVML, IOReport, and the gate's `during`),
so the piece is one snapshot of every device `krn.devices()` lists, with driver and runtime versions, clocks against
their maximum, memory, power and temperature, printable and recorded beside a benchmark row. The gate's clock rule
(#anatomy-ab) is its first reader.

## How the four run together {#lanes-together}

Checked by the manager at 12:55 to 13:02 JST on December 10: the files each lane's pieces reach, read in the tree; the
hosts, read over ssh; the stack, built whole (`stack.sh <copy> all`: 128 diffs apply to today's tree, 19 files with
fuzz, none refused).

### One base {#together-base}

The tree and the 128 stack diffs land as local commits on `main`, nothing pushed, and `stack.txt` keeps only its
comments; this waits for the owner's word, and so do the lane branches and the merge commits on `int/1210` below.
The 26 diffs outside the stack stay files in `tests/hardware/`, and each is named under the lane whose files it
touches. Each lane is one agent in a worktree `krn/lanes-1210/<a|b|c|d>` (beside `krn/krn.py`, inside the
workspace so `mb run` reaches it) on a branch `lane-<a|b|c|d>/1210` from the base. Agents commit on their own branch
only; they do not touch `main` or `int/1210`, push, or edit a file the table below gives another owner.

### Files {#together-files}

Two corrections to the table above came out of reading the modules: `lang/nv/` is not one lane's (scans and cuDNN are
Lane B's), and kbench cannot run D1's property check (`Data.check` compares sampled rows to a reference with
`allclose`; it has no hook for a property and no Hypothesis).

| Owner | Files | Note |
|---|---|---|
| A | `tests/bench/harness/` (kbench), `tests/bench/conftest.py`, `src/krn/profile/bench/` (krn's host for kbench, which carries the peaks to a row), `src/krn/hw/peaks.py`, `src/krn/facts/peaks.py` | parked `kbench-lock-tmpdir` and `linear-cross-entropy` touch `plugin.py` and `languages.py`; A5 marks `prepared` without editing the two `common.toml` C1 changes |
| B | `src/krn/runtime/` (`launcher.py`'s `Hot`, `settings.py`, `api.py`'s generation and streams), `src/krn/frontend/kernel.py` (`Kernel.match`, `_sharing`), `src/krn/lib/general.py`, `src/krn/lib/lib.py`, `src/krn/lib/tensor_scan.py`, `src/krn/lib/tensor_reduce.py`, `src/krn/lib/convolution/`, `src/krn/la/lines/`, `src/krn/lang/nv/cccl.py`, `src/krn/lang/nv/cudnn.py` | `contest-in-turn.diff` touches only `general.py`, so B checks and carries it; parked `conv-widened`, `float32-conv-sums` and `unknown-target` touch B's files and stay parked |
| C | `src/krn/frontend/block_scaling.py`, `src/krn/_internals/il/legal/matrix.py`, `src/krn/_internals/il/passes/matrix.py`, `src/krn/_internals/il/print/spellings.py`, its additions to `_internals/il/ops.py` and `compiler/capture.py`, `src/krn/lang/nv/instructions.py`, a new module for its NVFP4 product, `tests/bench/B1_nvfp4_gemv/`, `tests/integration/test_block_scaled_products.py`, and through `consumer-mx.diff`: `src/krn/facts/targets.py`, `tests/bench/common/py/block_products.py`, `tests/bench/L1_001_square_matmul/common.toml`, `tests/bench/L1_matmul/common.toml` | the line that makes the NVFP4 body one of `@`'s (in B's `lib.py`) is the manager's, at the merge |
| D | `src/krn/la/factor/`, the `cholesky` export in `src/krn/la/__init__.py`, `tests/bench/LA1_cholesky/`, `tests/integration/test_cholesky.py`, `tests/properties/test_cholesky.py` | no compiler file: if D2 finds the 32 x 32 tile spilled, D writes the shared-memory form and reports the cause (parked `held-registers.diff` is the related work) |
| manager | `roadmap/`, `tests/hardware/stack.txt`, `tests/bench/leaderboard.toml` (the B1 and LA1 entries), README.md, `docs/`, AGENTS.md, CONTRIBUTING.md, `mb.toml`, `../krn.dev` | a lane sends its README and leaderboard text with its hand-over |

Examples, numbered now so no two lanes take one: C promotes `640_dense_multiply_block_scaled_nvfp4` and may use 641 to
644; D promotes `627_dense_factor_and_solve_a_tile` and may use 626 and 629; A and B add no public surface. D1 times
against an f64 reference factor (the Cholesky factor of a positive definite matrix is unique, so the existing check
holds), and runs its property check and Hypothesis search outside kbench: `tests/properties/test_cholesky.py` for krn
on every device, and the same search over the competitors as a lane script whose rows go under the lane's evidence.
A kbench hook for property checks waits until Lane A has merged.

### Devices {#together-devices}

| Host | Device | State at 12:56 | Use today |
|---|---|---|---|
| pedro-cvlab (odin) | RTX 5080 (`CUDA_VISIBLE_DEVICES=1`) and RTX 4090 (`=0`) | both idle, driver 620.70.10, no kbench session, pueue idle, `krn` and `bench` envs; rebooted after the owner's root setup and back at 13:03 with both cards (`nvidia-smi -L`), `perf_event_paranoid` 2 | C times on the 5080; B and A's A/A on the 4090; two required gate devices. Lane B's RTX 4090 is this host's second card |
| thor | Thor, sm_110 | back from its reboot (up 3 min), MAXN, `krn` and `bench` envs, pueued not started, `jetson_clocks` not confirmed (owner, root) | D's timings; a gate device |
| miyabi-g | GH200 | login master live; `ai-interact-g` 8 of 1,023 nodes used, `debug-g` 41 of 48, `debug-mig` 39 of 48; `krn-product-family` still "submitting" since December 2 (no confirmed PBS handle) | D's GH200 through a held line on `ai-interact-g`, `debug-g` beside it; the gate's `gh200-mig` on `debug-mig`; the stale record is reconciled before the first dispatch |
| gold | GB10, sm_121 | 96% busy with another user's two processes (45 GB); four pueue jobs queued since October 31 and December 2 (548 to 551; 550 and 551 are krn's, 548 and 549 another project's survey) | correctness only (C's sm_121 check); its gate row is read against its own A/A; krn's two stale jobs are settled before the first train's dispatch |
| loki | RTX 3090, sm_86 | up and idle, no environment prefixes, pueued inactive, `perf_event_paranoid` 2 | none today: its `krn` environment is not installed |
| this Mac | M4 Pro | 26 GB, 32 GiB free disk (the floor is 30) | B's timings and A's A/A, in quiet windows only |

crimson and macmini did not answer, and silo is out for now (owner, 2026-12-10: "There is no silo for now"), not only
unreachable. pedro-cvlab holds three lanes' timing cards and two of the gate's required devices, and it stays as it is
today (owner, 2026-12-10: "we will leave odin as is and work with it as is, no wipe for today"). Its two cards share one
`/tmp/kbench.lock`, so A, B and C time there in turn: a lane that finds the lock held waits, and none times during a
train. The Mac times only while no agent runs a check on it.

Code reaches the hosts two ways. On an ssh host (pedro-cvlab, thor, gold) a lane copies its worktree to
`<host>:krn-1210-<lane>/` and runs the environment's own interpreter there (krn skill, rule 7). A PBS job ships only
`krn/krn.py`, so for miyabi-g the lane writes `git diff <base>` to `tests/hardware/lanes-1210/<lane>.diff`, its one
file in the main checkout, and the job builds the base and that diff with `stack.sh`, as the gate's sides do.

The Mac has 26 GB for five agents, so a lane runs ruff, the format check, pyrefly and ty on the files it changed, and
its device tests on its hosts; the whole `krn-fast` runs once a lane at each train, by the manager, one at a time.

### Pieces {#together-pieces}

| Starts at once, after the base | Waits on |
|---|---|
| A1 (check the last timed call), A3 (session seed), A4 (share of speed of light), A5 (`prepared`) | A2 on A1 (the same timing path); A's merge on its A/A |
| B2 (`Hot.take` flattened, its causes already measured), the `contest-in-turn.diff` check | B1 on B2 (the held library calls build on the flattened take); B3 (stretch) on B1 |
| C1 (`consumer-mx.diff` on the 5080), C3's question (read the block-scaled op in the IL) | C2's krn row on C3; C4 on C3 |
| D1 (the folder and its search), D2's question (`debug.keep` steps of a 32 x 32 tile) | D2's kernel on its question; D3 on D2; D4 (stretch) on D3 |

B, C and D time with the base kbench; their cells are checked again by A's last-call check when A merges at the second
train.

### Agents {#together-agents}

Five at once: four Opus implementers, one a lane, and one Sonnet slot that takes, in turn, the device recheck before a
train, the independent review of a lane that has handed in, and the A/A comparison. The reviewer has not seen the
lane's reasoning: it reruns the lane's evidence and asks whether the change computes the answer on every call. A
lane's brief forbids detached loops and `nohup`: every repeated run is a bounded foreground command. After a lane
returns, the manager checks `ps` for orphans with parent pid 1 before the next timing.

### Trains {#together-trains}

At about 15:00 and 21:00 JST the manager merges each reviewed branch onto `int/1210` with
`git merge --no-ff --no-commit`, runs `krn-fast`, then commits; writes `int/1210` against the base as one diff in
`tests/hardware/lanes-1210/`; and runs the A/B gate (`tests/hardware/ab/`, sides `all` and `all+lanes-1210/<train>`) on
every device of `devices.toml` that answers. BEST decides; a change that slows a cell goes back to its lane with the
cell. Rows go to `evidence/bench/lanes-1210/<lane>/`, ingested and evicted after each train, and each train's cells
closed and left, by cause, are written here and in [board-campaigns.md](05-profiling/board-campaigns.md). Realistically
the 15:00 train carries C1 and D1's folder at most; B2, C3, D2 and Lane A go to 21:00.
