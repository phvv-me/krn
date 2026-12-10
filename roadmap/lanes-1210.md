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

What the winning code can be to us (the owner asked on December 10 whether the hackathon and the competition carry the
same license and whether our use is allowed; the texts were read that day). GPU MODE's own materials all carry one
license since June 9, 2026, the "June 9 Researcher Reciprocity License" 1.0: `reference-kernels` (problems, reference
code, evaluators; an Open RAIL-S adaptation; MIT, "Copyright (c) 2025 GPU MODE", before that day), `kernelbot` (the
platform) and the dataset of every submission, `GPUMODE/kernelbot-data` (an Open RAIL-D adaptation; Hugging Face lists
it as "other"). It grants copying, changing and redistributing with attribution, a link to the license and a notice of
changes, and has one restriction: using the materials to train or improve an AI model that is then offered under terms
that keep GPU MODE's researchers from generating, evaluating, benchmarking or publishing with it. NVIDIA's terms for
the Blackwell NVFP4 hackathon (November 3, 2025 to February 13, 2026) are contest rules about eligibility, prizes and
liability, with no clause on who may reuse the problems or the entries. So timing krn on their problems is allowed
twice over: `B1_nvfp4_gemv` takes the three shapes, the tolerance and the idea of the torch row (one
`torch._scaled_mm` a batch, blocked scales) from the MIT revision `baaabf45` of November 11, 2025, its files written
anew, and the new license would allow the same with attribution. `LA1_cholesky` is the other case: GPU MODE's
Cholesky problem (`problems/linalg/cholesky_py`, leaderboard 776) was added on July 13, 2026, so it was never MIT; the
folder takes its benchmark grid and the definitions of two input families, in its own NumPy code, and names the
source, the revision and the June 9 license in its `common.toml` (asked of Lane D at 15:40). The rule for krn's tree stays: pin a revision and
name its license beside the source, take nothing from the head without its license and notices, and copy no entry out
of `kernelbot-data` (other people's code, licensed only as far as GPU MODE can grant); the training clause matters only
if we ever train a model on their problems or entries.

**Participants' own repositories** (owner, December 10: "In the hackathons, users have put their code in github repos
that use fully free licenses, we need to look for those actually", then "we can use them anyway as inspiration and
reference"). Every entry starts with the line `#!POPCORN leaderboard <name>`, so a GitHub code search for that line
finds them: 119 repositories over 40 leaderboards that day, each one's license read with `gh api repos/<name>`. The
rule: any of them is reading for ideas, cited where a design follows it; code is adapted only from a repository with
a free license, with its copyright line, from a pinned commit; a copy of someone else's entry inside a third
repository carries its author's terms, not the repository's. The ones that matter to the board:

| Problem | Free license (may be a competitor version or adapted) | No license (reference only) |
|---|---|---|
| NVFP4 GEMV, GEMM, dual and grouped GEMM | `cfregly/ai-performance-engineering` (Apache-2.0; labs of all four and a `tcgen05` and NVFP4 guide; its GEMV is `torch._scaled_mm` with caches by input, so not a fair row), `arseniivanov/nvidia_nvfp4_fp8_competition` (MIT; grouped GEMM in CuTe DSL, third on dual GEMM), `cybernetic-physics/ttt_discover` (MIT; grouped GEMM), `mit-han-lab/KernelWiki` (MIT; pages on each problem and the write-ups) | `gau-nernst/gpu-mode-kernels` (first or second on all four; 27 GEMV versions), `jIab-b/mlsys` and `jIab-b/nvfp4_gemv-kernel` (GEMV in PTX), `tomasruizt/flashinfer-competition-codebase`; write-ups by Simon Veitner (two posts), Amandeep Singh ("Twelve Attempts at an FP4 Kernel") and Yue Zhang |
| Cholesky, QR | `ravi03071991/cholesky-gpu-mode` (MIT; fifth on 776 at 265.2 us, every submission, `ARCHITECTURE.md`, `experiments.md`) | `binga/gpumode_cholesky` (85 files), `johnzfitch/qr-contest`, `gau-nernst/gpu-mode-kernels` (QR) |
| PMPP (vector add, prefix sum, histogram, grayscale, vector sum, conv2d, sort, matmul) | `andrewhinh/gpu-mode` (MIT; all eight), `Utkarsh736/Cuda` (MIT), `holtwood-arena/gpumode-vectorsum` (MIT) | `cperkinscperkins/crisp` (sort, matmul, conv2d; a Lisp for kernels), `AryenP/gpu-mode-kernels` |
| AMD MI355X (for when the card arrives) | `RadeonFlow/RadeonFlow_Kernels` (MIT; the 2025 winners: fp8 mm, MoE, MLA), `THINNGO2511/AMD-GPU-MODE` (MIT; about 96 files for each of the three 2026 problems; its two NVFP4 files are copies of gau.nernst's and so not MIT), `ihamzazam/amd-mi355x-kernels` (MIT) | `shlokgpu/100-days-cuda`, `Snektron/gpumode-amd-fp8-mm`, `arseniivanov/amd_mxfp4_gemm` (Triton) |
| TriMul, Helion | `arseniivanov/trimul` (MIT), `apexin-ai/Apex-Tune-results` (Apache-2.0), `InServiceOfX/InServiceOfX` (MIT; gated delta net) | `DESU-CLUB/helion-hackathon`, `kitrakrev/helion_optimizations` |

No freely licensed NVFP4 GEMV kernel on the matrix unit was found: the fast ones are unlicensed, and all target the
B200's `tcgen05`, which none of our cards has. Lane D got the Cholesky repository as a source for D3 and as a
candidate competitor version; Lane C got the GEMV references. The search's files are in the session scratch, not
kept: rerun the code search to refresh the list.

The licensed libraries can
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

**Frozen at 17:22, as handed in at 17:35; not done by its own line.** The lane is one branch, `lane-d1/1210` at
`e0644be`, holding D1, D2 and D3 (`krn.la.cholesky` at `c21db07`: a row a thread in registers up to 64 rows,
right-looking panels of 64 with a tile `@` trailing update above). At that head its two agents ran the Mac alone
(`test_cholesky.py` 29 of 29 on the GPU and the CPU place, the property, the four product files 24 of 24); nothing ran
on thor or the GH200 at the final code. What its done line still lacks: LA1 has one correct krn row of 15 on the GH200
(4096 x 32 at 144 us; 1024 x 64 passed kbench's 10 s first-call bound, 13 sizes have no row) and no row of any
language on thor; krn's planted search ran on the Mac alone (1,000 recipes, 0 failures at `f59bc98`); the batch of
2^32 + 5,000 was not run at the final code on any device (the review reproduced the wrap on thor at `f59bc98`, and
the index is 64-bit since `95420b5`); above 64 rows no held call replays, since a call launches each kernel once a
panel with more argument lists than a kernel keeps. Found by its search in passing: CuPy returned a zero pivot
without an error on 5 planted inputs on thor and 7 on the GH200. D4 was not started. The branch waits for a review of
D3 before any train.

### Lane E: the AMD card {#lane-amd}

Added at 16:10 on the day (owner, 2026-12-10: "We should also try to start integrating the AMD and intel GPUs,
probably each needs its own agent to look into that and specialize krn for them"), so the ROCm and Intel environments
for loki leave the Later list. The card is loki's Radeon AI PRO R9700 (Navi 48, RDNA 4, PCI 1002:7551, 32 GB, driver
`amdgpu` on kernel 7.0, `/dev/kfd` open to the `render` group). Read at 15:50: no ROCm user space is installed
(`libamdhip64`, `libamd_comgr` and `libhsa-runtime64` do not load); Ubuntu 26.04's archive carries ROCm 7.1 (ten
packages behind `libamdhip64-dev libamd-comgr-dev rocminfo`), which is the owner's root step; the `krn` environment's
llvmlite 0.50 (LLVM 22.1) has the target `amdgcn-amd-amdhsa`; krn's `amd` extra (`hip-python`, `amdsmi`) is declared
but not installed on Linux; `AMD` in `facts/targets.py` knows `gfx942` and `gfx950` only.

- **E1.** The look: the stack that runs the card without root beyond the package install, the binding by a stated
  rule (hip-python against ctypes on the runtime and COMGR), the compile path with no C (krn's LLVM IR for
  `amdgcn-amd-amdhsa` to the code object the runtime loads), the kernel's ABI, and the card's facts row.
- **E2.** The proof of the route outside krn: llvmlite prints a vector add, a block sum with shared memory and a
  barrier, and an atomic; each loads, launches and equals NumPy bit for bit on the card.
- **E3.** krn on the card: the `AMD` level, the `amdgpu` dialect of the shared printer as a table of legal operations
  and intrinsics, a backend, discovery, memory and launch through the public API.

**Done when** a vector add and one tiled kernel written as ordinary `@kernel` code run on the R9700 through krn's own
pipeline and match NumPy, and the integration suite on the card is counted by cause (passes, refused by name, fails).

**Handed in at 17:40 by its done line for three nodes; unreviewed, on no train yet.** `lane-e/1210` at `f67fc5ce`
(five commits: the two shared seams, the gfx1201 level and the AMDGPU dialect, the HIP backend, stream and event
teardown). `krn.devices()` on loki lists the R9700 as a `HIPDevice`; kernels compile through llvmlite, link through
ROCm's COMGR and launch through the HIP runtime, both reached by ctypes with declared argument types: no hip-python,
no amdsmi, no C. Examples 100 (saxpy, a checksum, a vector add) and 420 (a block sum with shared memory and barriers,
the tiled kernels) match NumPy on the card. The trunk on the card, by node: the call 12 passed and 1 refused by name,
memory 73 and 13, maps 68 and 67; no fault and no wrong answer. The 81 refusals are 74 math functions whose core
lists no AMD family (`exp2` 36, `fma` 9, `erfc` 8, `log2` 6, `erf` 6, `pow` 5, `floor` 2, `trunc` 2) and 7 kernels
that can raise. Not run: nodes 1.2 to 2, any math table, the matrix unit, any timing. Left for its next piece:

- **A shared defect it found and did not change:** `_internals/nvvm/record.py` defines `_krn_report` with its record
  as a flat `ptr` while the AMD call site passes `ptr addrspace(5)`; LLVM's verifier accepts it and the card faults
  (HIP error 700), which breaks every later call of the process. Two lines through `dialect.stack_pointer`, with the
  other routes' text unchanged by its own comparison; with it kernels that can raise run on the card.
- **Precise math:** ROCm's device library (ocml) is not linked, so `exp`, `log` and their family are refused; either
  link ROCm's device bitcode or print LLVM's own intrinsics.
- **The `amd` extra** can drop hip-python and amdsmi (and their stubs): the backend needs llvmlite and ROCm's HIP
  runtime and COMGR. `runtime/api.py:691` still says AMD waits for hip-python or FlyDSL.

### Lane F: the Intel card {#lane-intel}

The same day and the same words of the owner; #intel-gpu was deferred on 2026-11-06 for the UHD 770 on silo and is
taken up on loki's Arc Pro B70 (Battlemage G31, Xe2, PCI 8086:e223, driver `xe`). Read at 15:50: the Level Zero
loader, Intel's compute runtime and its OpenCL ICD are installed and load from the `krn` environment through ctypes,
and the environment's LLVM has the targets `spirv64-unknown-unknown` and `spirv64-intel-unknown`, so the route of
`route.md` (SPIR-V written through llvmlite, loaded by Level Zero) needs no new package and no root to start. `Intel`
in `facts/targets.py` knows `xe_lp` only.

- **F1.** The look: what the driver reports for the card through Level Zero, the SPIR-V it takes and whether LLVM's
  own SPIR-V backend emits it from krn's kind of IR, memory and launch, the binding by a stated rule (ctypes against
  dpctl; pyzes for live readings), and the card's facts row, its matrix unit included.
- **F2.** The proof of the route outside krn, with no OpenCL C: the same three kernels as E2, built and launched by
  Level Zero on the card, equal to NumPy bit for bit.
- **F3.** krn on the card: the `Intel` level, the `spirv` dialect of the shared printer, a backend, discovery, memory
  and launch through the public API.

**Done when** the same two kernels run on the B70 through krn's own pipeline and match NumPy, and the integration
suite on the card is counted by cause.

Both lanes share one rule for the printer: a change outside a vendor's own files is a small commit of its own
(`shared:`), proven to leave the text of the NVIDIA, Apple and CPU routes as it was, written down before it is built
so the other lane does not build it twice. Neither lane times today, installs anything or runs as root; both stay off
loki while the runner's marker is there, since the RTX 3090 beside them is timed.

### The goal set at 16:00 {#lanes-goal}

The owner, 2026-12-10 at 16:00: "nvfp4 native operations work. Krn GH200 support fully optimized." What each half is
held to here, so that "done" is read from a card and not from a hand-in:

- **NVFP4's native operations work** when, on the RTX 5080 (sm_121a's GB10 is out today and is said so wherever it
  was not run): the matrix-vector product of B1 is correct on its three shapes and within its bar (Lane C's C4, met
  at 16:05: 79.95, 167.42 and 42.70 us against 86.0, 172.1 and 43.1); the matmul family's NVFP4 cells run through
  `kind::mxf4nvf4` and are correct at every size (C5a: on the base `native.krn.sm_120a` lists the three MX types and
  not NVFP4, so those cells decode); encoding to and decoding from the block-scaled types pass on the card (C5b: the
  base's e8m0 encode test fails on sm_120a); and all of it is on `main` after review and the gate.
  **Corrected at 17:20, after Lane C's probe and the owner's "be critical".** The first writing of this line left the
  tensor level as the part that "may outlast the day". That was wrong: it is what the sentence means. Lane C's probe
  on sm_120a (`handins/c-c5.md`): `a @ b` of two device tensors raises `TypeError` for every type on every device;
  `krn.lib.matmul` of two tensors of e2m1 codes widens them to f16 and multiplies them unscaled through cuBLASLt;
  no host product takes block scales. So the half is done when, from an f32 tensor, `quantize_nvfp4`, a host
  product of the scaled operands (`krn.lib.matmul`, and `@` as the same call) and `dequantize_nvfp4` run end to end
  on the RTX 5080 through `kind::mxf4nvf4` with `explain_matmul` naming it, are correct against float64 on every
  device (the decoded route elsewhere, named), and the leaderboard's rows call that library function. Packed
  codes with vector loads (the codes cross memory three times today) are a speed step after it, taken only on an
  Nsight reading. That is C5c, Lane C's one piece to the 05:00 train.
  **As it stood at 18:05, from the card.** C5c's steps 1 to 3 are committed on `lane-c/1210` (`fb072d08`,
  `f031fa5e`, `e0e61122`): `Tensor.scaled`, the host product of two scaled operands as one `General` (the decoded
  body on every card, the unit body `.on(NV)` on `kind::mxf4nvf4`), the tensor's `@` as `lib.matmul`, and the matmul
  rows calling `lib.matmul`; 24 tests pass on the RTX 5080, the RTX 4090 (decoded) and the Mac. Unreviewed, on no
  train. What the card then showed is that **the native kernel is correct and slow**: in the General's contest on
  the RTX 5080 the unit takes 3.69 ms at 4,096 cubed in NVFP4 (about 37 TFLOPS) against 1.62 ms for the decoded
  body through cuBLAS in bfloat16, 0.58 against 0.32 ms at mid, and wins only at small (0.012 against 0.10 ms); so
  the General keeps the decoded route at mid and kb. kbench agrees (`results/1637-c-c5-nvfp4.partial.md`, two
  replicates a side): rows that call the instruction directly are 11.2 times the decoded rows on the matrix-vector
  problem at mid, 9.4 times on large k, and the unit's NVFP4 row is 1.36 to 1.59 times its MXFP4 row at one shape.
  Decided: the contest stays and nothing is pinned (the fastest correct route, named by `explain_matmul`), so the
  rows ride a train only through the library; and the unit's throughput is piece **C6**, staffed at 18:06 at xhigh
  (worktree `c6`, `lane-c6/1210`): Nsight's counters and two stand-ins first, then the dense product's constructs
  (staged operands, a tile by shape class) on scaled operands, and packed codes read straight into the
  instruction's registers as B1's kernel does. Lane C adds packed codes and stacks to the operand, and moves B1
  onto the library only if both are committed by 23:30. **This half is not done while the General decodes at the
  board's mid and kb sizes on the card that has the instruction**, or until each such class carries its measured
  cause.
  **Corrected by the owner at 18:17:** "nvfp4 should never been enabled on mac... it should just raise an error, we
  had already decided that emulated types under 8 bits raise error." The 17:20 line above ("the decoded route
  elsewhere, named") and the 18:05 decision to let the General contest a decoded body were the manager's errors
  against that standing decision. What the half is held to from here: **a type under 8 bits (the e2m1 codes of NVFP4
  and MXFP4, the 6-bit MX codes, packed `f4e2m1x2`) runs on the target's own instruction or raises krn's compilation
  error, naming the format, the target, why the hardware lacks it and what to do instead; nothing decodes it, on
  any device.** So the scaled product of such codes has one body, the unit's: on sm_120a it runs the instruction
  at every size (sm_121a by the target table, not run today), and on the Mac's two places, sm_86, sm_89, sm_90a,
  Thor and any CPU place it raises, as do `quantize_nvfp4`, `dequantize_nvfp4`, `Tensor.scaled` over such codes, a
  device tensor of the packed type and the tensor's `@`. MXFP8's 8-bit codes keep their decoded body and its
  contest. The board lists NVFP4 and MXFP4 rows for sm_120a and sm_121a only. Lane C changed course at 18:20:
  first an audit (`handins/c-emulated.md`, due 19:15) of what the train's tree `990e80d0` and its own branch let
  run on a target without the instruction, and of what the base already emulated before today; then the fix. The
  merge of `int/1210` into `main` is held until that audit is answered and fixed. With one body, C6's kernel is the
  whole of the speed: the half is done when the path from an f32 tensor through `quantize_nvfp4`, the product and
  `dequantize_nvfp4` is correct against float64 on the RTX 5080 on the instruction at every size of the board,
  raises by name everywhere else, the rows call the library, and the unit's rate at each shape class is either
  past bfloat16 through cuBLAS on the same operands (a yardstick, never a route) or carries its measured cause.
- **The GH200 is fully optimized** when the GPU line of `tests/hardware/board_share.py` holds every cell, or each cell
  left carries its measured cause and the construct it waits for, and no cell of the gate's panel is slower on the
  GH200 at any train. Read again from the lake at 16:20 (G0), the line holds 1,433 of 1,626 cells within the 1.43
  band (88.1%), 193 lost, and krn is the fastest with no band in 1,171 (72.0%); the 175 of December 9 was the
  family table's sum, 18 cells short. By the tree ([#board-tree](05-profiling/board-campaigns.md#board-tree)) 79
  of the 193 are the call's floor, which is Lane B's work measured on this card, and 114 are device work. That is
  Lane G.

### Lane G: the GH200 {#lane-gh200}

Started at 16:15 for the goal above. The lost cells are worked by cause, the largest family first, each cause
measured before it is stated; Miyabi is reached through `debug-g` and `debug-mig` alone, by one agent (g-runner).

- **G0.** The list: every lost GPU cell with krn's time, the leader's and the ratio, by family, by example, and
  whether the loss grows with size; the same count without the 1.43 band; what Lanes B, C and D may already reach.
- **G1.** Pipelines and attention (64 cells: M1_async_copy_pipeline 21, the flash decode 13, the flash prefill 11,
  the projected prefill 19). M1's measured cause is the scalar guarded loads of a cyclically distributed tile, so
  G1a is a tile's distribution as data (item 2 of #il-generality), G1b the asynchronous copy and its ring (item 1),
  G1c attention, where sm_90a's warpgroup product has no printer yet.
- **G2.** Windows (node 1.5; 36 cells, 22 of them device work), staffed at 16:30 once G0 showed where the work is:
  pooling loses by a constant 3.5 to 4.9 times at every size, so G2a is pooling's cause, measured first; G2b the
  six cells with no correct krn row and the convolutions.
- **G3 to G5.** The device work of the normalized rows (15 cells: the L1 and L2 norms at 10⁴ alone, softmax, N3),
  of the scans across blocks (10, item 5) and of the products (5: 2:4 sparse, small k), staffed as agents come free.
  The 79 floor-bound cells are node 0.1 and are not Lane G's to diagnose: Lane B lowers krn's call and Lane A
  reads whether the leaders' 1.7 to 2.1 us calls wait for the device.
- **G6.** After each train the probes of the open nodes are timed again on the GH200, and a family is run only when
  its probe closes. No pass over every lost folder and no whole device suite: the owner at 16:25, "we dont need to
  be running everything to find out the issues, try mapping out the leaderboard like a tree of priorities from more
  general problems into more specific ones. For examples, we dont want to be checking airy and bessel right now."
  The tree, its probes and how a gate follows it are
  [board-campaigns.md#board-tree](05-profiling/board-campaigns.md#board-tree); the day's trunk of 36 integration
  files is the gate's device run on every card, with the files a train's diff reaches.

**Done when** the goal's second half above holds.

**As re-planned at 17:30** (the causes, measured or read, a node a line, are in
[board-campaigns.md#board-tree](05-profiling/board-campaigns.md#board-tree)):

- **Whole-card time is the constraint.** `debug-g` jobs queued at 17:16 carried estimated starts of 22:02 to 22:09
  (the pool at 40 of 48), while `ai-interact-g` stood at 12 of 1,023 nodes. The brief allows the debug queues only,
  and the manager put the interactive line to the owner at 17:36. Until an answer, a cell is judged as a pair in one
  job on one quarter slice: krn's row and the leader's row, the ratio read inside the job.
- **G1, pipelines:** M1's register runs are built (`lane-g1`: `66c15f24`, `5cf159b5`, `776ecaca`) and wait for
  their GH200 numbers; the asynchronous copy is dropped, measured not to bound M1.
- **G1c is not `wgmma` tonight.** The prefills' 7.7 to 249 times are the fused kernel's tiling, so g-pipe writes the
  blocked flash prefill with `mma.sync` and the existing stage (29 cells), and the warpgroup product's design waits
  for what that leaves.
- **G3 is the decode** (13 cells), given at 17:28 to the agent that wrote `krn.la.cholesky`'s kernels, in worktree
  `g3` on `lane-g3/1210` from `990e80d0`: a warp a key chunk, the merge as a fold. It and g-pipe share
  `lib/attention.py` by function.
- **G2:** pooling's three constructs are measured; window ints keyed by value and the 32-bit item division are
  built and go to review as two commits, each with a comparison of every test kernel's text on six targets, since
  both change passes every kernel goes through.
- **G4, staffed at 17:39 with the slot Lane E's hand-in freed:** 25 cells of nodes 1.2, 1.2.1 and 1.3 in worktree
  `g4` on `lane-g4/1210` (the L1 and L2 norms at batch 10,000, N3, the large softmax in half types, the group norm,
  GM_02 and the block hand-off at 10⁵ and 10⁶, the cumsum family). Its three leads, none yet a cause: the 64-bit
  item division g-win measured, the scans' flat 35 us that points at the call, and a size-class boundary for the
  norms that lose at one size only.
- **G5, staffed at 17:41:** the nine product and hash cells (2:4 sparse at 10⁴, the f64 product, small k, the
  diagonal, a matrix by a scalar, crc32), in worktree `g5` on `lane-g5/1210`
  ([the decisions](#together-decisions)).
- **Without an agent of their own:** the nine convolution cells, which are g-win's after pooling, and three softmax
  and log-softmax cells at 1,000 by 1,000, which read as the call's cost and go to Lane B with the floor.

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

The owner gave the word on December 10 ("the owner authorized committing everything now, locally, no push"), and the
base landed at 13:12 JST, nothing pushed:

| Repository | Commit | Holds |
|---|---|---|
| `krn/krn.py`, `main` | `99bf478` | the tree of November 30 to December 10 as it stood (1,784 files); `krn-fast` green |
| `krn/krn.py`, `main` | `9c5dd30`, **the base** | the 128 diffs of `stack.txt` applied by `stack.sh` (288 files, 19 with an offset, none refused); `stack.txt` keeps its comments; the two tests of `test_general_dispatch.py` return what `General`'s bound admits; `krn-fast` green |
| the workspace, `main` | `a40813392` | 1,071 files, with eleven submodules committed first (mainboard `349aacf`, patos `74a1c10`, dotfiles `f186fe3`, llm `81da5ad`, llm-head `bcd005d` and six small ones) |

Kept out of git: the root `scratchpad/` (3.5 GB, now in `.gitignore`), the PhD thesis PDF (91 MB, ignored by path),
and the data, which went to the lake and left the tree (`_cee_stepbench/inputs`, 397 MB, and
`research/backend-study/results`: 949 files, 13 of them new to the lake). The scan found no secret. One Parquet file
(`research/thoughtlens/data/videoufo_brief.parquet`) stays untracked where it is.

The 26 diffs outside the stack stay files in `tests/hardware/`, and each is named under the lane whose files it
touches. Each implementer works in a worktree `krn/lanes-1210/<dir>` (beside `krn/krn.py`, inside the workspace so
`mb run` reaches it) on its own branch from the base: `a` (`lane-a/1210`), `a-sol` (`lane-a-sol/1210`), `b`
(`lane-b/1210`), `c` (`lane-c/1210`), `c3` (`lane-c3/1210`, the manager's piece), `d1` (`lane-d1/1210`) and `d2`
(`lane-d2/1210`). Agents commit on their own branch only; they do not touch `main` or `int/1210`, push, or edit a file
the table below gives another owner. The commit hook runs `krn-fast` on the main checkout, not on a worktree, so a
lane checks its own files before a commit and the manager runs the whole gate on `int/1210` at each train.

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

Rechecked at 13:08 to 13:15 by the day's manager, and what changed. pedro-cvlab: both cards answer and are idle (up
10 minutes), so the RTX 4090 keeps Lane B's lines as written and the A/A. loki: its mirror is in place but no
environment prefix exists; the runner's first jobs build `krn` and `bench` there, and its RTX 3090 becomes Lane B's
own card, so B and C no longer share pedro-cvlab's lock. Lane B's lines for the RTX 3090 are the RTX 4090's scaled by
R, the two hosts' base times of `each cos` at 1,000 values (the floor is the host's, and loki's CPU is a Threadripper
3960X): `each cos` at most 3.0 R µs and at most 1.27 times torch's on the same card, held softmax, layer norm, sum and
cumsum at most 5 R µs. thor and loki run no `pueued` since their reboots; the runner starts it. gold (96% busy, two
processes of another user) and purple (three cards busy) are out, crimson, macmini and silo do not answer. gold's
stale jobs 549, 550 and 551 are cancelled; 548, the same survey's other job, was not named and stays queued on its
paused pueue. Miyabi's `krn-product-family` has no PBS job, live or in nine days of history; Mainboard still lists the
record as submitting and cannot cancel it (its ISSUES.md, December 6). Miyabi: `debug-g` 42 of 48, `debug-mig` 43 of
48, `ai-interact-g` 8 of 1,023.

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

Eight agents and the manager (owner, 2026-12-10), started between 13:20 and 13:30 JST:

| Agent | Model | Piece | Worktree and files |
|---|---|---|---|
| fair-harness | Opus | A1, A2, A3, A5 | `a`: `tests/bench/harness/`, `tests/bench/conftest.py` |
| fair-sol | Sonnet | A4, then the planted-cheat test on top of A1 and A2 | `a-sol`: `src/krn/hw/peaks.py`, `src/krn/facts/peaks.py`, `src/krn/profile/bench/`, a new `kbench/light.py` |
| call | Opus | `contest-in-turn.diff`, B1, B2, B3 as a stretch | `b`: Lane B's files |
| nvfp4 | Opus | C1, C2, then C4 once C3 lands | `c`: the `consumer-mx.diff` files, `tests/bench/B1_nvfp4_gemv/`, `tests/integration/test_block_scaled_products.py`, example 640, the schedule's new module |
| the manager | | C3: the block-scaled matrix instruction made general in its scale vector size and scale type | `c3`: `frontend/block_scaling.py`, the IL's matrix files, `lang/nv/instructions.py` |
| chol-folder | Opus | D1: the folder, the property check and the search, then the competitor versions | `d1`: `tests/bench/LA1_cholesky/`, `tests/integration/test_cholesky.py`, `tests/properties/test_cholesky.py` |
| chol-kernel | Opus | D2 (its question first), D3, D4 as a stretch | `d2`: `src/krn/la/factor/`, the `cholesky` export, example 627 |
| runner | Sonnet | the only agent that times on a host; builds loki's environments; ingests and evicts evidence | writes no source: `evidence/bench/lanes-1210/<lane>/`, `tests/hardware/lanes-1210/*.diff` |
| reviewer | Sonnet | a fresh one a hand-in: reruns the evidence from scratch and asks whether the change computes the answer on every call | read-only |
| amd | Opus | E1, E2, E3 (from 16:10) | `e` on `lane-e/1210`, from `int/1210` at `44dcb20c`: the `AMD` class of `facts/targets.py`, the `amdgpu` dialect, a new backend and its `krn.lang.amd` and `krn.hw` readers |
| intel | Opus | F1, F2, F3 (from 16:10) | `f` on `lane-f/1210`, from the same commit: the `Intel` class, the `spirv` dialect, a new backend and its `krn.lang.intel` and `krn.hw` readers |
| g-runner | Sonnet | G0, G6 and every Lane G run on Miyabi (from 16:15) | no source; `debug-g` and `debug-mig` only, at most four jobs |
| g-pipe | Opus | G1 (from 16:20) | `g1` on `lane-g1/1210`, from the same commit: `_internals/il/passes/tiles.py` and what reads a tile's distribution, then the asynchronous copy |
| g-win | Opus | G2 (from 16:30) | `g2` on `lane-g2/1210`, from the same commit: the window kernels of pooling and convolution |

The two agents of Lanes E and F are beyond the eight of the brief: the owner asked for one each at 15:50, and with
the reviews running the count is ten for a while. Lane G's three, started for the goal of 16:00, make it twelve at
16:30 with one review running; the count falls as Lane A and Lane D hand in, and no agent is added past that.

The Miyabi record of the day: the first runner opened a held line on `ai-interact-g` at 14:30 (PBS 4454248, ending
18:26) as this page's device table planned, although the owner's brief for the day reads "Use debug-g or debug-mig
only". Found at 16:00; the line is not renewed, nothing new is queued on it, the owner was told at 16:20, and every
job since goes to the two debug queues.

Lane D's two agents build to one contract: `la.cholesky(a)` takes (n, n) or (batch, n, n), float32 everywhere and
float64 where the device has it, reads the lower triangle, returns the lower factor with a zero strict upper triangle
and a positive diagonal, leaves its input alone, and gives NaN from a failing pivot on. A lane runs correctness on
its own card; timing goes to the runner as a request file and comes back as an answer file; while the runner times,
a marker on the host (`/tmp/krn-1210-timing`) keeps the lanes off that card. A lane's brief forbids detached loops
and `nohup`: every repeated run is a bounded foreground command. After an agent returns, the manager checks `ps` for
orphans before the next timing.

### Trains {#together-trains}

The day started at 13:20, so the trains leave at about 18:00 and 23:00 JST and a last one before 06:00 on Friday.
For each the manager merges every reviewed commit onto `int/1210` with `git merge --no-ff --no-commit`, runs the five
checks of `krn-fast` inside the `int` worktree (the hook's own run checks the main checkout, see below), then commits;
writes `int/1210` against the base as one diff; and asks the runner for the gate: the device suite of the combined
tree on every card that answers, then the A/B panel of `tests/hardware/ab/`, the base against the train's head, on the
RTX 5080, the RTX 4090, loki's RTX 3090, Thor, the GH200 and the M4 Pro (in one of its quiet windows). BEST decides; a
change that slows a cell goes back to its lane with the cell. Rows go to `evidence/bench/lanes-1210/`, ingested and
evicted after each train, and each train's cells closed and left, by cause, are written below and in
[board-campaigns.md](05-profiling/board-campaigns.md). After the last train and its review `int/1210` merges into
`main`, locally, with no push.

What rides which train is decided by the reviews, not by the plan. As of 15:40: the 18:00 train carries Lane C's MX
products and GEMV folder (C1, C2 and the follow-ups of their reviews), the manager's C3 and its review fixes, and Lane
B's held calls at `57ea063` if its review and its A/B on the M4 Pro pass. D2 moved to 23:00 with D3 and D1 (its
review passed with fixes: the `@held` on `krn.la.cholesky` never replays, and a launch of more than 2^32 matrices
wraps its index), beside Lane A after its A/A, Lane B's CCCL and cuDNN launches, and C4 if its rows reach the bar.

**The 18:00 train, as merged at 16:40.** `int/1210` at `990e80d0`, two merges on `44dcb20c`, each after the five
checks in the `int` worktree:

- `a97488d1`: Lane C's C1, C2 and C3 (lane-c at `20cb7fa9`, lane-c3 at `f0524413`, `ecf09ac5`'s paragraph). Reviews
  `c-c1`, `c-c2`, `c3` (pass with fixes) and `c-fixes` (the three fixes pass, none required).
- `990e80d0`: C4 (lane-c at `d4760fa8`), the physical NVFP4 instruction call and B1's GEMV through it. Review `c-c4`:
  pass with fixes, none blocking; its F1 rode as the manager's line, F2 to F5 follow on the lane's branch.
- Not on it: Lane B. Its review (`b-b1`, pass with fixes) found a regression of the lane on free-threaded Python
  (`current_settings()` raising `IndexError` under a concurrent `configure`), the replay bug of the base named under
  "Found on the way", which the lane's paths hit, and a test that never reaches a replay. It rides the 23:00 train
  with the fixes.
- The gate (`requests/00-t1800-gate.md`): by the tree, the trunk of 36 integration files plus the 27 the diff
  reaches on each card, then the A/B panel on six devices; the GH200's part on a debug queue. Its result closes this
  record.

**The 18:00 train's gate, final at 19:19, and the merge into main at 19:22** (`results/00-t1800-gate.md`). The
base `9c5dd30` against `990e80d0`, 63 files (the trunk's 36 and the 27 the diff reaches), 873 tests a device:

- Correctness: RTX 5080, RTX 4090, Thor and a GH200 quarter (four `debug-mig` jobs) 852 passed, 0 failed, 21
  skipped each; the M4 Pro's two places 824 passed, 0 failed, 51 skipped of 875; the RTX 3090 one failure that is
  the base's too (`test_tensor_core_shapes`, the e4m3 by e5m2 pairing names no instruction on sm_86; it fails the
  same way on `9c5dd30`, so it is not the train's, and nobody owns it yet). B1's nine krn rows on the RTX 5080
  read `correct` on the instruction, and the 36 native MX rows of the matmul family read `correct` there.
- The device code is identical on every device for every probe whose time moved, and the A/B of 24 probes (five
  recorded rounds, fresh processes, sides alternating) flags no cell in the fit of the five cards. With the Mac in
  the fit three cells are flagged, a different one at 5 and at 15 rounds (Thor's softmax 1,024 by 1,024 -2.5%,
  Thor's layer norm 4,096 by 4,096 -2.0%, the Mac's matmul plan 256); each has the same device code on both
  sides, Thor's same tree against itself reads 0.980 and 1.001 on the two, and the Mac's cell is four slow
  processes of fifteen on one side (p = 0.10). By the rule of 17:24 they are closed without more rounds.
- Kept: all of it. Sent back: nothing by the gate. Added after the owner's rule of 18:17: the train's own fix
  `f0df188a` (above). `main` is `c8fa6051`, a merge after the five checks on the merged tree. Not pushed.
- Cells: a train closes no board cell, since only a BEST campaign decides one and none ran today. What exists
  now that did not: NVFP4's instruction called from a kernel and B1's matrix-vector product through it (one
  session at kb: 30.7, 150.4 and 15.8 us; 748, 760 and 660 GB/s), and the MX rows with byte counts of their own
  route. Left, by cause: the library's NVFP4 path and the scaled tile (C5, on Lane C's branch, not on this train);
  the unit's NVFP4 rate at 1.36 to 1.59 of its MXFP4 row (C6); the nine paths that run a float under 8 bits off
  the instruction, all on main before today (Lane C's branch closes them); the GH200's 193 lost cells, which this
  train's files do not reach.
- Not run by this gate: the leaves' files (the tree rule), gold, and a whole GH200 (its part ran on a quarter).
  On the Mac two of the runner's own sessions overlapped from 18:33 to 18:45 and their rows were set aside; c-unit
  ran a commit hook and a compile inside the Mac's window at 19:01 and 19:06, which overlapped an unread warm
  round and three call-time rounds of Lane B's request 1717 (`results/1908-c6-mac-incident.md`).

### Found on the way {#together-found}

What the lanes found outside their own files, each measured by the lane named and none fixed today unless it says so.

- **The block-scaled op was one form.** The IL's block-scaled product took `scale_vec::1X` and `ue8m0` only (the
  spelling, a run of 32 in the pass, one scale byte a register, the printer's container shift). C3 made the target
  answer with a `ScaledMatrix` for (pair of types, scale type, run of k), and the RTX 5080 now multiplies e2m1 codes
  with an e4m3 scale for each 16 of k in `kind::mxf4nvf4 ... scale_vec::4X ... ue4m3`, bit-equal to the float64
  product. The unit reads an e4m3 scale's magnitude: a scale byte with its sign set gives the product of magnitudes
  (C3's probe, RTX 5080).
- **The block-scaled `mma.sync` sums toward zero** on the RTX 5080, inside an instruction and into its accumulator
  (Lane C: 256 rows over k = 2^20 in MXFP8 were 0.26 off with one f32 accumulator, 0.002 with partial sums of four
  instructions). Today the bench kernel adds the partial sums; the general place is the matrix pass, which could
  promote the accumulator every few steps on a unit that truncates.
- **A reduced vector that a broadcast consumes leaves the registers.** A 32 x 32 tile carried through a loop stays in
  registers, but each vector a step derives from it is kept as a table every lane holds and read at a lane-dependent
  index, which LLVM cannot promote: 480 bytes of stack a thread and 152 local loads and stores a step on sm_110a
  (Lane D, kept IL and SASS). The fix is in the tiles pass (keep the vector in its replicated register form, or
  convert with shuffles); `tests/hardware/held-registers.diff` is about a different limit.
- **Capture.** A tuple-unpacked module constant (`MX_BLOCK, NV_BLOCK = 32, 16`) reads as an undefined name, because
  `compiler/source.py:_assigned` binds only plain names (Lane C). A register sequence over `range(n)` with `n` an int
  argument is refused where a tile extent would key it: `compile_sequence` should raise `needs_constant` (Lane D). The
  shared-memory race check tracks a buffer by name, so two disjoint regions of one `shared_array`, or a double buffer
  chosen by `k % 2`, cost a second barrier a step (Lane D).
- **Target table.** Plain `kind::f8f6f4` assembles for sm_100a, sm_103a and sm_110a, which the table does not list,
  and sm_121a assembles the fp4 and fp6 conversions its row lacks; both want a correctness run before the row changes
  (Lane C, compile only; gold was out).
- **A base failure on the RTX 5080.** `test_every_float32_value_encodes_as_ml_dtypes_after_saturation_on_every_device`
  fails at `9c5dd30` on sm_120a for e8m0: 9 values encode to 2^-127 where ml_dtypes gives 2^-126 (seen while checking
  C3, reproduced in the base copy).
- **Work counts.** A convolution's `[work]` is the direct count, and a library route that does fewer multiplications
  (Winograd, FFT) can beat the compute bound honestly: `L1_055` on the M4 Pro read 1.08 of the f32 peak. Rule from
  today: the memory share always decides `impossible`; the compute share decides only where the folder's count is a
  lower bound for every correct algorithm, and a folder whose fastest route may do less says so in `[work]`.
  `GM_03_histogram`'s bytes counted the bins once an element and are corrected in Lane A's branch.
- **Hosts.** A plain ssh run reads the host's `~/.mb-jobs` mirror, which is stale until a sync (thor's was a December 8
  tree and listed no GPU); every lane runs a copy of its own worktree instead. `pueued` was down on loki and thor.
- **A base failure on the M4 Pro.** `GM_02_prefix_sum` in mxfp8 on apple_m4 returns the decoded inputs unscanned at
  `small` and `mid` (max error 488 and 1.03e6), on the base as on Lane A's branch (seen in Lane A's functional
  session); the row is `failed`, as it should be, and the scan's owner has it next.
- **A staged load through shared memory is not expressible.** A thread that stores the rows of its matrix into one
  shared tile in a loop is refused by the race check, which tracks a buffer by its name (Lane D, the third finding
  about that check beside the two above).
- **The physical matrix instructions were never callable.** Capture refuses a register tuple, so none of the four
  `krn.lang.nv.mma_sync_*` functions could be called from a kernel on the base. Lane C builds the tuple parameters and
  results (one `Part` node for the n-th result of a call) for the NVFP4 instruction; a function without a test of its
  own keeps a refusal by name.
- **No device tensor is packed.** `krn.tensor(x, dtype=T.f4e2m1x2)` holds one code a byte and a packed parameter
  packs a host array at every launch, so two codes a byte cannot reach a kernel as a tensor; the printer loads one
  code at a time from a sub-byte pointer; the scaled path stages every step of k between two barriers and has no
  ring. These three are what the general `@` of NVFP4 operands needs (with the GEMM on the Later list).
- **krn's f32 product reaches 28 to 42% of the FP32 FMA peak** on the RTX 3090, 4090, 5080 and Thor (Lane A's measured
  loops), and its f16 and bf16 loop 9% of Thor's tensor entry, which is derived from the datasheet's `tcgen05` rate
  and unmeasured. A GeForce tensor core runs f16 at the bf16 rate when it accumulates in f32, so the table's f16
  entries were twice too high for `mma.sync` code and are corrected.
- **`GM_03_histogram`.** Its `[work]` bytes counted bin updates that never reach DRAM (the one row of 5,056 above
  1.05 on the RTX 4090's board 7), and krn's version fails the check over several input sets on the M4 Pro, which
  reads like counts kept across calls (with Lane A).
- **Old tree copies carried the rules gate's records.** Each stacked copy of the tree in an earlier session's scratch
  folder held a 661 MiB copy of `krn/krn.py/.mb/refactor`: `stack.sh`'s copy should leave `.mb` and the caches out.
- **`kind::mxf4` runs and is not listed.** The third block-scaled form of PTX,
  `m16n8k64 ... kind::mxf4 ... scale_vec::2X ... ue8m0` (MXFP4 with two e8m0 an instruction), is one line of the
  target table since the C3 fixes (a product takes the deepest form for its scale type and run that divides its k).
  A mutant table with it ran exact on the RTX 5080 at 32, 64 and 96 of k a step. It is not added: it moves every
  MXFP4 product at 64 of k onto the rows that pack one code at a time, so it waits for packed loads and an A/B.
- **A scale's sign.** An e4m3 scale with its sign bit set was read as its magnitude by the RTX 5080's unit, where PTX
  asks the bit to be zero and says nothing more. krn now clears it in the scale register, so `Tile.scaled` means
  `abs(scale)` on every card (one `and` a scale register an instruction, not timed).
- **Capture errors print a tile's type as a dataclass.** About twenty messages end in
  `got TileType(dtype=Dtype(kind=<Kind.FLOAT: ...`: one `__str__` on the compiler's `TileType` fixes all of them and
  changes their texts together.
- **A lane exchange of a float narrower than a byte** failed (a backend compile failure on the base): the exchange
  cast it to an integer of its value bits, not of the byte that holds it. Fixed with the C3 fixes, with a case in
  `test_shuffle_sources.py`.
- **The Mac was never quiet.** Nine agents testing on it kept its load at 20 to 30 and the runner's Mac timings
  waited an hour. A day of lanes needs the Mac's timing windows in the plan from the start (below).
- **A held call's replay views the wrong tensor on the GPUs.** Lane B's review (`reviews/b-b1.md`): a replay keys
  storages and sharing by `id(tensor.allocation)`, and on CUDA and Metal the allocation is one interned value for
  every pool tensor of a device, so after about 68 calls `x.T.mean()`, `x.copy().sum()` and a reduction of another
  call's result return wrong values: 119 of 1,440 checks on the base on the RTX 3090, 4090, 5080 and M4 Pro GPU, none
  on a CPU place. Lane A's harness saw it from the other side: with every input set checked after the timed series,
  15 GPU rows of `L1_095`, `L1_098` and `L1_099` fail on the Mac. On the base, so every board so far timed those
  calls; the fix (a key by storage) is Lane B's for the 23:00 train, with both probes as its evidence.
- **MXFP8 on the M4 Pro GPU: a scan after a decode returns its input.** Lane A's harness, 8 rows (GM_02, L1_033,
  L1_040, L1_097, the flash prefill and four vector problems); GM_02 was probed (the output equals the decoded input,
  unscanned, where the neon place is exact), the other seven classified by kind. Not fixed today: one type on one
  device is a leaf of the tree, and it is named here so a board does not read those rows as times.
- **Two krn versions added into an output they never reset** (`GM_03_histogram`, `A1_atomic_histogram`): call k
  returned k times the counts. Fixed in Lane A (zeroed bins inside the timed call, as the Triton and Helion rows do).
- **Two of krn's tools do not work on a Miyabi node as they stand** (g-runner, `results/1615-g1-m1-base.md`).
  Nsight Compute refuses a MIG slice unless it is given `--clock-control none`, so `krn.profile`'s `counters()`
  raises "Nsight Compute profiled no kernel" there: the helper should pass the flag when the device is a slice and
  say the clocks were not fixed. And the `nvdisasm` of the `nvidia/cu13` wheel in the krn environment crashes on
  the aarch64 node (`--version` exits with signal 11), so `debug.keep={"sass"}` raises "SASS is not available on
  sm_90a" until the module's `nvdisasm` (CUDA 13.4) is first on `PATH`. The second is a vendor tool's bug and gets
  its row in [upstream-bugs.md](upstream-bugs.md) once the wheel's version and a two-line reproduction are in hand.
- **A launcher is compiled once a grid, not once a size class.** Lane D's kernel agent, counted on apple_m4:
  `Device.launcher` keys a launcher by the launch, a `Blocks` grid compares by its block count, and
  `Launcher._base` keys by `repr(self.launch)`, so a kernel launched with eleven grid sizes compiled eleven times
  (a first `krn.la.cholesky` call at n = 513: 11 launchers, 4.3 s). The lane worked around it in its own files
  (one grid a call, the surplus blocks idle); the general fix, a plan keyed only by what compiling reads of the
  launch, is in `runtime/` and is not built today. It costs first calls and the suites' time, not a board cell.
- **A base test fails on sm_86**: `test_tensor_core_shapes`' e4m3 by e5m2 pairing finds no instruction named
  (`('sm_86', 'e4m3', 'e5m2', [])`) on loki's RTX 3090, on the base and on the train alike (the 18:00 gate). The
  3090 was not a suite device before today.
- **The floor on the GH200 is krn's host path.** Of the 79 floor-bound lost cells there, Mojo leads 18 and Julia 3
  at 1.7 to 2.4 us a call, and both launch the whole kernel every call and wait (Lane A read the drivers and rows);
  krn's call reads 5.8 to 6.5 us on the Grace host. One torch cell is not work (a 1 by 1 transpose returned as a
  view of its input, 0.82 us).

### Decided on the day {#together-decisions}

- **The bar of Lane C's GEMV row.** The row is judged on the cold kernel time, the call after the board's flush summed
  over the call's kernels, since the warm steady clock is bound by the 64 MB L2 on the 66 MB and 33 MB problems
  (1.0 to 2.2 TB/s). The denominator is the device's peak as Lane A defines speed of light, the larger of the table
  and the measurement: 960.1 GB/s on the RTX 5080 (measured copy 818.2). 80% is 768.1 GB/s: at most 86.0, 172.1 and
  43.1 us on 7168 x 16384 x 1, 4096 x 7168 x 8 and 7168 x 2048 x 4. The libraries, cold: torch 79.2 us, QuACK 85.3
  and nvmath 99.1 on the first; nvmath 171.8, QuACK 176.3 and torch 191.4 on the second; QuACK 42.5, nvmath 47.3 and
  torch 50.0 on the third (the runner, single sessions that set the bar and decide no cell).
- **`impossible`.** The memory share always decides; the compute share decides only where a folder's operation count
  is a lower bound for every correct algorithm (`[work] direct` marks the folders where it is not).
- **Cholesky on a device that flushes subnormals.** The oracle judges such a device against the input it can read
  (subnormal entries zeroed, as the target table records); the kernel takes no equilibration pass. The Apple GPU's
  float64 refusal is the compiler's own and the tests match it as written.
- **Nothing merges with failing tests of its own.** D1's cases above 64 rows ride the train that carries D3.
- **Thor.** Its clocks read pinned without root (power mode MAXN, every CPU minimum at its maximum, both idle states
  disabled, GPU and memory clocks at their maximum), so timing there went ahead; the runner reads the same values
  before each session and refuses when they differ.
- **The commit hook in a worktree.** `krn-fast`'s tasks run in `krn/krn.py`, so in a lane's worktree the hook checks
  the main checkout, not the commit (Lane C). A lane runs the five checks inside its own tree, and the manager runs
  them inside the integration tree at each train.
- **The Mac's quiet windows** (15:05). The runner owns the Mac from 15:25 to 15:55, 18:15 to 19:15, 20:15 to 20:45
  and 23:15 to 00:15, and whenever its marker file exists; nobody else starts anything on the Mac then.
- **A physical instruction does what the instruction does.** `krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4` passes the
  registers it is given and states PTX's rule for a scale byte's top bit; the logical `Tile.scaled` masks it.
- **Focus, after the owner's "be critical" (17:15).** The owner: "be critical, consider now what is that we should
  be focusing our efforts and subagents on." Read against the goal, about a third of the fourteen agents were on
  it. What changed:
  - **Lane D freezes.** Cholesky is not in the goal and its sweeps held Thor and the GH200's queue. Both agents hand
    in what is correct by 19:00 and end; the branch rides the 23:00 train only if its review passes.
  - **Lanes E and F end with their 21:30 hand-ins**, each the smallest whole thing: the card listed, a kernel
    compiled and run, the trunk's nodes 0.1, 0.2 and 1.1 passing or refused by name. No overnight piece. The owner
    asked for these lanes on the day, so this is said to the owner as a decision to overrule.
  - **Lane C's one piece is the tensor level of NVFP4** ([#lanes-goal](#lanes-goal), corrected above).
  - **Lane B adds no further held vendor call.** Its one job is the cost of a krn call on the GH200's host: 79 of
    the 193 lost cells. 58 are led by torch, Triton, torch_compile and nvmath at 10 to 18 us (krn 18.5 and 44.2 at
    the medians; the band's bars are 15.1 and 25.7), which held calls may reach and nobody has measured there; 21
    are led by Mojo and Julia at 1.7 to 2.4 us against krn's 5.8 to 6.5, which only a shorter launch path reaches
    (bars 3.35 and 2.66). First a profile of the call on Grace, then cuts by its table.
  - **A gate proves before it times.** For each train, every kernel of the tests and of krn's library is printed
    on six targets (sm_86, sm_89, sm_90a, sm_110a, sm_120a, apple_m4) on the base and on the head, and the texts are
    compared; the A/B panel then times only the cells whose device code or host path changed. On the 18:00 train
    the 2,299 test kernels differ in nothing but the line numbers of one edited test file and three refusal
    messages. Five rounds a device left 14 to 22 of 24 cells undecided, which more rounds of identical code would
    only have measured again.
  - **The GH200's list is read again before anyone is put on a cell**: krn's row alone on the 193 cells, on today's
    tree, on a whole card (`requests/1703-mgr-g-lost-today.md`). Its rows were of December 6 to 8. The manager
    asked for this at 17:03; it should have been the first job at 16:20.
  - **The manager's clock labels.** Messages labelled 16:41 to 16:50 and again 17:22 to 17:35 were written 8 to 25
    minutes ahead of the Mac's clock. Deadlines in them stand as written; from here a message carries a deadline
    and no "now".
- **Who solves and who runs (owner, 17:40):** "try using opus 5.5 xhigh subagents to solve these things well when
  you can and you can put sonnet 5.5 for the other problems." From here an agent that diagnoses or writes code
  starts on Opus 5.5 at xhigh effort, and device runs, evidence and reviews stay on Sonnet 5.5. Agents in the middle
  of a piece keep running as they were started, since a restart drops what they hold; G4 had begun two minutes
  before and was started again at xhigh.
- **G5, staffed at 17:41 at xhigh:** the nine product and hash cells (worktree `g5`, `lane-g5/1210`): the 2:4
  sparse product at 10⁴ (23 and 34 times torch), crc32 (flat at 1,085 us from 10³ to 10⁴ keys), the f64 product
  (whose leader's 43.6 us for 2 x 10⁹ operations is first checked against the device's peak), and three maps and
  small products at 1.56 to 1.68. With G4 every lost cell of the GH200 has an owner except nine convolution cells,
  which are g-win's after pooling.
- **The count of agents** stood at 13 after these two, against the brief's eight; the two reviewers end by 19:45
  and Lanes A (fixes) and F by 21:30.
- **G6, staffed at 17:58 at xhigh, from the profile of the call on Grace**
  ([board-campaigns.md#board-tree](05-profiling/board-campaigns.md#board-tree), "read again at 18:00"): the device
  time of a kernel on an input far smaller than its tile, as a mechanism of the tile and size-class planning, for
  the 21 cells Mojo and Julia lead and M1's nine small cells. Worktree `g6` on `lane-g6/1210`, branched from
  `lane-g1/1210` since it extends that lane's one-warp-a-block commit. Lane B keeps the host path and takes, in
  order: the similar-call path of a kernel's held launch, the held prefix sum whose recording does not settle, the
  result's allocation, and the path outside the driver. Thirteen agents ran from here.
- **Not decided by a lane, put to the owner:** krn's softmax and layer-norm versions call the tensor method, which
  allocates its result each call as torch's does, while the versions that lead those cells (Mojo) write into a
  buffer kept before the series, as krn's own gelu version does. Whether a board version may pass an output it kept
  wherever its language has that form is a rule of the board, and no version changed today.
- **C6, staffed at 18:06 at xhigh, from Lane C's finding on the RTX 5080** ([#lanes-goal](#lanes-goal), "as it
  stood at 18:05"): the throughput of krn's own block-scaled kernel on sm_120a, so that the General keeps the
  instruction at the board's mid and kb sizes. It owns the body of `scaled_tiles` and its launch, and the scaled
  paths of `il/passes/matrix.py`; Lane C keeps the routes, the operand and the rows. Fourteen agents ran from here.
- **The scaled product is never pinned to the instruction** (manager, 18:05, by the house rule for `@`): the
  General's contest keeps the faster correct body a class, `explain_matmul` names it, and a board row calls the
  library. A row that calls the instruction directly where the decoded route is faster is a slowed cell and is sent
  back. **Withdrawn at 18:17 for types under 8 bits** by the owner's correction ([#lanes-goal](#lanes-goal)): for
  them there is no decoded body to contest, on any card, and the board had no decoded row to slow, since it refuses
  a sub-byte cell that decodes. The contest stands for 8-bit codes only.
- **No emulation of a type under 8 bits (owner, 18:17, restating a standing decision):** "nvfp4 should never been
  enabled on mac... it should just raise an error, we had already decided that emulated types under 8 bits raise
  error." The manager did not find that decision's text in CONTRIBUTING or the roadmap; it is written into
  CONTRIBUTING and the agents' rules with this entry, and Lane C's audit says what the tree emulated before today.
- **Step 4 of C5c** (B1's folder on the library) needs packed codes, stacks and a matrix-vector body in the
  operand's product. Order decided at 18:07: the evidence for the 23:00 candidate, packed codes, stacks, and the
  matrix-vector body only if the first two are committed by 23:30; otherwise B1 keeps its own kernel on the
  instruction and the step is named as left.
- **How far the 18:17 rule reaches, from Lane C's audit** (`handins/c-emulated.md`, 18:23). The decision was
  written only for the board: [leaderboard-pytest.md](05-profiling/leaderboard-pytest.md), "Sub-byte benchmark
  cells require both native hardware and a native kernel for the operation", which kbench enforces ("sub-byte
  emulation is disabled for benchmarks"). The library on main did the opposite before today: `quantize_nvfp4`,
  `dequantize_nvfp4` and `dequantize` ran on every device (since 11-17), `lib.matmul` widened plain fp4 and fp6
  tensors to f16 with a warning (README), packed parameters were packed on every device, and three tests asserted
  emulated products. The train's tree `990e80d0` added no source path, but kept the bench's decode fallback
  (`block_products.product_plan`) and added a test that asserts its decoded answer for MXFP4 and MXFP6 on the Mac
  and the RTX 4090. Applied tonight: all of those raise by name on a target without the instruction; the train
  takes a small diff for its two items before it merges into main. **Applied from 18:45 by the manager's reading, told to the owner:**
  a conversion or an operation on a float under 8 bits inside a kernel computed in a wider type with a warning on
  every device, by the owner's line of 11-18 ([math-surface.md](01-language/math-surface.md): "A type emulated on
  some hardware warns at compile time. No compile error for a half or a narrow operand"). The two statements
  disagree for floats under 8 bits; the newer one is categorical, so it governs: the conversion itself
  (`_narrow_cast`) raises where the target has no instruction for it, which makes the quantizers, a plain `@` of
  narrow tiles and `lib.matmul` raise through it, and the feature table reports the type as refused there. Half and
  8-bit codes keep the warning. The independent review lists nine paths, every one already on main
  (`reviews/c-c5.md`); Lane C closes them on its branch with the tests and example 218 that asserted the software
  route.
- **Lane B's review, final at 18:25** (`reviews/b-b1-fixes.md`): the four fixes PASS WITH FIXES (one, in the
  test: `test_held_calls.py` asserts a hold that a vendor body winning the General's contest never gives, 2 of 7
  runs under load on the Mac), the four later commits to `9e758449` and the test-only `f7a8be60` PASS (about 1.47
  million comparisons against NumPy on the Mac and the RTX 3090, 0 bad; mutants show two invariants no test pins,
  the elision's offset rule and CCCL's initial value reset). A behavior change it names: `Lib(mode="vendor")` now
  refuses by name where cuDNN or CCCL cannot take a call, where krn's own body ran before. Lane B adds the three
  test items and rides at 23:00.
- **Lane F handed in at 18:22** at `56a03c52` (`handins/f-backend.md`), three hours early: the Arc Pro B70 is listed
  and runs krn kernels through llvmlite's SPIR-V and Level Zero; nodes 0.1, 0.2 and 1.1 pass or refuse by name
  (13, 73 and 13 refused, 135), five vendor bugs with repros (LLVM 22.1's SPIR-V backend corrupts later modules in
  one process, worked around with a writer process a module). Unreviewed. One reviewer took Lanes E and F together
  at 18:24 for the 05:00 train.
- **Miyabi's login went away at about 18:37** (g-runner's last contact 18:35; `ssh -O check miyabi-g` finds no
  socket at 18:46). Three jobs were running and keep their evidence on the cluster (4456559 the decode's pairs,
  4456562 the prefill's pairs, 4456588 the leaders of the tiny cells); the whole-card job 4455866 stays queued.
  Nothing can be submitted or collected until the owner logs in again, and nobody asks for a code (the brief).
  Until then Lane G proves its changes device-free on `sm_90a` and on the RTX 3090 and RTX 4090, g-runner holds
  every request as a submit-ready step in order, and no GH200 cell is called closed from another card's number.
- **The 18:00 train's own fix, on `int/1210` at `f0df188a` (19:16).** Lane C's diff makes the bench's
  `product_plan` raise by its reason for codes under 8 bits (no instruction on the target, naming the targets
  that have one; or a form the bench's kernel does not take yet), MXFP8 still decodes, and the plan test asserts
  both refusals. 24 of 24 on the RTX 5080, RTX 4090, RTX 3090 and the M4 Pro (request 1827); the five checks pass.
  A kbench session on the RTX 4090 at `990e80d0` refuses all 45 sub-8-bit rows before setup (request 1900), and
  the family file's overrides keep the symmetric, diagonal and scalar problems off the RTX 5080's native list, so
  the board itself admitted no emulated row; the review's decoded rows were direct calls of the folders'
  functions. The merge into main waits only for the gate's final.
- **G1a's review found two blocking defects and three slower cells** (`reviews/g1-loads.md`, provisional at
  19:08): `dba4d428` applies a tile shape's run to a complex tile of the same shape, which then refuses
  (`vec<2, c64>`), and the suite hides it because `conftest.py` turns an IL refusal into an xfail; `776ecaca`'s
  one warp a block does not see a scalar atomic, whose count is the block's thread count (128 to 32). Slower on
  the GH200 slice at `dba4d428`: transpose at 1,000 by 1,000 float32 +26% and bfloat16 +15%, softmax bfloat16
  +12%. All sent back to g-pipe ahead of the prefill. The rule added for every lane: a kernel that printed on the
  base and refuses on the head is a regression even when pytest shows a skip; hand-ins compare the corpus and
  report skipped and xfailed counts base against head.
- **Lane C's review of C5, final at 19:30** (`reviews/c-c5.md`, at `78f24a9c`): PASS WITH FIXES. On the RTX 5080
  every product of the matmul family it tried matches its own float64 reference (160 shape cases with zero
  extents and transposed A, 135 scale cases at the ends of e4m3 and e8m0, 16 tensor-scale cases; under 3 units of
  2^-23 of the sum of absolute terms), every NVFP4 native row names `kind::mxf4nvf4`, and the partial sums of four
  instructions are what hold a product at k = 2^20 within a unit (0.05 against 2.31 with one accumulator). Not
  measured by it: the largest size class of the long-k rows (its run was stopped by another lane's marker).
  Found on the base too, on the RTX 4090's decoded route: non-finite values for MXFP8 with extreme e8m0 scale
  pairs where the exact product is finite (14 cases), and SIGFPE at m = 0. Both stay relevant because 8-bit codes
  still decode; Lane C fixes them after the root. Also: `unpack_panel` reads the padded width, not k.
- **Lane C's root fix, `92acbf8e` (its note of 19:35 by its own clock), under review as `c-c5c`.** `narrow.require_converted` raises at capture,
  with the span, for e2m1, e2m3, e3m2 and the packed type where the target has no instruction, and the printer's
  cast keeps it as a backstop; 44 test functions in 11 files and examples 218 and 646 now assert the error off the
  instruction and the values on it; in the corpus 7 kernels, all f4e2m1, go from a text to a refusal on sm_89,
  sm_90a, apple_m4 and neon and none on sm_110a or sm_120a. **Put to the owner at 19:34, not applied:** krn's own
  byte-held formats of 11-20 (`f3e1m1` to `f7e5m1`) have under 8 bits and no native target anywhere, so the rule
  read literally refuses them on every device; they keep their composed route and warning until the owner says.
  `lib.matmul`'s widening keeps only its Apple arm for 8-bit codes.
- **The Neural Engine refuses on the Mac since about 19:00** (`Code=54` from its daemon): 3 tests of
  `test_matmul_float16_routes.py` fail on the base and on a head alike in Lane C's review, 7 in Lane C's trunk run
  (6 there, 1 in `test_matrix_engines.py`). The 18:00 gate's Mac run at 18:26 had none. Not a lane's change; cause
  not measured (the day's load of compiled models on the daemon is a guess). A gate reads these on both sides.
- **The stop of 19:40 to 20:42.** Every agent, 14 at that moment, ended at about 19:40 on an account error of the
  subscription (HTTP 403), and the manager's session did nothing until the owner's message at 20:42. At 20:42 the
  Mac and the three hosts were idle with no timing marker and no leftover process; every lane's commits were intact,
  and two worktrees held uncommitted edits (c6, g1). Lost: about an hour of fifteen lanes, the Mac's 20:15 window
  (Lane A's A/A and Lane B's A/B on the Mac did not run), and whatever each agent's tool call was in the middle of.
  Restarted at 20:45 with eight agents, the count of the brief: the runner, Lane C, its reviewer, c-unit, Lane B,
  G6, g-pipe and G1a's reviewer. G3, G4, G5, g-win, Lane B's reviewer and the reviewer of Lanes E and F wait for a
  slot. Times moved: hand-ins 02:30, reviews final 03:45, the last gate starts by 04:45.
- **The 23:00 train, as merged on `int/1210` at 20:48**: Lane B through `f7a8be60` (`35b677ab`) and Lane A
  (`7fdfa845`); the five checks pass on each merge and the harness's own tests pass on the second (44 passed, 1
  skipped). Lane B's `b9266381` and `412bf351` (unreviewed), G1a (re-review open) and Lane C (`92acbf8e`, review
  open) ride 05:00. Gate request: `requests/2050-mgr-gate-2300.md`; kbench rows of the two sides are not compared
  with each other, since side b's harness rotates input sets.
