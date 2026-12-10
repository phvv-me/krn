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

**The 23:00 train's gate, final at 01:00 Friday, and the merge into main at 00:45**
(`results/2050-mgr-gate-2300.md`). The trunk (side a, the 18:00 train's tree) against `int/1210` at `0cb10c52`
(side b3), 53 files. The train is four merges, each after the five checks in the `int` worktree: `35b677ab`
(Lane B's held calls through `f7a8be60`), `7fdfa845` (Lane A's fair board at `f36460ba` with fair-sol's join),
`e06c5a6a` (Lane B's `f50dfe60`) and `0cb10c52` (Lane B's `5f7f4317`).

| device | correctness of b3: passed, failed, skipped, xfailed | A/B, a against b3: faster, slower, equivalent, undecided |
|---|---|---|
| RTX 5080 (sm_120a) | 648, 0, 15, 4 | 14, 0, 9, 1 (5 rounds) |
| RTX 4090 (sm_89) | 648, 0, 15, 4 | 13, 0, 1, 10 (5 rounds) |
| RTX 3090 (sm_86, loki) | 647, 1, 15, 4 | 13, 0, 7, 1 (5 rounds) |
| Thor (sm_110a) | 648, 0, 15, 4 | 10, 0, 3, 11 (10 rounds) |
| M4 Pro (apple_m4 and neon) | 659, 0, 6, 4 | 6, 0, 0, 10 (7 rounds) |

- Correctness: no test's outcome differs from side a on any device, and no xfail on b3 that a passes. The RTX
  3090's one failure is the base's (`test_tensor_core_shapes ... [e4m3-e5m2]`, still unowned). 17 tests exist only
  on b3.
- One BEST fit over the five devices reads "verdict: no device slower". The corpus (13,860 texts, six targets) has
  no text that differs, so the device code is the trunk's and every gain is the call's: each call-time row is
  faster on b3 on every device (`conv 2x4x64` 47.18 to 9.47 us on the RTX 5080, 72.62 to 18.91 on Thor, 103.24 to
  22.79 on the RTX 3090, 143.70 to 35.45 on the M4 Pro, 0.26 of a on the RTX 4090; the other rows 0.62 to 0.75 on
  the cards). No General took another body between b2 and b3 on the four CUDA devices.
- Sent back before this gate and returned fixed: side b's `conv 2x4x64` on the M4 Pro (1.44 of a; `f50dfe60`) and
  side b2's Thor `cumsum 16777216` (30% slower in 9 of 10 processes; `5f7f4317`: 562.35 us on a, 552.68 on b3, no
  b3 process slow). Sent back by this gate: nothing. Kept: all of it.
- The panel times and checks no output, so the runner compared its three products and three plans with float64
  in fresh processes: 0 outside the bound in 6,000 calls a probe and side on the RTX 5080 and 3,200 on the RTX
  4090, the worst error equal on both sides to every printed digit.
- `main` is `5f006013`, a merge after the five checks on the merged tree. Not pushed.
- Cells: a train closes no board cell, since only a BEST campaign decides one and none ran. What exists now that
  did not: every board row records its input sets (1, 2 or 4), whether its call runs a prepared plan and its
  share of the device's speed of light (median 0.001 to 0.10, maximum 0.47 to 0.92 across the sessions), measured
  peaks stay under the published ones on five devices, and a held call costs 0.20 to 0.75 of what it did.
- The harness on the candidate (Lane A's three review folders and the convolution folders, krn only, statuses
  against side a's): no `impossible` row, and every `unsupported` row is a named refusal. Left, by cause:
  - `GM_02_prefix_sum` mid float32 and mxfp8 read `loose` on every CPU place (`correct` on a): the row's bound is
    32 float32 spacings, fitted on one input set (a: 31.93 and 30.00), and the fair board checks four (39.23 and
    41.32). The answer did not change; the bound has to come from the algorithm, not from one set. Lane A's.
  - One float16 convolution row a device sits at the example's `rtol 0.001, atol 0.0001` (0.0315 over):
    `L1_056` mid on the RTX 3090 on both sides and on Thor on b3 alone (input set 3 of 4), `L1_068` mid on the RTX
    5080 on both sides. Read as the same cause, more input sets against a bound of about one float16 spacing; the
    two sides' outputs on Thor were not compared, so it is a reading.
  - **Thor's side a computes 12 loss rows wrongly** (`L1_098 kl_div_loss`, `L1_099 triplet_margin_loss`,
    `L1_095 cross_entropy_loss` mxfp8; errors 0.046 to 1.02) where b3 is right to 1e-6, twice, to every digit;
    a is right on the same rows on the RTX 5080 and the RTX 3090. The device code is the same, so the difference
    is on the host. The commit that makes them right is not known; a bisect on Thor is asked
    (`requests/0046-mgr-thor-loss-bisect.md`). Until it answers this is a fix nobody can name.
  - The one-card wrong product of 22:52:46 (Lane B's `matmul 64`, recorded and called with no scope) was not
    reproduced and stays unexplained. The two-card defect is the base's and rides the last train (Lane B).
  - The GH200's lost cells: untouched, and this gate has no GH200 part (the Miyabi login has been down since
    about 18:37).
- Not run by this gate: a GH200, gold, the Mac's convolution folders and side a of its review folders (dropped,
  no window). Landing after the final and amended into the result file: the RTX 4090's review folders, 89 of the
  RTX 5080's 490 convolution rows on b3, and the RTX 4090's convolution folders (about 03:40).
- Slips inside the gate: the IL reviewer ran light probes on the Mac during rounds 1 to 3 of the Mac's panel (the
  fit on rounds 4 to 7 alone reads 3 faster, 0 slower); the runner's window script overwrote its own loop variable
  and was rerun fixed; the runner's first RTX 4090 harness session waited on the host's kbench lock until its
  bound and wrote no row.

**The 05:00 train's gate, final at 05:40 Friday: nothing merged** (`results/0240-gate-0500.md`, the runner's
log in `requests/0225-mgr-pregate-ab.md`, `results/0145-blockscaled-pregate.md`). The trunk (side a, the 23:00
train's tree `5f006013`) against four candidates in turn, each built by merges through the five checks and the
hook. The A/B on Thor (sm_110a) refused all four, each on a row of the gate's panel that no lane's own board and
no review had put beside the trunk there, so `main` stays at `cab9e354` and holds nothing of this train. **Three
of the rows that refused T3, Y and X were the gate's own and not the trees'**, found by the runner's diagnoses
after the verdict (`results/0520-thor-causes.md`): every `matmul plan 256` row was a stale entry of Thor's
persisted tuning store, and `softmax 6x2500` was the call probe's batch rule. X2's cell and T3's call row stand.

| candidate | holds, over `0cb10c52` | refused by Thor's |
|---|---|---|
| T3, `int/1210` at `284d75be` | the carrier (Lane C6's block-scaled product in the library, `ae783043`), Lane B at `9f1cdd69`, G1 at `e2f9ecac`, the clip at `3d849441`, AMD at `2dbf7834`, Intel at `bf51283f` | `matmul 256 @ 256x1` 15.25 to 18.69 us (+22.6% [+21.5%, +23.7%]): stands, G1's block rule. `matmul plan 256` 15.50 to 24.15 us (+55.8%): its own kernel, kept by the plan's contest |
| Y, `int/1210` at `30e775d7` | T3 and G1's fix `e470859f` | `matmul plan 256` 15.59 to 52.19 us: the stale store entry. `matmul 256 @ 256x1` 15.28 to 15.81 us (+3.4%, medians, no fit): stands as far as it was measured |
| X, `train/0500` at `0449ba11` | the carrier, Lane B, AMD, Intel | `matmul plan 256` 15.42 to 70.71 us (+358.7% [+356.7%, +361.1%]): the stale store entry. `softmax 6x2500` 8.15 to 9.31 us (+14%, medians): the probe's batch rule. Neither stands |
| X2, `train/0500b` at `36c5e916` | the carrier, AMD, Intel | `matmul 4 @ 4x1` 9.83 to 10.06 us, +2.3% [+1.5%, +3.2%] by BEST over 12 rounds: stands, one wrapper frame |

X2 on the five timing devices (its own runs, nothing inherited from an earlier candidate):

| device | correctness of X2: tests, passed, failed, skipped, xfailed | A/B, a against X2: faster, slower, equivalent, undecided, no estimate |
|---|---|---|
| RTX 5080 (sm_120a) | 905, 885, 0, 15, 5 | 0, 0, 10, 14, 0 (5 rounds) |
| RTX 4090 (sm_89) | 905, 885, 0, 15, 5 | 0, 0, 3, 21, 0 (5 rounds; `cumsum 1048576` again at 12) |
| RTX 3090 (sm_86, loki) | 874, 853, 1, 15, 5 | 1, 0, 9, 13, 1 (5 rounds) |
| Thor (sm_110a) | 879, 859, 0, 15, 5 | 1, 1, 4, 18, 0 (6 rounds; the six matmul rows again at 12) |
| M4 Pro (apple_m4 and neon) | 881, 870, 0, 6, 5 | 0, 0, 0, 21, 3 (5 rounds, the clean rerun) |
| R9700 (gfx1201) alone | 271, 202, 64, 5, 0 | not timed |
| Arc Pro B70 (xe2_hpg) alone | 271, 187, 79, 5, 0 | not timed |

- **X2 passed everything but one cell, and it is ready for the owner**: `train/0500b` is three merges over
  `0cb10c52` (`5838a743` the carrier, `ad33d176` AMD, `36c5e916` Intel) and merges into `main` with no conflict.
  The cell is a plain f32 `lib.matmul` of 4x4 by 4x1 on Thor, +0.24 us a call, slower by BEST at 6 rounds
  (+2.5% [+1.4%, +3.4%]) and again at 12. The cause is measured (cProfile on Thor, 3,000 calls, four fresh
  processes, `trains/g0500/mm4prof/thor/`): X2 makes 100.9 function calls a call where the trunk makes 97.9, one
  more frame (`lib/lib.py` `matmul`, the wrapper the carrier's `59ae7be9` put around the held `_matmul`) and its
  two `isinstance` tests, and nothing else. The same row is undecided on the other four devices, each with an
  estimate above zero (+1.3% on the M4 Pro and the RTX 3090, +2.0% on the RTX 4090, +3.5% on the RTX 5080), and
  no other cell of the 120 is slower: Thor's `sum 4096x4096` (-4.2%) and the RTX 3090's `matmul 1024 @ 1024x1`
  (-9.9%) are faster, the twelve call rows on Thor are within 1.4% either way. The manager set the rule before
  the 12-round rerun (one rerun, its verdict stands, no fifth candidate) and sent the carrier back with the cell
  at 05:26.
- **The carrier's answer, measured and not merged** (`results/0540-floor-fix.md`): `2eb22b4f` on
  `lane-c6/1210-floor`, one commit over X2 at 05:37: `matmul` is the held function again with the test for a
  block-scaled operand first in its body, and `_scaled_matmul` spoils its recording. On Thor the cell is gone
  (9.87 to 9.82 us, -0.5% [-1.4%, +0.3%] over 12 rounds, no matmul row slower), the Mac's function counts equal
  the trunk's function by function, and the five block-scaled and held-call files pass on the RTX 5080 (165 of
  165). It has a cost and a gap of its own: a block-scaled `lib.matmul` or `@` call on the RTX 5080 takes 1.5 to
  2.2 us more on about 38 us (+3.8% to +6.0%), since it now passes through `Held.__call__` before it spoils; and
  the lane's new test passes with the `spoil()` line removed, on the Mac and on the card (the runner reads a
  second guard, `held.py` `_read_values` refusing a value that holds tensors, as the one that fires; the lane
  reads that a `Scaled` passes it; not settled), so no committed test proves which guard keeps a block-scaled
  call out of a recording. It had no review and no gate and
  came after the last train's time, so it waits for the owner's next train beside X2: X2 alone costs every plain
  product one frame, X2 with this fix costs every block-scaled call a pass through `Held`, and a form that costs
  neither (a refusal `Held` reads before it records anything) is the lane's next step.
- Correctness of X2, from X2's own files: 0 failed on Thor, the RTX 5080, the RTX 4090 and the M4 Pro; the RTX
  3090's one failure is `test_tensor_core_shapes[e4m3-e5m2]` on sm_86, which fails the same way on the trunk's
  own copy. The three files whose kernel texts a lane moved (`test_tile_ein`, `test_complex_forms`,
  `test_complex_halves`: 27 tests a device, 26 passed, 1 xfailed) and the four block-scaled files (150 passed)
  are clean on all five. `test_math_zeros.py` ran on the two pedro-cvlab cards only (27 passed on each) and
  `test_leaderboard_products.py` not on the RTX 3090; side a was not rerun for these files.
- The new cards, each alone on loki, 271 tests of 13 files from X2: the R9700 (gfx1201) fails 64, all AMD
  coverage: 52 `exp is not available on gfx1201` (50 in `test_attention`, 2 in `test_held_calls`), 9
  `NoCandidate` (our `matmul_epilogue` of two types, raised at `lib/lib.py:400` where a `LibraryTargetError` with
  its four parts belongs), 2 `byte_words` (a kernel that can raise), 1 `ilogb`. The Arc Pro B70 (xe2_hpg) fails
  79, all Intel coverage: 51 `a bf16 value ... is not available on xe2_hpg` (LLVM's SPIR-V backend lacks
  SPV_KHR_bfloat16), 24 `the SPIR-V of kernel ... failed to build` (the SPIR-V backend stops its process), 2
  `warp.shfl_up`, 1 `NoCandidate`, 1 `AssertionError` in `test_empty_products` (an extent-0 product from a cold
  cache). `test_held_calls.py` there: the replay assertion is not the failing one on either card (`UNSTAGED`).
- Corpus, device-free on eight targets, 18,584 texts of X2: of the trunk's 13,860 texts on its six targets 13,471
  are the trunk's, 359 equal a lane tree's own text (the carrier's, AMD's or Intel's) and 24 more equal one but
  for source line numbers; 6 are gone with a test kernel the carrier's test file no longer holds. The two new
  targets carry 2,323 texts each, all texts T3 and X had produced, and 84 are new test kernels. No text is
  outside these. No BEST campaign ran.
- **Sent back by this gate, each with its cell.**
  - **The carrier (`lane-c6/1210` at `ae783043`)**: Thor's `matmul 4 @ 4x1` above.
  - **The tile lanes (G1 at `e2f9ecac`, the clip at `3d849441`)**: Thor's `matmul 256 @ 256x1`, 15.25 to 18.69
    us (+22.6%), every T3 process above every trunk process. Read by the runner from the kept PTX and pass steps of
    that call: `776ecaca`'s block of one group of lanes for a small tile gives the library's `matmul_epilogue` at
    a product of 256 (one 16 by 16 tile) 32 threads and 2 by 4 accumulators a thread where the trunk has 128
    threads and 1 by 2; the rule's premise, that a thread past the group only holds a copy of the tile, is false
    for a tile a matrix product accumulates. The same row and the plan row are faster with it on the RTX 5080
    (14.13 to 11.51 and 16.33 to 10.67 us), and the plan row on the RTX 3090. G1 answered in seven minutes with
    `e470859f` (a kernel that holds a product keeps the tile default); with 128 threads again the call row stayed
    3.4% over, every process above: G1's tile-run rules (`dba4d428`, `6148cdea`, `50f5b539`: "runs of 4 a lane
    for tiles [16, 8]", four `banks` decisions) also reach that kernel, two kernels of 673 and 609 lines of PTX
    where the trunk has one of 577. What G1 needs before it rides: a product's kernel left at the trunk's text by
    the run rules and the block rule alike, or both chosen by a measurement on each device. Without the tile
    lanes the call row is back (X: 15.26 to 15.00).
  - **Lane B past the 23:00 train (`0cb10c52..9f1cdd69`)**: Thor's `softmax 6x2500`, 8.15 to 9.31 us in X and
    8.08 to 9.36 in T3 (+14% and +15.8%, medians), and in Lane B's tree alone: bimodal by process (most at 9.3 to
    9.4, some at 8.0). **Diagnosed after the verdict (`results/0520-thor-causes.md`): not a slower call, the probe's
    batch.** The gate's call probe doubles its batch until one lasts 2 ms. Lane B's call is 6% faster than the
    trunk's at every batch size (7.75 against 8.26 us at 256 calls, 9.57 against 10.17 at 512), so its 256 calls
    fall under 2 ms in about half the processes and the probe then times 512 calls, where both trees cost 15% more
    a call. The slow processes are exactly those that timed 512. So this row was no reason to send Lane B back,
    and the call rows need a fixed batch before the next gate reads them.
  - **`matmul plan 256` on Thor, which refused T3 (24.15 us), Y (52.19) and X (70.71) against the trunk's 15.4:
    a stale entry of the persisted tuning store, not those trees' plan.** The 55 us are the device's, not the
    host's (X's tree enqueues the call in 6.2 us against the trunk's 9.2; a call and a synchronize take 94 us
    against 44): the plan ran krn's own `matmul_epilogue` where the trunk and X2 run cuBLASLt. The plan's contest
    (`lib/lib.py` `Dispatcher._measure`) writes its winner to `~/.cache/krn/lib_tuning.json` under a fingerprint
    of krn's own candidates, and Thor's file holds `ours` for `matmul f32 (256, 256, 256)` under `72a27706`, the
    fingerprint T3, Y, X and `102a2a54` share, and `cublaslt` under the trunk's and X2's `a0e47b8b`. From a cache
    copy without that file every one of these trees picks cuBLASLt and its plan loop reads 14.84 to 14.89 us, the
    trunk's. The contest's own times name who stored it: T3's kernel (G1's block of one group) takes 0.0243 ms a
    call and a synchronize against cuBLASLt's 0.0253 to 0.0299, so a T3 process in which cuBLASLt read 0.0270 or
    more stored `ours` by the 10% rule, and Y and X, whose own kernels take 0.051 and 0.070 ms, then ran theirs
    without a contest. Three defects, all the base's and on `main` too: the store's key does not follow the
    kernel's source, so a winner stored by one tree is read by another; the contest ranks by one call and a
    synchronize, where cuBLASLt reads 26 to 30 us, and a queued loop runs it in 15; and a gate that starts a new
    tree on a host's used store measures the store. On loki and pedro-cvlab the store holds `ours` for this
    product under every fingerprint, so X's 23.34 to 26.83 us on the RTX 3090 is not this and is not explained.
  - **So X (the carrier, Lane B, AMD, Intel) was never shown slower by a cause of its own on Thor**, and it holds
    Lane B's fixes and reads the floor row faster (-3.1%), where X2 reads it slower. The manager took Lane B's
    later commits off at 04:52 on those two rows. What X still has against it: the RTX 3090 row above, the RTX
    4090's `cumsum 1048576` at +7.5% [+3.9%, +11.1%] (the same cell read as noise in X2's 12-round rerun), and a
    gate stopped at its refusal, with no correctness on Thor.
  - **X from an empty store, measured at 06:04 for the next train and not merged** (`0520-thor-causes.md`, "X
    from a cold store"): on Thor, both sides on a cache copy without the store file, 6 rounds, `matmul plan 256`
    15.52 to 15.48 us (-0.2% [-1.3%, +1.0%]), `matmul 4 @ 4x1` 9.90 to 9.59 (-3.1% [-4.5%, -1.7%], faster), no
    matmul row slower; of the twelve call rows none is slower and nine are faster by 2.6% to 5.4%, with
    `softmax 6x2500` at a fixed 256 calls 8.24 to 7.80. On the RTX 3090, 12 rounds, the plan row is 26.86 to
    26.87 (equivalent, `ours` on both sides): the earlier 23.34 to 26.83 was the card's clock (1,905 MHz on the
    trunk's side, 1,695 on X's in that session). So the candidate the manager dropped at 04:52 reads clean on
    Thor and the RTX 3090. **It is not clean on the RTX 4090**: `cumsum 1048576`, trunk against X, 12 rounds at
    06:20: 8.06 to 8.54 us by medians (+5.9%), X slower in 11 of the 12 rounds by 0.3 to 1.0 us (one clock on
    both sides in 8 of them), BEST +4.1% [-1.3%, +9.5%] (undecided, one trunk round at 10.78 widens it); X's
    own gate had it at +7.5% [+3.9%, +11.1%]. The call row of the same size is not slower there (8.25 to 7.91)
    and the small layer norm, softmax and sum rows are 5% to 6% faster. Cause not looked for: Lane B's cell to
    bring back.
    X's own correctness, 72 files without `test_math_zeros.py`, stopped at 06:32: 0 failed on Thor (893 tests),
    the RTX 5080 and the RTX 4090 (893 each, and the two-card files in both orders, 0 failed, no Xid) and the M4
    Pro (895); the RTX 3090 reached 35 of the 72 files, 468 tests, with the one failure the trunk has too
    (`test_tensor_core_shapes[e4m3-e5m2]`). The clean reading was found at 05:52, after the last train's time;
    a full gate of X did not fit before the manager's hour ended, and with this cell it would not have passed, so
    nothing was merged.
- **For the next train, in this order**: (1) gate X (`train/0500` at `0449ba11`: the carrier, Lane B at
  `9f1cdd69`, AMD, Intel) on every device from an empty tuning store and with the call rows at a fixed batch,
  after Lane B has read the RTX 4090's `cumsum 1048576` cell; X is ahead of X2 on Thor's floor row and call rows
  and holds Lane B's fixes; (2) the tuning store's key and the contest's
  latency ranking, the base's, before any gate trusts a plan row again; (3) the floor: a plain product's frames
  without a pass through `Held` for a block-scaled call (`lane-c6/1210-floor` has half of it), needed only if X2
  is taken instead of X; (4) G1, once a matrix product's kernel is left at the trunk's text or its block is
  chosen by a measurement on each device, then the clip.
  - Wrong readings on the way: at 04:16 the manager took the plan row for G1's too (the bisect had covered the
    call row's launch shape only) and ordered a one-predicate fix that could not cure it; at 04:52 the manager
    read the plan row as the carrier and Lane B acting on each other, because every tree that held both was slow
    and each alone was not, when what those trees shared was a store key; nobody ran a candidate from an empty
    store until 05:46; the
    "carrier alone" trees of two bisects were not the trunk plus the carrier (the lane's tip is based on
    `7fdfa845` and lacks `f50dfe60` and `5f7f4317`; the other was an earlier carrier version), so a `conv 2x4x64`
    row at 1.66 was the missing 23:00 fix. A bisect by a lane's own tree names that tree's base first.
- **What main does not have today, and where each piece is whole**: the block-scaled product and NVFP4 in the
  library, the AMD backend and the Intel backend (`train/0500b`); M1's tile step (6.3 to 2.1 ms on the M4 Pro),
  the blocked flash prefill (2.2 times on sm_86), the desktop cards' gain on the two 256 rows (`lane-g1/1210` at
  `e470859f`) and the clip (`lane-g6-clip/1210` at `3d849441`, only after G1 at or after `4e6ef2bc`); Lane B's
  two-card fix (a library contest timed on the operands' card, `a0100a3c`), a vendor library's session per thread
  and device, the contest's bound by free memory and its out-of-memory handling (`957da91d`), the reentrant pool
  locks, the spares fixes, the scope's device for `new_column` and `jnjnp_zeros`, and the contest under the
  caller's settings (`lane-b/1210` at `9f1cdd69`). `int/1210` at `30e775d7` holds all of them merged (candidate
  Y). The candidates are their own branches so that `main`'s history holds no merge and revert of a refused lane
  and each merges later in the plain way; `train/0500b` departs from the brief's branch name `int/1210` only.
- On `train/0500b`, sent back before this gate and returned fixed, each with its cell:
  - the carrier's 35 small MX cells on the RTX 5080 at 2.4 to 3.0 of the trunk's (01:42; nobody had put the
    carrier's rows beside the trunk's until then): a plan that holds its launches (`7d67932d`), 36 Python calls a
    call where `lib.matmul` took 217;
  - `L1_011_4d_tensor_matrix_matmul` mid mxfp4 at 1.07: a product whose k is one step runs one instruction a
    step in one stage (`7b331020`), 0.96 on all three MX types after;
  - nvfp4 `L1_003_batched_matmul` at 20 times its mxfp4 row (129 ms at kb): 6.47 ms after, against mxfp4's 6.49;
  - a plain f32 `matmul 4 @ 4x1` at +14.9% on the M4 Pro (the early panel of 03:04; +6.6% on the RTX 3090, +7.4%
    on Thor): the carrier's `lib/lib.py` had put a wrapper frame, a second `place`, a generator and five more
    values for `held` to read on every plain product (690 and 620 Python calls on neon and apple_m4 against the
    trunk's 537 and 525); `59ae7be9` returns 535 and 520 and the M4 Pro's cell, and leaves the one frame Thor
    still sees;
  - Thor's failure on the trial tree: the NVFP4 host test's guard (`ef300baa`; sm_110a converts fp4 by its own
    `cvt` and has no block-scaled `mma.sync`, so `.scaled` raises the right `TargetError`);
  - the unit review's three fixes (`e9635489`, `546374db`: the stream owner check ahead of the allocation; tests
    that kill a halved span and the 2X row's run halved, two mutants that kept every value right), and a test
    parameter shadowed by a loop variable (`ae783043`);
  - on the new backends: `hipMalloc`'s and Level Zero's out-of-memory results as `MemoryError`, and the held-call
    test naming the vendors with no staged launch (`UNSTAGED`).
- **On `train/0500b`, kept slower knowingly by the manager** (the owner should read this before merging it; the
  rule sends a change that slows a cell back, these were sent back twice and what is left is outside the
  carrier's files): on the RTX 5080 against the trunk, 32 of the 39 small MX cells of the encoded matmul rows at
  1.07 to 1.31 (+1.7 to +3.6 us a call), and `L1_008_matmul_irregular_shapes` at kb in mxfp6 (1.05) and mxfp8
  (1.06). The trunk's rows ran a bench-local kernel called directly; the trunk's library has no block-scaled
  product, so no library call a user had is slower. Mid: 0 cells slower, 6 faster. Measured at 02:30 on a trial
  tree with the same carrier kernels (`results/0145-blockscaled-pregate.md`, Section 2), not rerun on X2.
- **What `train/0500b` adds, measured**: NVFP4 products run natively on the RTX 5080
  (`kind::mxf4nvf4 ... scale_vec::4X ... ue4m3`), by `a.scaled(sa) @ w.scaled(sw).transpose()`, `lib.matmul` and
  `lib.plan_matmul`, matrices and stacks, checked against the float64 product of hand-decoded codes and scales
  by an independent review at the carrier's head (312 of 312 early-return cases, 90 of 90 whole, ragged and odd-k
  cases, plan equal to call bit for bit; worst error 1.01 units of 2^-23 of the sum of magnitudes for fp4, 3.78
  for MXFP8). The 12 nvfp4 cells a size of the encoded matmul rows exist for the first time: 13.6 to 28.2 us at
  small, 0.80 and 0.86 ms at mid on the two problems rerun, 4.45 to 6.75 ms at kb on the three rerun; NVFP4 at
  4,096 cubed runs in 1,371.9 us (0.85 of cuBLAS's bf16 time, 11% of the unit's raw rate). A float under 8 bits
  runs on the target's own instruction or raises `TargetError`; nothing decodes it (owner, 18:17). krn compiles
  and runs kernels on an AMD card (gfx1201 through HIP) and an Intel card (xe2_hpg through SPIR-V and Level
  Zero) for the first time.
- Cells: a train closes no board cell, since only a BEST campaign decides one and none ran; with no merge the
  board's code is the 23:00 train's.
- Left, by cause (each measured on a device or read in the code, and marked which; the items on the block-scaled
  product and the two new cards are about `train/0500b`, the rest about `main`):
  - **A bound launch restarts by the generic start** (measured, cProfile on the RTX 5080): a plan's call of a
    block-scaled product is 36 Python calls where the bare kernel's kept launch is 22; the 14 are
    `Bound.__call__` and `Launcher.restart` (stream lookups, `require_current` twice, `CoreKernel.launch`,
    `Encoded.start`, `_enqueue`, `record_launch_device`, `note_traps`) against `Hot.take` and `PinnedCall`. It is
    what leaves 32 of the 39 small MX cells 1.07 to 1.31 of the trunk's bench-local kernel. The launcher's.
  - **A runtime float is matched bit for bit as a key of the kept launch** (measured, six-case cProfile on the RTX
    5080 at 512x1024x2048): a call whose float differs from every kept one searches every recent launcher
    (`kernel.py` `Recent.match` and `_matched`, 1,620 calls a round) and builds its launch anew, about 1,500 Python
    calls. An NVFP4 `@` call whose tensor scale changes a call pays it (1,895 calls and 726 us against 446 and 262
    at one scale; MXFP4 given the same 16 scales pays 2,083 and 763), a plan does not. General: any kernel called
    with a runtime float that changes. The launcher's (`runtime/launcher.py`, `frontend/kernel.py`).
  - **`L1_008_matmul_irregular_shapes` at kb, mxfp6 and mxfp8, 1.05 and 1.06 of the trunk** (the ratio measured;
    the cause read and computed, not timed): the bench pads k = 2,949 to 2,976; the trunk's kernel issues 93
    instructions of 32 of k a tile, the library's span of 128 gives 24 steps of 4, so 96 a tile, 3 of them reading
    zero codes past k (+3.2%), behind a two-stage ring; the rest of the 5 to 6% is not accounted for.
  - **`L1_007` small-k**: the kernel is bound by its stores (Nsight, `results/1815-c6-nsight.md`), not by the unit.
  - **The public `@` form on a card without the block-scaled instruction**: sm_110a (Thor) converts fp4 by its own
    `cvt` and has no block-scaled `mma.sync`, so `.scaled` of NVFP4 raises `TargetError` there; whether a product
    of sub-8-bit codes may run through the card's own `cvt` and the float16 unit is open with the owner.
  - **The block-scaled unit's test gaps and wording** (unit review, final at `ae783043`): a z > 1 stack shared
    between two plans of one shape survives every committed test (wrong only in concurrent use; the review's
    two-thread probe catches it 1 time in 40) and so does a plan that does not re-enter its stream; an 8-bit plan
    can differ in bits from the call when the call's contest chose the decoded body; two errors print a raw
    dtype. On the trunk too: the reduced-precision warning names its caller by `sys._getframe`, which on a cold
    call is krn's own line, so `warn_once` keys every call site alike; `epilogue=BIAS` with no bias on neon is not
    refused and reads what it was never given; with both pedro-cvlab cards visible a plain f32 matmul on the RTX
    5080 hits `CUDA_ERROR_ILLEGAL_ADDRESS` after cross-device refusals (one card alone is clean).
  - **AMD (the R9700 alone)**: the 64 failures above; 133 math cases of 9 core functions have no AMD row (`exp2`
    94, `fma` 9, `erfc` 8, `log2` 6, `erf` 6, `pow` 5, `trunc` 2, `floor` 2, `copysign` 1); no staged launch on
    HIP, so a held call never replays there; `made_bytes()` and `free_bytes()` are not implemented.
  - **Intel (the Arc Pro B70 alone)**: the 79 failures above; `spirv()`'s `subprocess.run` has no timeout; no
    staged launch on Level Zero; `level_zero_backend._Storage.__del__` reads `self.address` after a constructor
    that raised; Intel's merge moves two test kernels' texts on the six older targets
    (`test_complex_forms.tiles`, `test_complex_halves.tiles`).
  - **Both new backends lack their extras in `pyproject.toml`** (`amd = ["llvmlite>=0.50,<1"]`, `intel` plus
    llvmlite): a lock change, the owner's decision. `rocm-device-libs-21` on loki needs root (`NEEDS-OWNER.md`
    item 1). The Intel `zeInit` defect is not yet filed upstream.
  - **The base's defects whose fixes are on Lane B's branch**: a library contest timed on the thread's default
    device and not the operands' card (the wrong card's product, Xid 31 on the RTX 4090 with two cards); a vendor
    library's session kept per thread, not per thread and device; a convolution contest that holds 19.3 GB of a
    24 GB card at a 64 MiB output; the device pools' lock hanging under free-threaded Python; `new_column` and
    `jnjnp_zeros` made on the default device, not the scope's.
  - **Thor compiles `ai_zeros` in 378 s on the trunk** (`il/passes/constants.py` `_named` remapping regions; 152 s
    on the Mac): a compile-time limit of the trunk, not a wrong answer.
  - **The GH200**: none of its 31 attention cells and none of its 193 lost cells is measured by this train, and
    the tile lanes' work for it is not on main. The Miyabi login has been down since about 18:37 Thursday; jobs
    4456559, 4456562 and 4456588 hold evidence nobody has collected, and 4455866 was queued.
  - Small and unowned: Lane A's agreement bounds (`GM_02` `ulp = 32`; the float16 convolution `rtol`); packed
    layout rows padded to whole bytes; the stale docstring of `narrow.py` `refuse_product`; MXFP8 under
    device-graph capture; the `refuse_unscaled` why-text on sm_120a; duplicate facts `fragment_lanes` and
    `fragment_converts`. With the tile lanes: the raise beside a second tile's test of the scalar `Raise` half,
    the infinity-in-V-as-NaN gap of attention in f16 and bf16, G1's plain prefill cell 9% unexplained and its 4 KB
    staging margin, the G6 split's fix `cf9a07c6`.
- Not run by this gate: gold, a GH200 (the Miyabi login), a board, side a of X2's correctness files,
  `test_math_zeros.py` on Thor, the RTX 3090 and the M4 Pro, the small block-scaled section of `0145` on X2, and
  Lane B's `test_two_device_calls.py` and `test_library_contest.py` (not in X2's tree). Y's gate was partial (the
  matmul and call rows on three cards, no correctness) and X's was stopped at its refusal.
- Slips inside the gate: the early panel showed Thor's slower rows at 03:49 and the manager acted on the floor
  row only, so T3 was built with the tile lanes in it; the manager's two wrong readings above; the runner's
  corpus differ ran on the Mac under its timing marker, so X2's first Mac A/B is void and was rerun clean; a
  lane's own tip was timed as "the carrier alone"; the plan row's 70 us was first read as host time; a profile
  script that had died printed exit 0 and was rerun a minute later; Thor's queue was rewritten four times between
  04:41 and 04:50 after a correctness run started behind a timing session; two counts were corrected in the log
  (the B70's causes, the first corpus classification); the unit reviewer ran one Mac pytest in the background of
  a command and its card windows under the runner's marker without the runner's answer.
- Where the papers are: the desk the three train records cite (`requests/`, `results/`, `reviews/`, `handins/`
  and the manager's notes of the night, `manager-notes.md`) is in the lake under
  `krn/krn.py/evidence/lanes-1210/desk/` since 06:40 Friday, and this gate's rows under
  `krn/krn.py/evidence/bench/lanes-1210/trains/g0500/` (`mb data lake materialize <dir>` writes them back). A
  `mb data lake check` the runner started ran 23 minutes without finishing and was stopped, so the lake's
  integrity is confirmed only by the ingest and evict runs, which reported no error.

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
- **A cell sent back before the gate, and its fix on the train (21:01 to 21:29).** The forerunner A/B of Lane B
  (`results/1717-b-ab-f7a8be6.md`, one session, not a BEST verdict) read the call `conv 2x4x64` on the M4 Pro 1.47
  times slower at `f7a8be60` (143.6 against 210.9 us a call in its two clear rounds; 0.43 on the RTX 3090 and 0.35
  on the RTX 4090). Lane B's diagnosis, by the body chosen and a host profile (`handins/b-conv-fix.md`): since
  `f6ad06fa` a held convolution never replayed when called outside a device scope (1,254 Python calls a call
  against the base's 795), and the contest timed krn's own body recorded at every run, so MPSGraph's body could win
  a near tie. Fix `f50dfe60`, one commit: a held call checks its caller's recorded context, and the convolution's
  General takes x and w apart from the call (284 calls a call; 300 of 300 replays). Merged on `int/1210` as
  `e06c5a6a`, the gate's side b2. Open on it: review, the NVIDIA cards, and a probe that a replay outside the body's
  scope queues on the stream the body used.
- **The gate's first part (21:17):** correctness on the RTX 5080, RTX 4090, RTX 3090 and Thor, 53 files a side: side
  b (`7fdfa845`) has no failure and no xfail that side a lacks (the RTX 3090's `e4m3-e5m2` case fails on both); the
  corpus shows no differing device text on six targets.
- **Lane C's review, first blocking finding (21:15):** the conversion table (`facts/targets.py`) lists the fp4 and fp6
  conversions for sm_100a, sm_110a and sm_120a only, and `92acbf8e` turned that gap from a warning into a wrong
  refusal on sm_121a (gold's GB10) and sm_103a, where ptxas 13.5 assembles the instruction. Back to Lane C with the
  evidence; its corpus gains both targets. Lane C's head since: `9ff1c20e` (the merge of `int/1210`, the math cells
  that pass after asserting the refusal, the decoded MXFP8 product by bands of its scales, `unpack_panel`'s k bound,
  the review's fixes 1, 2, 3, 5).
- **c-unit (21:22):** every MX product was NaN where the last step of k is ragged (a stage wrote 0.0 past k, which is
  NaN as an e8m0 scale); fixed at `f584b793`. MXFP4 can take `kind::mxf4nvf4.scale_vec::2X.ue8m0`, 916 against 244
  TFLOPS of raw instructions on the RTX 5080: the table row is Lane C's. Granted: an IL view op (a tensor's bytes
  as words of another whole-byte type) for packed codes, general, its own commit, with a note for Lanes E and F.
- **G1a's second review (21:30 by its clock):** no blocking finding at `6148cdea`; both blocking findings closed
  (`4e6ef2bc`, `5434b38c`), the transposes back to the base's IR (`6148cdea`). Conditions of the merge: the CPU
  targets get back the 4-wide accesses `dba4d428` took (36 kernels on avx2); for the prefill's commits, the two
  attention ids that xfail on apple_m4 with a refusal the base did not have. The bfloat16 softmax cell: cause not
  found.
- **The gate's timing part on the four CUDA devices (21:30), a (`f0df188a`) against b (`7fdfa845`):** BEST over the
  panel's 24 probes: RTX 5080 13 faster, 0 slower; RTX 4090 14 faster, 0 slower; RTX 3090 13 faster, 0 slower;
  Thor 11 faster, **1 slower**: `cumsum 16777216`, a 567.9 us, b 764.5 us, 25.7% slower, interval [-37.5%, -14.3%].
  b read 825 to 836 us in four of its five processes and 554 us in one; the contest names the CCCL scan (547 us) in
  every process, and b's slow processes take the time of krn's own body in b's contest (839 to 843 us). Cause not
  known. Back to Lane B with the cell at 21:38, ahead of its other work: the body taken at the measured calls by
  count, then a fix, or the commits that hold the scan named by 23:15 so that an inverse commit takes them off the
  train. The twelve call-time rows are faster on b on all four devices (`conv 2x4x64` 0.37 to 0.43 of a).
- **Two harness rows changed status on Thor's CPU place** (`GM_02_prefix_sum` mid, float32 and mxfp8, `neon`:
  `correct` on a, `loose` on b). The prefix sum of fixed inputs is the same bytes on a and b on the Mac's two places
  (2^21 and 1,000 values, two seeds), so the answer did not change: the new harness times and checks several input
  sets, and the agreement bound was fitted on one. Lane A's to settle (the bound over every set a session draws).
- **G1a's review is final (21:51): PASS WITH FIXES at `6148cdea`.** The stack `dba4d428..6148cdea` rides as one unit,
  no commit alone, once the CPU targets print the base's text again in the planned launch: the base's rule was 4
  elements for a one-row tile on every target (`REGISTER_RUN`, in elements), which `dba4d428` replaced by
  `Target.wide_store_bytes`, 1 on every CPU; one table value does not restore it (`copy_row_bf16` and `copy_8x8`
  change the other way). Open, not conditions: two einsum kernels' vector stage copies in the planned launch; the
  bfloat16 softmax cell on the GH200 (+12% in the author's A/B, nothing on the RTX 3090's counters predicts it).
  For the prefill's commits: the two attention ids refused on apple_m4. Not run by the reviewer: the RTX 4090 after
  `5434b38c`, every GH200 time.
- **pedro-cvlab's cards are scheduled by a file** (`DESK/results/cvlab-schedule.md`, the runner's, from 21:48):
  the gate held the host without a gap from 21:11, so the NVFP4 review ran nothing on a card for an hour. After the
  gate's A/B of a against b2: a 30-minute correctness window for Lane C's reviewer, Lane C and c-unit, then c-unit's
  exclusive 25 minutes on the RTX 5080.
- **c-unit (21:50):** the IL word view is its own commit, `0e71b5d5` (`ops.Words`, the surface `bitcast(t, dtype)`
  on a launch tensor; corpus of 2,312 kernels on six targets: no kernel's text changes). Granted at 21:51: two hunks
  in `capture.py` so that a tile of packed `f4e2m1x2` is admitted as the codes of `.scaled(...)`, by the rule's one
  place (`compiler/narrow.py`), refused by name where the target has no scaled instruction.
- **Thor `cumsum 16777216`, cause measured (Lane B, `handins/b-scan-thor.md`, by 22:20).** b2 (`e06c5a6a`) does not fix
  the cell: BEST a 553.1 us, b2 792.5 us, 30.2% slower [-35.4%, -25.0%], 9 of 10 processes slow. It is not the held
  call, the body taken, a buffer, the source or the clocks (each ruled out by a probe: 36 of 36 measured calls replay
  the CCCL scan in both modes; six live buffers time alike within a process; clocks pinned at every reading). **The
  cause is the General's contest:** a body whose first run takes under 1 ms is timed in batches of 256 and then 1,024
  queued calls, and each queued call keeps its 64 MiB result until it runs, so the first call of the 16M scan asks
  the driver for about 87 GiB of Thor's unified memory (1,397 allocations of 64 MiB; 69,247 kernel page allocations,
  1.1 s). For about 0.1 s after it every memory-bound kernel on the GPU runs 1.44 times slower (the CCCL scan, krn's
  own, the panel's `vector_add`). The base makes the same allocations; there the bodies are timed one after the
  other and the window lands inside the contest, on krn's own rounds (its 1,095 to 1,253 us against 804 to 823
  measured clean). `4471e213` (bodies timed in turn) ends the contest while the window is open, so it lands on the
  caller's next calls. The RTX cards do not show it (not measured why: their pools cannot hold 80 GiB, so the
  out-of-memory path synchronizes and bounds the queue). The fix, general: a round's batch is bounded by the bytes of
  the results it keeps queued. Probe on Thor with it: 6 of 6 processes fast, 533 to 537 us. The verdict is the
  gate's A/B. Open: the same window on the GH200, whose 96 GB of device memory can hold the queue (unmeasured); the
  M4 Pro's two-valued `cumsum 1048576` is not this mechanism.
- **Side b3 (22:24):** Lane B's `5f7f4317` (a contest's round queues at most 4 GiB of results; `lib/general.py` only)
  is merged on `int/1210` as `0cb10c52` after the five checks, and replaces b2 as the gate's candidate: Thor's A/B of
  a against b3 first, then every device, with each General's choice compared between b2 and b3. Put to Lane B for
  the 05:00 train: the bound counts only the bytes a body returns, not what it allocates and keeps queued, and 4 GiB
  is absolute where a share of the device's memory is the general bound; the same window on the GH200 is to be
  probed when the login returns.
- **Lane C's table fix, `5e34a60d` (22:27), under review:** sm_103a, sm_107a and sm_121a take the fp4 and fp6
  conversions, the set read from ptxas of CUDA 13.5 over all 11 NVIDIA rows (231 modules: the conversions assemble
  on sm_100a, sm_103a, sm_107a, sm_110a, sm_120a and sm_121a and on no earlier row; assembled, not run, since none of
  the three is in the fleet); refusals now name the block-scaled `mma.sync` (the datacenter Blackwells have `tcgen05`
  block-scaled kinds krn does not route to); a device-free test pins which rows convert and which refuse. Cards,
  base `7fdfa845` to head, correctness only: RTX 4090 changed set 241 to 304 passed; RTX 5080 241 to 302 passed and
  2 failed. **The 2 are an open regression and a condition of the merge:** `test_staged_product[*-fp4-packed]`, a
  product of packed fp4 tiles, which the base ran with one code a byte and capture now refuses; it closes through
  c-unit's word view. Not committed: MXFP4 on `kind::mxf4nvf4.scale_vec::2X.ue8m0`, which gave NaN in every element
  on Lane C's tree and error 0 on c-unit's; the two are told to find the difference before the row is believed.
  Found by the reviewer on the RTX 4090, a defect of the base: a plain f32 product with m = 0 dies with SIGFPE in
  cuBLASLt's heuristic inside the tuning contest; Lane C's to close.
- **G6 handed in and stopped (22:28), `lane-g6/1210` at `b71c783f`.** Two commits, separable. The clip `7935eb09`
  (a tile axis cut to what a store can reach in any call of the plan): `gelu` at 1 to 100 x 100 values compiles to
  1 load and 1 `ex2` a thread on sm_90a where it was 48 and 64; a plan built at 10 columns serves 100 and 256 and
  257 builds a new one (90 of 90 calls right on Metal, the RTX 3090 and the RTX 4090); corpus on 6 targets and 4
  launch modes: no kernel from a text to a refusal; under review (`reviews/g6-clip.md`, due 00:30). **The split
  `cf9a07c6` is out of the last train:** after a raise in a copy that does not store, the failed element's sum is
  stored where it should be held back (4 cases on the RTX 4090 in 1 of 2 runs, 1 on the RTX 3090 in 2 of 6, never
  on the Mac); cause read in the emitted text, not fixed (the failure printer skips the failing copy's writes into
  the join's stage). No device time of either commit is measured anywhere: the GH200 login is down, the RTX 4090
  counters are queued. `KEYED_THREADS` in the clip and the launcher's widths are two literals that agree today; one
  shared constant is the fix.
- **Lane C handed in C5c (22:33), `lane-c/1210` at `5e34a60d`; the review's version 7 (22:30):** parts 1 to 4 and 6
  TAKE (the root once rerun on `5e34a60d`; packed operands refused by name on every device; the unit is the only
  body of codes under 8 bits and every product at the review's shapes is within 2 units; first and second call of a
  scaled product on the RTX 5080 give the same bits and body), part 5 HOLD for one defect of the base: a plain f32
  product with a zero extent dies on the RTX 4090 (SIGFPE in cuBLASLt's heuristic inside the tuning contest, from an
  empty cache). Lane C is resumed for it at 22:36: a product with a zero extent is settled before any body or
  contest, on every device, with a case a process. Counts, base `7fdfa845` to head: Mac and RTX 4090 changed set 241
  to 304 passed; RTX 5080 302 passed, 2 failed (the packed staged product, c-unit's). The corpus: 7 kernels go from
  a text to the refusal on sm_89, sm_90a, apple_m4 and neon, none on the six Blackwell rows.
- **Thor on b3 (22:38): the cell is closed.** a against b3 (`0cb10c52`), ten recorded rounds: `cumsum 16777216`
  a 562.4 us, b3 552.7 us (medians over ten processes; b3 535 to 573, a 555 to 590), no b3 process slow where b2
  had 9 of 10; BEST for Thor alone: 10 faster, 0 slower, 3 equivalent, 11 undecided. krn's own scan times 790 to
  824 us in b3's contest, as the diagnosis predicted (1,174 to 1,240 on a, inside the window). The call-time rows
  are all faster on b3 (`conv 2x4x64` 0.26 of a). Still to come for the train: a against b3 on the three RTX cards,
  the Mac's window, the harness sessions.
- **22:49, the NVFP4 half by the review's version 8:** parts 1 to 4 and 6 of Lane C's C5c are TAKE at `5e34a60d`
  (the table's blocking finding closed; the rerun of the head on both cards is in the 22:50 window); open are the
  two packed staged-product cases on the RTX 5080 and the f32 product with a zero extent on sm_89 (Lane C, due
  00:30). c-unit takes the packed staged product: codes split one a byte into `kind::f8f6f4`, the instruction the
  base used, since a word of the right operand holds eight columns of one k and the unit's registers run along k;
  granted with its capture hunk, on condition that a packed tensor of odd last extent, refused by the byte check
  where the base ran, is run, tested by its text and sent to Lane C as a layout note (rows padded to whole bytes).
  The Miyabi login was still down at 22:48.
- **Lane B, for the 05:00 train (`c8213167` on `lane-b/1210`, 22:41):** the contest's bound now counts what a body
  makes on its device (`Device.made_bytes()`), not only what it returns; on the M4 Pro every convolution body
  writes into its caller's `out` and returns nothing, so `5f7f4317` bounded none of them (krn's own `convolved`
  makes 9.4 MB a call at 1x512x8x8 by 512x512x3x3 and returns 0). A GH200 probe of the same window is written
  submit-ready (`requests/2240-b-gh200-transient.md`).
- **Both fixes on the train passed their independent review (`reviews/b-conv.md`, 22:55).** `f50dfe60`: a function
  held in each of four contexts (no scope, a device scope, two streams) and called in each, with a long kernel
  queued first on the other stream: 0 launches off the caller's stream and 0 wrong answers in 19,361 checks on the
  M4 Pro GPU, 19,760 on its CPU place and 19,361 on the RTX 3090; the same matrix with the stream check removed
  counts 2,737 launches off the stream and 1,605 wrong answers on the RTX 3090, so the probe sees looseness and the
  lane's own tests do not (the probe becomes a test at 05:00). A replay works with no CUDA context current on its
  thread; with another card's context current is not run yet (it needs two cards). `5f7f4317`: the arithmetic is as
  claimed (a round queues at most 4 GiB; a 64 MiB result gives batches of 16 and 64 where it gave 256 and 1,024);
  the cap acts only on the two Generals that return a new tensor each call (the scan and the reduction along an
  axis); no body choice moves that the cap can be blamed for (12 processes a side on the M4 Pro; the choice between
  two bodies is two-valued by process on both trees). Not covered, for 05:00: memory a body makes and does not
  return (Lane B's `c8213167` counts it), and 4 GiB as an absolute bound on a device with less free.
- **The gate on b3, part 23:00:** correctness of b3 (53 files, 667 tests a device) is clean on the RTX 5080, RTX
  4090 and Thor (648 passed, 15 skipped, 4 xfailed, 0 failed) and on the RTX 3090 (647 passed and the known
  `[e4m3-e5m2]` failure of every side); no outcome differs from a, b or b2. Corpus b2 against b3: 0 of 13,860 texts
  differ on six targets. A/B of a against b3 by BEST: Thor 10 faster, 0 slower (ten rounds); RTX 3090 13 faster,
  0 slower (five rounds; `cumsum 16777216` +1.80% [+1.49%, +2.08%]); no General took another body between b2 and
  b3. Still to run: the RTX 5080 and RTX 4090 A/B, the Mac's window, the harness sessions.
- **Found by Lane B's two-card probe (22:50 window), a defect of the base on any host with two CUDA cards visible in
  one process:** `lang/nv/cublaslt.py` keeps one cuBLASLt session a thread, not one a device, and its plan key has
  no device, so a product on the second card can run with the first card's handle and plan. Seen on pedro-cvlab:
  `CUDA_ERROR_ILLEGAL_ADDRESS` then `CUBLAS_STATUS_INTERNAL_ERROR` on the RTX 5080's products, `Xid 31` (MMU fault)
  twice on the RTX 4090 for that process, and one wrong product on the RTX 4090; intermittent, because it needs
  cuBLASLt to win the contest of a tiny product. The cause is read in the code and not yet proven by a run. A held
  replay with the other card's context current is right (6 of 6). The fix is granted to Lane B (a vendor session is
  per thread and device, by the session contract; a case over every ordered pair of CUDA devices). **Open and first
  for the train:** one row with the RTX 5080 alone at b3 read a wrong product 5 of 6, 11 seconds after the faulting
  process, not reproduced in 24 later processes; Lane B repeats it at a and b3 in the 23:20 window.
- **Lane C's `df89a472` (23:00), the zero-extent product, then stopped:** reproduced at the base first (f32 (0, 64)
  by (64, 5) from an empty cache: RTX 4090 exit 136, RTX 5080 `CUBLAS_STATUS_EXECUTION_FAILED`); a product whose m
  or n is 0 has no element and one whose k is 0 is zeros or the activation of the bias, settled in `_matmul`,
  `plan_matmul`, the stacks and the block-scaled call before any widening, body, vendor heuristic or contest;
  `explain_matmul` says "none: ..."; 21 new cases a device from an empty cache, a process each (Mac, RTX 4090 and
  RTX 5080: 21 passed). Read by the manager; with the reviewer for part 5 (one hunk to prove: the problem is now
  built from the operands before widening). `lang/nv/cublaslt.py` is Lane B's from 23:00.
- **The review of Lanes E and F is resumed (23:02)** to end its provisional verdicts by 03:00, against the current
  train tree, so the AMD and Intel backends can ride the last train or be left on their branches by a stated cause.
- **The two-card finding, corrected by its own lane (23:12):** the cause first proposed (one cuBLASLt session a
  thread serving both cards) is not shown: `cublaslt.multiply` on the RTX 4090 and then the RTX 5080 in one thread,
  both orders, at a and b3, gave 20 right products and no Xid. The two `Xid 31` faults on the RTX 4090 (22:50:23 and
  22:52:35) stay unexplained; both were in the first process after an empty cache with both cards visible, so in
  processes that ran the product's tuning contest (a lead put to Lane B, not measured: the contest's own thread and
  the context current on it). The per-device vendor session is still built, as a correctness rule (cuBLASLt binds
  a handle to its device). **The one-card row did not reproduce:** the RTX 5080 alone, 30 processes at a and 30 at
  b3 with a warm cache, 20 and 20 from an empty cache (each ran the contest), 9 more at b3 after a two-card probe:
  109 processes, 0 wrong against NumPy. The original probe compared held calls with the unheld body's own first
  answers, so its "wrong 5 of 6" cannot say which answer was wrong, and that row's state is gone. The train is not
  stopped for it; it is recorded as unexplained. Found on the way: `cache/tuning.py` rewrites the whole tuning file
  from one process's dictionary, so two processes drop each other's winners (it costs contests, not answers);
  granted to Lane B (merge on write under the lock).
- **The clip's review (`reviews/g6-clip.md`, 23:10): FAIL on one finding, with a fix tested by the reviewer.** After
  a raise, where the raising kernel also stores a second, independent tile, the clip holds back the wrong element:
  the raising tile's family stays whole and the other is cut, so one lane holds different elements of the two (on
  Metal 98 of 264 calls differ from the base, which is exact; deterministic). The fix: the pass returns the kernel
  whole where it holds a raise (0 of 264 afterwards; none of the 193 cut kernels of the corpus holds one, so no text
  moves). Passed: separable from the split (the five checks on the clip alone and on `lane-g1/1210`'s head with the
  clip applied), the plan-key premise in 852 calls (Metal, neon, RTX 3090, avx2), every axis the pass must not cut,
  the corpus on five targets in seven launch modes (no text to a refusal; 191 or 192 kernels change at one value,
  none at 100 or 4,096). Smaller: no test asserts a cut happens; `KEYED_THREADS` and the launcher's widths as one
  constant; branches the corpus never takes. Not run: any card for the raise finding. G6 is stopped and every slot
  is in use, so the fix waits for the first free slot (the reviewer of Lane C ends at 01:00); the clip rides the
  last train only with the fix, its test and the reviewer's recheck.
- **c-unit, 22:50 to 23:05 (on `lane-c6/1210`, the carrier of Lane C and its own commits for the last train):**
  - **MXFP4 on `kind::mxf4nvf4.scale_vec::2X.ue8m0` settled, `791f1b70`.** The NaN on Lane C's tree was e8m0 having
    no zero: a 0.0 written or read past the scale tensor's edge converts to 255, e8m0's NaN, and a 2X instruction
    reads two scales a row, so wherever ceil(k / 32) is odd the last step's second scale was NaN and with it every
    element. The all-zero code past an edge (`tiles.py` `zero()`: e8m0's least scale, a zero code) clears it without
    the ring: the review's float64 probe on the RTX 5080 gives 22 BAD of 46 shapes and 19 of 27 scales on Lane C's
    tree with the row, and 0 BAD on the same tree with the zero rule alone and on c-unit's.
  - **The packed staged product, `e3c0a358` (capture) and `876c916a` (bridge):** a tile of packed fp4 codes with no
    scales is read through a byte view and handed to the unit one code a byte, into `kind::f8f6f4`, the instruction
    the base used; the two `fp4-packed` cases pass on the RTX 5080 against the float64 product and assert the
    refusal by name on the RTX 4090 and the Mac. Corpus, 2,319 kernels on six targets: no text differs.
  - **A named refusal the base did not have, kept for today:** a packed tensor pads only its end, so a row of an odd
    count of fp4 codes shares its last byte with the next row and a tile of it is refused at launch by name (the
    codes one a byte in `f4e2m1` run those shapes). What removes it: rows padded to whole bytes in
    `layout/packed.py` (it changes the stored bytes, the NumPy round trip and the kept-launch key; not tonight).
  - Not yet reported: the ring's counters from its timing slot (22:25 to 22:49) at nvfp4 4,096 cubed.
- **NVFP4 at 4,096 cubed on the RTX 5080 is under the yardstick (c-unit's timing slot, 22:25 to 22:49; one launch
  each under Nsight Compute, SM clock 2.66 GHz, not a BEST verdict):**

  | tree | duration | TFLOPS | of cuBLAS bf16's 1.62 ms | first stall | registers | occupancy |
  |---|---|---|---|---|---|---|
  | Lane C `9ff1c20e` | 3,811.6 us | 36.1 | 2.35 | long_scoreboard 8.30 | 162 | 24.8% |
  | c-unit, the ring (codes one a byte, as the bench passes them) | 1,371.9 us | 100.2 | 0.85 | short_scoreboard 0.96 | 238 | 8.3% |
  | c-unit, packed codes (`f4e2m1x2`, words of eight) | 824.8 us | 166.6 | 0.51 | short_scoreboard 3.19 | 156 | 16.5% |

  The ring copies each step's codes and scales ahead asynchronously, which took the first stall off global memory
  (8.30 cycles a warp instruction to 0.39): 2.78 times Lane C's head. What bounds it now: 238 registers hold one
  block a unit; at a step of 128 of k, 222 registers and two blocks, 1,124.6 us. The unit's raw rate is 914 TFLOPS,
  so the kernel is at 11% (18% packed). The board's kb cell agrees (L1_001 kb 1,453.4 us against 3,813.3 us, the
  harness's medians). The twelve problems at small, mid and kb against Lane C's head are the runner's
  (`requests/2120-c6-timing.md`).
- **The gate on b3, the four CUDA devices (23:20): no device slower.** One BEST fit of a against b3 over Thor, the
  RTX 3090, the RTX 5080 and the RTX 4090:

  | device | rounds | faster | slower | equivalent | undecided |
  |---|---|---|---|---|---|
  | Thor | 10 | 10 | 0 | 3 | 11 |
  | RTX 3090 (loki) | 5 | 13 | 0 | 7 | 1 |
  | RTX 5080 | 5 | 14 | 0 | 9 | 1 |
  | RTX 4090 | 5 | 13 | 0 | 1 | 10 |

  `cumsum 16777216` on the two cards of pedro-cvlab is inside the 1% band (RTX 5080 a 165.7 to 166.1 us, b3 164.4 to
  164.8; RTX 4090 a 152.1 to 154.1, b3 150.2 to 151.6). Every call-time row is faster on b3 (`conv 2x4x64` 0.20 of
  a on the RTX 5080, 0.26 on Thor and the RTX 4090; the other ten rows 0.62 to 0.75). Between b2 and b3 no probe
  took another body on any of the four. The panel times and does not check its outputs, so the runner wrote a
  separate check of the panel's products against float64. None of the gate's own processes logged an error or an
  Xid at the two fault times; the kernel log names Lane B's two processes alone. Left for the train: the M4 Pro's
  window (23:15 to 00:15), the harness sessions on b3, the convolution folders.
- **The two-card faults' cause, proven (Lane B, 23:22; a defect of the base, `9c5dd30` has it):** the library's
  tuning contest runs on its own thread (`krn-lib-contest`), and `Dispatcher._atime_all` times every candidate on
  `default_device().stream()`, the session's default card, while the operands stay on the call's card. So the first
  product on a second card that runs the contest launches its candidates on CUDA 0 with the other card's addresses:
  `CUDA_ERROR_ILLEGAL_ADDRESS` and an `Xid 31` on whichever card is CUDA 0, in both orders (2 of 2 processes each,
  from an empty cache), and with the fix (the contest times on the operands' device) 12 of 12 products right and no
  Xid. The fix is granted to Lane B in `lib/lib.py` (`_atime_all`), `lib/candidates.py` (`private`) and the SpMV
  bodies of `lib/lib_ours.py`, with a case over every ordered pair of GPUs of one backend, and an audit of every
  `default_device()` read that operands can reach and every thread krn starts. It needs two cards visible in one
  process, so it is not the one-card row of 22:52:46, which stays unreproduced.
- **The gate's product check (23:18 to 23:23), since the A/B panel times and does not check:** the panel's three
  products and three plans rebuilt and compared with float64, 200 calls a probe, one card visible a process: RTX
  5080 15 processes a side (6,000 calls a probe), RTX 4090 8 a side (3,200): 0 outside the bound on a and on b3, and
  the worst error of each probe equal on the two sides to every printed digit. The harness rerun on Thor (L1_097,
  L1_loss) is done; the convolution folders run on the three hosts (the RTX 3090's side is cut at 2,100 s and
  compared on the examples both sides reached).
- **The review of the NVFP4 lane is final (`reviews/c-c5c.md`, version 10, 23:36): every part TAKE.**
  1. The root rule (`92acbf8e`) with the table fix (`5e34a60d`): nine paths give the same outcome on the RTX 5080,
     RTX 4090, avx2, apple_m4 and neon, every refusal has its four parts, and the corpus sends no kernel from a text
     to a refusal on the six Blackwell rows. Never run on hardware: sm_103a, sm_107a, sm_110a (Thor was not used by
     the review), sm_121a.
  2. Packed operands, 3. the library path (`explain_matmul` names `kind::mxf4nvf4 ... scale_vec::4X ... ue4m3` for
     NVFP4 and `kind::mxf8f6f4 ... 1X ... ue8m0` for the MX formats; 44 of 44 shapes for each of the four formats on
     the RTX 5080: nvfp4 0.00, mxfp4 1.98, mxfp6 1.76, mxfp8 3.47 units), 4. the code rules and five checks.
  5. The review's own C5 findings, all closed; the zero-extent SIGFPE by `df89a472` (its test fails on the old
     source with SIGFPE on the RTX 4090 and exit 1 on the RTX 5080; the problem a product hangs its choice on is
     identical at `5e34a60d` and `df89a472` in 124 printed lines on the Mac and 60 on each card).
  6. The merge of `general.py`: five calls of a scaled product give the same bits (60 of 60), the instruction named.
  7. c-unit's answers: **take `b17bc89c`** (c-unit's merge of `df89a472`; `876c916a` alone lacks the k = 0 fix).
     Both packed staged cases are right on the RTX 5080 (8 of 8 products at 0.00 units); the step-32 case carries
     `kind::f8f6f4` and no conversion to a float; `791f1b70` clears the 2X NaN and the extreme e8m0 scales hold.
  Left open by the review, none blocking: the step-16 packed case converts e2m1 to f16 by the card's own `cvt` and
  runs an f16 `mma`, as the trunk does (**ruled to stand today, named by `explain()`, and put to the owner**:
  whether "never decoded" also forbids the card's own conversion inside a product); the odd-row refusal arrives as
  a launch failure of 257 errors at `sync` and is to be one `TargetError` when the launch is made (c-unit); the
  MXFP4 2X row is in no head yet (c-unit adds it with its test); an MXFP8 product recorded in a device graph takes
  its scales as one band, so extreme e8m0 scales come out non-finite there (three rows on every device; no test, no
  refusal; Lane C's file, not fixed today); a bias epilogue called with `bias=None` is accepted, as at the base;
  README lines 191, 203, 212 and 220 still state what the root removed (the manager's, at the merge).
- **G6 is resumed (23:37) for the clip's fix** on a branch cut from `7935eb09`, hand-in 01:45, recheck by 03:00.
- **The gate's M4 Pro part is in (window opened 23:15):** the panel of a against b3, 7 recorded rounds: 6 cells
  faster, 0 slower, 10 undecided (124 processes left out under 90% of their cell's top clock); the fit over all
  five timing devices reads "no device slower". A reviewer's probes ran on the Mac in rounds 1 to 3 (a slip, told
  to it); the fit on rounds 4 to 7 alone gives 3 faster, 0 slower. Call time on the Mac: `conv 2x4x64` a 143.70 us,
  b 207.50, b3 35.45. Correctness of b3 on the Mac's two places: 659 passed, 0 failed, no outcome differs from a.
- **Found by the gate on Thor, not the train's:** side a (the trunk before this train) returns 12 wrong loss rows
  on sm_110a (`L1_098 kl_div_loss`, `L1_099 triplet_margin_loss`, `L1_095 cross_entropy_loss` in mxfp8: errors of
  0.05 to 1.0), where b3 returns 1e-7 to 1e-6 as every side does on the RTX 5080 and RTX 3090. The runner repeats
  the session once with side a first; which commit closes it is not looked for yet.
- **The AMD and Intel lanes' review, interim (`reviews/ef-backends.md`):** Lane E (R9700) PASS WITH FIXES: 153 of
  235 trunk cases pass, 81 named refusals (74 math rows with no AMD row, 7 kernels that can raise), no wrong answer
  or crash. Lane F (Arc B70) PASS WITH FIXES: 221 of 235, 13 named refusals (9 bf16, 4 SPIR-V backend stops). Both
  on the last train: yes, on four conditions, ruled: (1) the NVFP4 carrier merges first, since without the root
  rule the two devices would decode f4 and f6; (2) the short fix lists, which the manager applies on the two
  branches (class names `COMGR`, `IPVersion`, `PCIAddress`, `PCISpeed`, `PCIProperties`; the reason of one cast in
  each backend; the hardware report reads the HIP binding; `_build_device` turns a device class's `TypeError` into
  an unlaunched device and its stale message is made true); (3) the reviewer's merge resolutions (four additive
  conflicts); (4) a refusal whose list of targets gains `gfx1201` or `xe2_hpg` is not a changed text. Each lane
  merges last, as its own merge commit. **Left, not tonight:** every `pyproject.toml` edit (the `amd` extra becomes
  llvmlite alone, `intel` gains llvmlite; neither backend needs hip-python, amdsmi, pyzes or openvino) with the
  remedy texts that follow it, since no lock moves while a train's gate runs; the R9700's raise path (`nvvm/
  record.py` takes a flat `ptr` where AMD passes `ptr addrspace(5)`; with it and E's error-buffer path 88 pass);
  ocml's link (74 math refusals); the B70 probe in a child process (the Intel driver segfaults `zeInit` under a
  `ZE_AFFINITY_MASK` that names no device, a vendor bug to file).
- **Lane B's audit (23:30):** every default-device read reachable with operands now takes the operands' device
  (`_atime_all`, `OperationOperands.private`, the SpMV bodies), and a vendor session is keyed by device. Left and
  named: `data/columns.py` `new_column` and `math/core/jnjnp_zeros.py` read the default device inside a
  `with device:`; the contest thread runs outside the caller's `configure(...)` scope (a copied context would also
  carry the caller's stream, so it waits for a form that carries settings alone).
- **The AMD and Intel branches carry the review's BEFORE fixes (00:17 Friday):** `lane-e/1210` at `d093dc1c`,
  `lane-f/1210` at `01ace23c`, each after the five checks in its worktree and through the hook. The reviewer's
  final (03:00) judges these heads on the R9700, the B70, the RTX 3090 and the CPU, and their merge.
- **Lane B's review, Part 3 (final 00:30 Friday, `reviews/b-b1-fixes.md` and `reviews/b-conv.md`):** `b9266381`,
  `412bf351`, `c063faee`, `f50dfe60` and `5f7f4317` PASS. Measured: 0 wrong in 1,000,000 allocating calls against
  NumPy on the RTX 3090, 303,750 threaded checks, the context matrix of 19,361 checks on the Mac and loki; the
  corpus (13,812 texts) moves only in three test kernels' line numbers. Findings, all sent to the lane for 02:30:
  no test pins `Context.current` (four mutants pass the committed file); `_kept_own` reads "kept own" from a log
  window that a remembered contest leaves empty; the spares have no committed test; `_free_spares` raises
  `dictionary changed size during iteration` under threads and memory pressure (0.07 to 0.14% of calls, older
  than the lane); and a half-type `Conv(padding=1)` first call holds 19.3 GB of a 24 GB RTX 3090 at a 64 MiB output
  during its contest (0.84 GB at 4 MiB, 10.8 at 16, about 5 at 128), which `c8213167` is meant to bound and has to
  show. The reviewer goes on with Part 4 (`c820a52e`, `c8213167`, the two-card fix, sessions by device, the
  tuning file, the merge's conflicts), final 03:45.
- **c-unit's `14043b79` (00:23):** the MXFP4 row at NVFP4's rate (`kind::mxf4nvf4 scale_vec::2X`, e8m0 scales), an
  odd row of packed codes refused once when the launch is planned (a `TargetError` of four parts; two lines in
  `runtime/launcher.py`, granted after the fact), the IL review's two fixes (the ring reserves the block-scaled
  scratch; `ops.Words` is pure), the step-16 route named by `explain()`, and the README's three sentences made true.
