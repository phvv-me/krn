# [~] Leaderboard campaigns: the live list {#board-campaigns}

**From the owner, 2026-11-27.** "We need to keep track of our benchmarking and leaderboard. Running it for fp4/8/16/32
on all devices." This page records every campaign that feeds the leaderboard: what ran where, at which number types,
where its records are, and what is left. Run `mb run python -m kbench.report best --folders <receipt-directory> --out <report.md>` from the workspace root after the matched processes finish. It writes the fit and version standings in the requested report. Matching fits appear on the corresponding example result. The default `kbench.report` command generates the pages in `docs/benchmarks/`. The manager updates this file as each campaign moves.

The [December 2 placement and portability log](../../docs/leaderboard-bugs.md) tracks the Mac and Miyabi runs, the eligible comparisons and the failures that need replay.

## Operations, cases and systems {#leaderboard-cases}

Choose an operation, then a case with a specific input rank, axis, output and shape recipe. A case has one result across all runs. [leaderboard.toml](../../tests/bench/leaderboard.toml) sets the formats, input sizes and system targets. The current defaults give 49 cells per applicable target. A vector and an N×N matrix have independent ladders even at N=1. A fixed code-space test runs its actual format and full input space. Hashing accepts integer words. Each new system or case extends the same leaderboard.

The initial systems are M4 Pro (CPU and Metal GPU), GH200 (Grace CPU, whole Hopper and named MIG profiles), RTX 5080, RTX 4090, RTX 3090, H100 and GB10. Each NVIDIA GPU system beyond GH200 currently has a GPU target. The registry accepts additional systems and targets. An inaccessible system retains pending cells. There is no standalone Neural Engine column. A future cooperative CPU/GPU/ANE route needs instrumentation that identifies where the work ran; an Apple GPU launch alone cannot establish ANE placement. Each measured MIG profile gets its own results in the GH200 section. The selected profile determines the matched whole-GPU comparison.

KernelBench level 1 distinguishes matrix–matrix multiplication from matrix–vector multiplication. Its task 23 applies softmax across the columns of each row. The vector case applies it across the single vector. Tasks 33–40 return normalized tensors, including task 37, which divides by the Frobenius norm. Our Norm cases return magnitudes. L1 and Euclidean norms reduce a vector to a scalar or a matrix to one value per row. The whole-matrix Frobenius case reduces both axes to a scalar. Layer and RMS normalization have vector and row-wise matrix variants alongside the upstream-shaped cases. Preserve the upstream definitions when a generalized case changes input rank or returns a different shape. [KernelBench level 1](https://github.com/ScalingIntelligence/KernelBench/tree/main/KernelBench/level1) · [Softmax](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/23_Softmax.py) · [Frobenius normalization](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/37_FrobeniusNorm_.py)

The formats in order are MXFP4 E2M1, NVFP4 E2M1, MXFP6 E2M3, MXFP8 E4M3, FP16, BF16 and FP32. MX stores an E8M0 scale per 32 lanes. NVFP4 uses an E4M3 scale per 16 and an FP32 tensor scale. Vector addition reads packed codes and scale operands on the measured device, decodes in software, and returns FP32 for the scaled lanes. Its plain lanes return the input dtype. Quantization runs before timing. A native block-scaled matrix instruction is a different implementation and needs its own receipt. [OCP MX specification, Table 1](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [NVIDIA NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)

```sh
mb run --env krn pytest krn/krn.py/tests/bench --bench-operation=Softmax
mb run --env krn pytest krn/krn.py/tests/bench/GM_01_vector_add
mb run --env krn krn-leaderboard
mb run --env krn python -m kbench.report leaderboard
```

Plain pytest selects krn and the locally discovered devices, then applies each case’s format and size recipe. The full sweep uses a fresh pytest process per problem. Local runs save their receipts and refresh the example results automatically. Use `--bench-size=auto` for the older small-and-timed size selection. Add `--collect-only` to see the cases without launching a kernel, `-m "float32 and size_10"` to run one format and rung, or `--bench-places=neon` to select one device. Mainboard owns host and allocation selection. The index counts current-version correct timings over all defined cells in each system. An operation links to its cases and each case lists the actual target, timing or recorded reason. Archived and new receipts with matching example, dtype, size and device feed the same page. [Coverage and matched GH200 timings](../../evidence/bench/leaderboard/README.md)

Each version keeps its existing `@setup` function with `data`, `bench` and `device`. The common manifest describes the data and the oracle checks the output. For a vector of ones, declare `decade_axes = ["n"]` at the top of `common.toml`, then put `shape = ["n"]`, `dtype = "float32"` and `distribution = "ones"` in its input table. Uniform and normal inputs use the problem seed. A matrix product declares `decade_axes = ["m", "k", "n"]`. Every named axis takes the **same** extent at each rung. Other dimensions retain the manifest's base values. An empty vector is a separate correctness case, declared as `[sizes.empty]` with `n = 0` and selected with `--bench-size=empty`.

The default 180-second limit covers the entire measurement series and is configurable with `--bench-run-seconds`. The run estimates input and output storage before drawing data. A case above the memory budget gets a `capacity` receipt and a pytest skip. An allocator raising `MemoryError` produces a separate reason in the same category. Timeouts and wrong answers remain failures. Unknown shape constraints and unimplemented formats get specific skip reasons. Integer hash inputs and exhaustive code-space tests keep their original contracts. Report them separately when interpreting overall coverage. A tiny 1×1 kernel mostly measures dispatch. For MIG comparisons, match the shape, format, source, seed, timing protocol and process replicate, then inspect both medians and conditions. A single pair is descriptive.

### December 2 pilot

The initial pilot had recipes for 79 of 176 problems. All 176 now declare the dimensions of each decimal size. The pilot recorded refusals for inapplicable floating formats. Fixed-format cases now run their native inputs. Vector addition passed all 49 cells on each of the M4 Pro CPU and GPU. The four scaled rows use software decoding. In square matmul, FP16, BF16 and FP32 passed at side lengths 1, 10 and 100 on both devices. Each rejected the million-square inputs before allocation, estimating 12 TB for the FP32 shape. Square matmul now reads all four packed forms and their scales on device. Both panel decodes and the prepared product are timed together. The FP64 oracle checks the rounded inputs. [Vector receipts](../../evidence/bench/leaderboard/local/) · [Matrix receipts, including the original BF16 refusal](../../evidence/bench/leaderboard/matrix/)

Miyabi jobs 4362885 (Hopper MIG) and 4362900 (whole Hopper) request the same vector case, seed and protocol. Job 4363128 covers the Grace CPU. The scheduler determines the actual MIG profile. The report shows a separate latency ratio for every profile with a matching whole-GPU measurement. Use `--mig-profile` to select one. Named shapes, including the published attention presets, qualify under the same matching rules as grid shapes. The GB10 on gold was 96% utilized during the survey. ANE-only execution has not been demonstrated for vector addition.

The full M4 CPU and GPU sweep is running through the same per-example results. The GH200 whole-device and Grace sweep is job 4364009 in `short-g`. The eight disjoint parts of `krn-leaderboard-mig-c59b2ba3` cover every example on the MIG queue. The batch needs separate allocations because each has a 30-minute wall limit. Each receipt retains its measured profile. These jobs were submitted before the updated grayscale kernel was verified locally.

Grayscale now reads all seven input formats. Its four block-scaled versions decode the packed RGB channel stream on the measured device and compute luma in FP32. All 98 local cells passed. The block scan at 100,000 blocks passed on the M4 CPU with the longer timing budget. The one-million-block CPU cell still timed out in the full 180-second series. [Grayscale](../../evidence/bench/leaderboard/examples/GM_04_grayscale/GM_04_grayscale.md) · [Block scan](../../evidence/bench/leaderboard/examples/C2_block_handoff/C2_block_handoff.md)

The symmetric and upper/lower triangular cases now build the structure of both inputs before timing, as the upstream tasks do. The original dense-input receipts retain input revision 1; the corrected recipes record revision 2. At size 10 the 11 added rank and axis cases passed all 154 format/target checks on the M4 CPU and GPU. Vector softmax also passed all 98 M4 cells through a million elements. The three corrected structured matrix products passed their size-10 checks on CPU and Metal. Miyabi job 4364481 requests the new axis cases on Hopper MIG. [Symmetric operands](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/13_Matmul_for_symmetric_matrices.py) · [Upper triangular operands](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/14_Matmul_for_upper_triangular_matrices.py) · [Lower triangular operands](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level1/15_Matmul_for_lower_triangular_matrices.py)

### GH200 replays for the December 3 fixes

The December 4 matrix-product replay also needs the FP16, BF16 and FP32 nvmath reference for
the product family and transposed A. The three cuBLASLt entries share plan construction and
retain the output dtype of each case. Confirm the structured and vector Triton and Helion
entries on Hopper, and check a zero contraction on both Grace and Hopper. The local replay
and SM90 assembly are recorded in the [bug register](../../docs/leaderboard-bugs.md#matrix-products-and-pytest-collection-on-december-4).

The 191-case checkout assigns projected prefill to shard 17 of 32, causal projected
prefill to shard 18, FlashAttention prefill to shard 30 and Flash Decoding to shard 31.
These indices follow the current case list. Select a case by name when replaying it directly.
The live batch reserves one GPU slot and 60 GB of host RAM in `short-g` for Grace
and whole Hopper, or one slot and 16 GB in `debug-mig`. PBS accepted the four
shards in both queues on December 4.

| Case | Shard | Whole GPU and Grace | MIG |
|---|---:|---:|---:|
| Projected prefill | 17 | 4385961 | 4385962 |
| Causal projected prefill | 18 | 4386003 | 4386011 |
| FlashAttention prefill | 30 | 4386017 | 4386020 |
| Flash Decoding | 31 | 4386022 | 4386025 |

A separate projection run (4386016) checked the two projected prefill cases at 1
and 10 tokens on Grace and Hopper MIG `1g.24gb`. At hidden width 2,048, all 32
FP16, BF16, FP32 and MXFP8 cells passed their oracles. The first three completed
receipts from shard 17 recorded 49 correct cells and eight capacity limits on
`2g.24gb`. Each profile has a separate target in the same leaderboard.
[Live estimate](../../evidence/bench/leaderboard/resident-projection/miyabi-live-estimate.log) ·
[Projected prefill receipts](../../evidence/bench/leaderboard/resident-projection/gh200-pilot/) ·
[Current coverage](../../evidence/bench/leaderboard/README.md#current-cells-by-target)

On December 4, interactive job 4386079 ran on an unpartitioned 120 GB GH200.
Flash Decoding passed all 28 eligible cells on both whole Hopper and MIG `2g.24gb`
(four formats, seven cache lengths through one million). FlashAttention prefill passed
20 cells on each through 10,000 tokens. At 100,000 and one million tokens all eight
MIG prefill cells reached a time limit. Whole-GPU prefill at those lengths remains open.
On `2g.24gb`, raising the first-call budget to 120 seconds let the 100,000-token FP16
case complete its first call in 17.9 seconds and pass the oracle (maximum 0.50 ULP).
Its timing series exceeded 180 seconds. This diagnostic contributes no ranked timing.
[100,000-token replay](../../evidence/bench/leaderboard/resident-projection/prefill-100k-mig/)
Unmasked and causal projected prefill each passed 16 cells per placement through
1,000 tokens. On MIG each also recorded four timeouts and eight host-memory limits
at the remaining rungs. These are numerical and coverage checks from one campaign.
Replicate matched whole-GPU and MIG runs to estimate a performance difference.
[Whole-GPU receipts and pytest log](../../evidence/bench/leaderboard/resident-projection/whole-4386079/) ·
[MIG prefill](../../evidence/bench/leaderboard/gh200/r1/30-of-32/mig/) ·
[Million-token replays](../../evidence/bench/leaderboard/resident-projection/prefill-million-mig/) ·
[MIG decoding](../../evidence/bench/leaderboard/gh200/r1/31-of-32/mig/)

The original-dtype sweep selects every case at extent 10 or its declared fixed size:
`-m 'native and native_dtype and (size_10 or fixed_size)'`. Pytest collected 191
cases. The first whole-GPU allocation recorded 147 correct on Hopper and 141 on
Grace, with five CPU capability exclusions. A separate activated Mainboard replay
verified the depthwise convolution. The follow-up runs outstanding folders in
independent pytest sessions on the same two targets. This checks one point per
case; the format and size grid retains its own results.
[Selection](../../evidence/bench/leaderboard/resident-projection/coverage-selection.log) ·
[First allocation](../../evidence/bench/leaderboard/resident-projection/whole-coverage-4386079/run.log) ·
[Depthwise replay](../../evidence/bench/leaderboard/resident-projection/whole-conv-4386079/)

After the follow-up, 163 of the 191 original-dtype checks passed on whole Hopper.
All 28 outstanding cases were convolutions. Grace recorded 152 passes, five hardware
capability exclusions, five timeouts and 29 outstanding convolutions. Three timed-out
convolutions on Grace passed the independent oracle before the measurement series
expired. A second whole-GPU allocation (4386938) ran all 28 remaining cells.
Twenty-seven passed. FP32 transposed convolution case 71 exceeded its tolerance,
bringing the original-dtype check to 190 correct and one failed across 191 cases.
The same allocation passed all 33 compact FP32 convolution presets on Grace.
[Receipts audit](../../evidence/bench/leaderboard/resident-projection/coverage-audit.log) ·
[Follow-up log](../../evidence/bench/leaderboard/resident-projection/whole-coverage-followup/run.log) ·
[Whole-Hopper and compact Grace receipts](../../evidence/bench/leaderboard/resident-projection/whole-conv-completion/) ·
[Combined counts](../../evidence/bench/leaderboard/resident-projection/coverage-completion-audit.log)

After excluding the inaccurate cuDNN algorithm, all 35 original-dtype
convolution and pointwise/depthwise cases that depend on that code passed on
whole Hopper. The current source and input revisions now have **191 of 191**
correct whole-Hopper cases at extent 10 or their declared fixed size. Grace has
151 correct, five GPU-instruction exclusions and 35 awaiting current receipts
at those sizes. All 33 compact FP32 convolution presets passed on Grace with
the fix. On Hopper MIG, the original failing case and all 33 compact cases
passed. The duplicate whole-GPU retry was cancelled after verification.
[Current-source audit](../../evidence/bench/leaderboard/resident-projection/native-cases-current.log) ·
[Full GPU and Grace](../../evidence/bench/leaderboard/resident-projection/whole-conv-fixed/) ·
[MIG](../../evidence/bench/leaderboard/resident-projection/conv71-mig-fixed/)

A separate Hopper MIG `2g.24gb` run used the manifests' compact FP32 presets to
check 33 convolutions, six pooling cases and seven normalizations. All 46 passed.
At grid extent 10, these convolutions retain their published channels and spatial
extents and change the batch size. The larger grid cells still need their own receipts.
[Compact spatial cases](../../evidence/bench/leaderboard/resident-projection/mig-spatial-small/) ·
[Pytest output](../../evidence/bench/leaderboard/resident-projection/mig-spatial-small.log)

Flash Decoding also passed all four eligible formats at all seven cache lengths on
the M4 Pro CPU and GPU, Gold's GB10 CPU and Purple's RTX A5000.
A fresh M4 run passed all 56 decoding cells, 32 prefill cells through 1,000
tokens and 48 projected block cells through 100 tokens across CPU and GPU.
All 16 KernelBench SDPA cells at lengths 1 and 10 also passed on those targets.
Both projected variants passed all 32 cells through 1,000 tokens on each of
whole Hopper, Grace and Hopper `1g.24gb` using the same current implementation.
[M4 receipts](../../evidence/bench/leaderboard/resident-projection/mac-grid-refresh/runs/) ·
[MIG projection receipts](../../evidence/bench/leaderboard/resident-projection/mig-projected-refresh/) ·
[Grace and whole-Hopper projection receipts](../../evidence/bench/leaderboard/resident-projection/whole-projected-refresh/)

[Expanded jobs for each attention case](../../evidence/bench/leaderboard/causal-projection/miyabi-declaration.json) ·
[Offline Hopper projection and attention builds](../../evidence/bench/leaderboard/causal-projection/bf16-sm90a.json) ·
[Mainboard batch](../../tests/hardware/miyabi.toml) · [Decoding receipts per target](../../evidence/bench/leaderboard/matrix-item-bounds/checks.log) · [Bulk copy](../../evidence/bench/leaderboard/examples/M3_bulk_copy_tma/M3_bulk_copy_tma.md)

### GH200 competitor compatibility on December 4

Every competitor language of the `bench` environment ran at small on a quarter GH200 (debug-mig, `1g.24gb` and
`2g.24gb`) and on Grace, over 180 of the 191 cases; the other 11 are `axis_operations`, a new folder with krn versions
only. Julia and Mojo ran their eight folders each at every float32 size class. At the latest row of each case, language
and type, Hopper holds 1,100 `correct`, 2 `loose` and 4 `timed` rows over all 180 cases and 18 languages, and no
`failed` or `timeout`. The 77 `unsupported` and 48 `skipped` rows each name their reason: sub-byte types without native
support, QuACK's 128-bit rows, FlashAttention 2's missing wheel, a CPU place for a GPU language.
[Bug register](../../docs/leaderboard-bugs.md#gh200-competitor-environments-and-fp8-reporting-on-december-4)

Closed on the way, each checked on the GH200: cuTile and TileLang through one CUDA 13.4 compiling side, which also keeps
Warp's PTX within the driver's (jobs 4390590, 4390990, 4391136); Warp from conda-forge in place of a wheel that needs
glibc 2.35; Julia and Mojo for aarch64, Julia's zstd held until mainboard narrows its loader path and Mojo's binaries in
the user's cache (4390578, 4390484); FlashAttention 3 from PyTorch's index; the float16 and bfloat16 attention
tolerances, set from a model of a flash kernel's rounding (4390744, 4390995); erfinv's NaN in e4m3fn (4390687);
QuACK's row width refusal and crc32 under torch_compile (4390989, 4390744); Numba's place and JAX's preallocation.

Left, by cause:

- Autotuned versions tune in their first call, so a board part needs an unrecorded fill session before its recorded
  one. Run in one job, every recorded `helion_autotune`, `triton_autotune` and `torch_compile` row of the eight L1
  folders is `correct` (jobs 4391072 and 4391136); since mainboard keeps the caches between PBS jobs, a fill in an
  earlier job serves too (jobs 4391738 and 4391791).
- No install, each a named refusal in its folders: FlashAttention 2 (x86-64 wheels for CPython 3.13 and torch 2.8 at
  most), Taichi (no Python 3.14 or aarch64 wheel), Tilus (`import tilus` fails on Python 3.14, upstream row N7; its
  version in `GM_01_vector_add` is written), MLX (CUDA wheels need glibc 2.35, conda-forge's Linux builds are CPU-only).
- Warp chose PTX by its build's CUDA rather than the NVRTC it loaded (upstream row N6).

Closed on December 5: float4 sessions exit 0 with `unsupported` rows (jobs 4391328 and 4391329); one competitor whose
import raises no longer stops a session (kbench continues past collection errors); mainboard's job loader path holds
only the environment's C++ runtime, so Julia runs in both the Julia and the `bench` environments without a zstd pin
(jobs 4391436 and 4391480); mainboard keeps Triton's and Inductor's caches in the prefix between PBS jobs (item 12).
The whole-node board is [board 9](#board-9).

### Outstanding operation coverage

- Extend applicable axis operations to column reductions with an independent whole-axis reference. Retain reduction order and memory layout in each case identity.
- Add the transposed-B and transposed-both matmul variants from KernelBench tasks 17–18. Preserve the asymmetric dimensions of rectangular, tall/skinny and long/short inner products when comparing shape recipes.
- Add measured packed implementations to the remaining ordinary numerical cases and matching competitor versions. The current Norm, Softmax and Normalization case pages expose gaps by target and format.
- Run the new rank cases on the other systems as allocations and hardware return. Require replicated comparisons before claiming a GH200 performance improvement.

## The aim {#board-aim}
The owner, 2026-12-05: "We are doing 777 mode (7 input sizes, 7 devices, 7 types) and krn must be the fastest in 70%
of cells or more." A cell is one problem, input size and type on one device, every one of the seven sizes of
`tests/bench/leaderboard.toml` (1 to 10⁶) counted, at its seven formats (MXFP4, NVFP4, MXFP6, MXFP8, float16, bfloat16,
float32) or the fixed type a problem declares; krn wins it when its best correct row (written or library) is the
fastest correct row on the steady series, with no tolerance band, and BEST decides it. The aim is that krn wins at least
70% of the cells. This replaces the reading of 2026-11-30 ("What I wanted is to aim to have 70% of the examples where
krn is fastest in every device"), which took each machine, problem and type at its largest size class alone.
**Raised to 80%, December 9.** The owner: "Interesting, so we need to focus on beating torch at least, which is
relying on cublas and the basic libs... can't we read some of the torch implementation with subagents to see what is
needed to improve in general? My goal is krn be fastest in 80% of the examples for the 777 leaderboard." Torch is the
fastest row other than krn's in 196 of the RTX 5080's 324 cells and 235 of the RTX 4090's 311 (board 6), and 192 of
the GH200's 318 (board 9), Triton next; four studies of torch's own implementation by family follow
(#board-torch).

SIMT first (owner, 2026-12-08, CONTRIBUTING rule 56): the share counts the cells of the SIMT places, the GPUs. A CPU
place (Grace, the M4 Pro's CPU) is the reference device: its rows are still written by every board, so that a wrong
result or a missing row there shows, and they are read apart from the share. It is no longer tuned, so its launch
floor, its products against a threaded BLAS and its fan-out are recorded and not worked on.

Board 9's first round, partial at 17:30 JST on December 5 (session medians, which direct work and are not BEST): of the
cells another language also ran, krn was the fastest in 114 of 437 on the whole Hopper (26%) and 17 of 178 on Grace
(10%). The share is flat across the sizes on the Hopper (19 to 29% from 1 to 10⁶), so the losses are not one size's.
On the Hopper, torch takes 126 of the lost cells, nvmath 71 (the matrix products, 37 of them with no krn row yet),
Triton 35 and Mojo 29; `E_functions` alone loses 83 (torch at about half krn's time). On Grace NumPy wins nearly every
cell, by a median of 10 to 60 times. About 1,900 further cells a place have only a krn row so far, most of them
problems whose competitor shards are still queued.

The reading above, and every share of board 9 quoted before December 6 at 17:00 (the 21.7% of the Hopper and 8.4% of
Grace among them), ranked `median_ns`, the isolated call's latency, flushed and synchronized before each sample, where
BEST and every comparison rank the steady series (`steady_median_ns`, `kbench.report.best`) and count only `correct`
rows. Read again at 17:00 JST on December 6 on the steady series, with more of the first round fetched (the newest row
of each cell and language, krn against nvmath alone where nvmath has a row): krn is the fastest in 123 of 621 contested
cells on the Hopper (19.8%, median krn time over the fastest 1.70) and 21 of 210 on Grace (10.0%, median 28.7 times).
By size on the Hopper, 13.4, 20.0, 17.1, 18.0, 15.5, 23.9 and 21.1% from 1 to 10⁶, with medians of 2.14, 1.96, 1.39,
1.33, 1.67, 2.21 and 2.66, torch the usual winner: the small sizes lose to the host floor (a library call's floor is
four to five times torch's, [anatomy](anatomy.md#anatomy-general-call)) and the large ones to device work. On Grace
krn wins none at 1 and 10 and 5% at 100 (NumPy faster by a median of 130, 86 and 71 times), 6 and 17% at 10³ and 10⁴,
and 25 and 43% at 10⁵ and 10⁶. 156 of the Hopper's contested cells have no correct krn row yet, 152 of them in krn
shards still queued (L1_matmul 88, L1_convolution 33, M1_async_copy_pipeline 21, S3_matmul_2_4 10); N3's two at 10⁶
rows were refused a grid of a million blocks along y on December 4 at 19:10 UTC, 21 minutes before the grid pass
that folds such a grid onto x entered the tree, and `krn-board9-gh200-v2-krn-n3` measures them again.

That reading's SQL took krn's side as the `krn` language alone and left out `krn_library`, which BEST counts as
krn's (`languages.is_ours`). `kbench report triage` (anatomy tool 15) reads BEST's own rows and sides from the medians
of each cell's processes: on the same rows krn holds 135 of 613 contested Hopper cells (22.0%, median krn time over
the rival 1.40) and 21 of 210 on Grace (10.0%, 28.7). By rung on the Hopper 27, 24, 19, 21, 15, 24 and 19%, on Grace
3, 0, 5, 6, 17, 25 and 46%. 254 of the Hopper's 478 lost cells are floor-bound, krn's time within 1.25 times its time
at the smallest size: krn's median 27.5 µs there against the rival's 11.2, Torch's in most, so the launch path
decides more than half of the losses ([anatomy, the host floor by module](anatomy.md#anatomy-host-floor)). The
examples losing most are E1's four functions (21 of 21 cells each, floor-bound in all), L1_023 softmax (15 of 15),
five of the L1 products against nvmath (11 to 15 cells each, mostly floor-bound) and L1_040 layer norm (9 of 9).

## The board as a tree {#board-tree}

The owner, 2026-12-10: "we dont need to be running everything to find out the issues, try mapping out the leaderboard
like a tree of priorities from more general problems into more specific ones. For examples, we dont want to be checking
airy and bessel right now."

The folders of `tests/bench` hang from the mechanism each one exercises. A node's mechanism is used by every node under
it, so a cause found at a node closes cells in all of them, and a cell is not diagnosed at a leaf while one of its
ancestors still loses. The count beside a folder is its problems where it holds more than one.

| Node | Mechanism | Folders | Probe |
| --- | --- | --- | --- |
| **0.1** the call | the launch floor, held launches, the library's dispatch: every folder's cells at 1 to 1,000 values, four of the seven sizes | all | `GM_01_vector_add` at 1 and 100 values, the call probes of `tests/hardware/ab/` |
| **0.2** memory traffic | how a tile is loaded and stored (one vector access and one check a tile), the copy, the cache hint: the memory-bound cells at 10⁵ and 10⁶ | all | `GM_01_vector_add` and `GM_07_transpose` at 10⁶ |
| **1.1** maps | one output element from one input element | `GM_01`, `GM_04_grayscale`, `L1_activations` (11), `L1_026_gelu`, `L1_088`, `E_functions` (29) | `L1_activations` |
| **1.2** reductions | a row or a tensor folded to one value | `GM_05`, `L1_047`, `L1_reduction` (20), `axis_operations` (11), `N3` | `L1_047_sum_over_a_dimension` |
| **1.2.1** normalized rows | a reduction, then a map by its result | `L1_023_softmax`, `L1_024_log_softmax`, `L1_040_layernorm`, `L1_normalization` (7), `L1_loss` (60) | `L1_023_softmax` |
| **1.3** scans | a carry along a row and across blocks | `GM_02`, `L1_089_cumsum`, `L1_scan` (21), `R1`, `C2_block_handoff` | `GM_02_prefix_sum` |
| **1.4** products | the matrix unit and its operand layouts | `L1_001`, `L1_016`, `L1_matmul` (127), `M1_matmul_f64`, `S3_matmul_2_4`, `B1_nvfp4_gemv`, `LA1` | `L1_001_square_matmul` |
| **1.5** windows | a stencil over neighbours | `GM_06_conv1d`, `L1_087`, `L1_086`, `L1_convolution` (117), `L1_pooling` (42) | `GM_06_conv1d`, then `L1_087_conv_pointwise2d` |
| **1.6** staged copies | an asynchronous copy, its ring and its barrier | `M1_async_copy_pipeline`, `M2`, `M3`, `C3`, `C4` | `M1_async_copy_pipeline` |
| **1.7** scatter | atomics and contention | `GM_03_histogram`, `A1`, `H2_hash` (7) | `GM_03_histogram` |
| **2** compositions | attention: 1.6, 1.4 and 1.2.1 together | `L1_097`, `flash_attention` (2), `attention_block` (2) | `L1_097_scaled_dot_product_attention` |
| **3** leaves | one function or one rule, shared with nothing below it | each function of `E_functions` (airy, bessel, gamma and the rest), the `F` folders (conversions, NaN, signed zero, subnormals, integer rules, packed words, the fp8, fp6 and fp4 codes), `N2`, `N4`, `N5`, `P1`, `U1`, `H1`, `G2`, `C1` | none: not run until its parent holds |

How the tree is worked:

1. **Top down.** A node is opened when its parent holds on that device or has an owner working it. A leaf is not
   measured, profiled or re-run to look for causes: airy and bessel wait for 1.1.
2. **One probe a node.** A node is measured through its probe at three sizes (10, 1,000 and 10⁶ values: the floor, the
   turn, the device's work) and two types, not through its family. The family runs once the probe closes, to count.
3. **Reach decides the order.** Among open nodes the next is the one with the most lost cells under it on the device.
   The GH200's GPU line read again from the lake on December 10 (boards 19 to 9, `board_share.py` and the same rule
   in SQL, agreeing to the cell): 1,433 of 1,626 cells held within 1.43 times the fastest other (88.1%), **193 lost**,
   and 1,171 (72.0%) where krn is the fastest with no band, which is the aim's own rule (80% is 1,301). The 175 this
   roadmap carried on December 9 was the sum of its family table, which left 18 cells unnamed. Every krn row behind
   the line is of December 6 to 8, older than the base of December 10. The 193 by node:

   | Node | Lost | What the rows show |
   | --- | --- | --- |
   | 0.1 the call | 79 | floor-bound: krn's time within 1.25 times its own time at the smallest size. Log softmax, softmax, the layer norm, the sums, the cumsums, the gelus, the small products: krn's float32 call reads 5.8 to 6.2 us where Julia's and Mojo's read 1.7 to 2.1 |
   | 0.2, 1.6 and 2, pipelines and attention | 56 | the gap widens with size: M1 2.0 to 2.2 times up to 10³ and 5.5 to 11.1 from 10⁴; flash decode 1.1 to 14.6; the prefills 7.7 to 249 |
   | 1.5 windows | 22 | a constant factor: 1-D and 2-D pooling 3.5 to 4.9 times at every size that ran; six cells have no correct krn row (four transposed 3-D convolutions, a dilated 1-D one, one projected prefill) |
   | 1.2.1 normalized rows | 15 | the L1 and L2 norms only at 10⁴ (4.0 and 3.6 times), softmax's three, N3 at 10⁵ and 10⁶ |
   | 1.3 scans | 10 | GM_02 at 10⁵ and 10⁶, where a scan crosses blocks (3.5 and 3.8 times); the masked, reversed and exclusive cumsums |
   | 1.4 products | 5 | 2:4 sparse at 10⁴ (28.6 times torch), small k, the diagonal |
   | others | 6 | crc32 at 10² to 10⁴, the block hand-off at 10⁵ and 10⁶, a matrix by a scalar |

   None is a leaf's. The list, a cell a row, is in the lake under `evidence/bench/lanes-1210/g/`.

   Causes as they stood at 17:30 on December 10, each marked measured on the card or read from the code and the
   stored rows, with what it waits for. A cause read from code is a lead, not yet a cause by this page's own rule.

   | Node | Cells | Cause | Measured? | Waits for |
   | --- | --- | --- | --- | --- |
   | 0.1, leaders at 10 to 18 µs (torch 29, Triton 17, torch_compile 7, nvmath 5) | 58 | krn's call runs several launches, allocations and the General dispatch where the leader runs one: 18.5 µs against torch's 10.6 at the median, 44.2 against Triton's 18.0 | the times are the board's; the split of a call is not measured on Grace | held calls (Lane B, in review), then the profile of six calls on Grace (`requests/1723-b-gh200-floor.md`) |
   | 0.1, leaders at a native launch (Mojo 18, Julia 3) | 21 | krn's Python around one launch: 5.8 to 6.5 µs against 1.7 to 2.4; both leaders launch the whole kernel every call (read by Lane A) | times measured; the path's parts not | a shorter launch path, designed from that profile; the bars are 3.35 and 2.66 µs |
   | 2, the prefills (flash_prefill 11, attention_block 18) | 29 | the fused prefill's tiling: one 32-thread block a 16 by 16 output tile, Q Kᵀ recomputed once a 16 columns of V, one stage, operands staged through shared memory behind barriers (33 barriers, 8 `mma` sites in the sm_90a module); 360 ms against torch's 1.37 at 10,000 tokens | read (g-pipe); the Nsight probe is queued | a blocked flash kernel with `mma.sync` and the existing stage: 64 query rows a block, V's columns in the block. Not `wgmma` |
   | 2, the decode | 13 | one thread a 64-key chunk (under one warp an SM) with uncoalesced reads, and a serial merge over 1,563 parts | read (g-pipe) | a warp a chunk with lanes over keys, chunks sized to the card, the merge as a fold |
   | 1.6, M1 | 12 | the board's row is the 8 by 8 tile that raises through a checked conversion: issue-bound by the checks an element and the 8-column step against Triton's 128; the copy does not bound it | measured (Nsight on a quarter slice: `results/1615-g1-m1-base.md`, `1640-g1-loads`) | register runs a 16-byte access moves (built, `lane-g1`), then loop coarsening |
   | 1.5, pooling (five more of its cells are floor-bound, counted above) | 8 | (1) the window is a run-time argument, so the tap loop cannot unroll: 788 µs against 419 with a literal window; (2) an items loop over two counts divides its index in 64 bits, in software: 0.78 to 0.94 of the time in 32; (3) 64-bit index math and three compares a tap's bound check: 2.1 times inductor's instructions | measured (Nsight on a quarter slice, `results/1640-g2-pool-base.md`) | window ints keyed by value (built, uncommitted), 32-bit item division (built), 32-bit index math where extents fit |
   | 1.5, convolution | 9 | not diagnosed | no | pooling's three first |
   | 1.5 and 2, no correct row | 6 | not read yet (`L1_070`, `L1_072`, `L1_073`, `L1_077`, `L1_076` at batch 100, one projected prefill in float16) | no | the stored rows' errors, before any tuning |
   | 2, `L1_097` | 1 | not diagnosed | no | the prefill and decode kernels first |
   | 1.2, 1.2.1, 1.3, 1.4, 1.7 | 36 | not diagnosed; (2) above moves every items loop over two counts, so norms over rows and scans by row may move with it | no | today's re-time (`requests/1703-mgr-g-lost-today.md`), then an owner |

   **The call's 79 cells, read again at 18:00 from a profile on Grace.** Six floor-bound cells were profiled in one
   job on a quarter slice (PBS 4456113; kbench's steady series in two sessions a side, `cProfile` of 200,000 calls,
   `nsys` for the driver's calls and each kernel's device time; `results/1723-b-gh200-floor.md`), the base `9c5dd30`
   against Lane B's head `f7a8be60`. It splits the 79 three ways, and the first split was not in the table above:

   - **The device, not the host, bounds the cells a native launch leads.** krn's `gelu` kernel takes 2.95 µs on the
     card for 100 values, against a bar of 2.43 (Mojo's whole call is 1.70); `tile_softmax` 2.73 against a bar of
     3.43; `tile_weights` (log softmax) 8.81; `row_sums_staged` 42.28 at one row, in a call of 43.4. A steady series
     cannot run faster than the device finishes its kernel: `cuLaunchKernel` averaged 28 µs in the M1 cell, waiting
     for the queue. So the 21 cells Mojo and Julia lead and M1's nine small cells (30) wait for a launch sized to
     the extent, not for a shorter host path. Why the kernels take this long is read, not measured: krn's gelu
     version launches a 4 by 1,024 tile over a 10 by 10 input where Mojo's launches one block of 256 threads. Piece
     G6 measures it and builds the mapping by size class. Softmax and the layer norm also allocate their result each
     call (1.52 µs on Grace) where Mojo's version writes into a buffer it kept.
     **Corrected at 18:40 by G6's measurement** (PBS 4456480, `nsys` over 20,400 calls a cell on a quarter slice,
     `handins/g6-status.md`): the sentence above generalized two kernels to 30 cells and is wrong for most of them.
     A block of 32 threads that copies takes 864 ns on the device, which is the floor; krn's kernels at the smallest
     size take 0.96 to 1.5 µs (`runs`, `sum_over_dim1`, `cumsum_rows`, `matmul_epilogue`, `tile_softmax`,
     `tile_lines`), the device idles 3.4 to 11.6 µs before each launch, and gelu at a 4 by 1,024 tile against a 4
     by 16 one is 5.37 against 5.32 µs a call. So **the 21 cells are host-bound**: krn's call is 5.2 to 6.7 µs
     (10.1 and 11.6 for softmax and the layer norm) against leaders at 1.7 to 2.9, and the path outside the driver
     for a held launch of the same tensors is Lane B's, raised in its order. Only gelu also loses device time to its
     launch shape (16,850 warp instructions in a 4 by 1,024 tile against 669 in 4 by 16; 2.4 to 2.9 µs against about
     1.1), which G6's `clip` pass removes by cutting a tile axis no operation moves along to the extent's size
     class, with no new specialization. M1's nine small cells are device-bound as written: 40 µs of 128 dependent k
     steps in one warp, waiting for k split by the size class.
   - **The host bounds the calls that take a kernel's held launch with a new tensor.** Masked cumsum's call is 39.5
     µs for 2.0 µs of device time and about 5 of driver calls: `Hot.take`'s path for a similar call (`_near`,
     `sharing`, `matches_kept`, `_hold`) is 19.4 of 33.2 profiled seconds. Every library call that allocates its
     result and is not held takes that path. Lane B cuts it first.
   - **The cells torch leads were under their bars in this job on both sides** (log softmax 13.7 to 15.2 on the base
     and 10.8 to 11.5 on Lane B's head against 16.15; prefix sum 13.1 and 7.9 to 8.2 against 15.27), while the
     board's rows of December 6 to 8 read 18.3 and 18.9. Whether the 58 are still lost is decided only by krn's row
     and the leader's in one job, which the day's re-time does.

   Lane B's head against the base in the same job: faster in five of the six cells by 14 to 37% (gelu 6.15 to 4.74,
   softmax 10.25 to 7.34, log softmax 14.5 to 11.2, prefix sum 13.1 to 8.0, masked cumsum 51.1 to 41.3), M1 within
   its spread. One defect it shows: a held prefix sum still took the CUB body 0.26 times a call, so that recording
   does not settle.

   Also since 17:30: the five convolution cells with no krn row passed 2³¹ elements, which cuDNN's descriptors
   decline, and fell to krn's own kernel (1.8 to 19.7 s a call: `timeout` or `capacity` rows); `cudnn-runs`, on main
   since `9c5dd30`, was measured on the held whole card ("`cudnn-runs` on the held whole card" on this page) and
   waits only for a board row. Pieces G4 (25 cells of nodes 1.2 to 1.3) and G5 (nine product and hash cells) took the
   36 undiagnosed cells at 17:40.
4. **A gate follows the tree.** A train's device run is the trunk, one or a few integration files a node of levels 0
   to 2 (36 of the 332 files), plus the files of the nodes its diff reaches. The leaves' files, the 49 `test_math_*`
   function tables among them, run only for a diff in their own sources (`src/krn/math`, a function's legal row). A
   diff of a path under every map (the call, the elementwise launch) takes one table, `test_math_functions`, as the
   leaves' probe. What a train did not run is said in its record.

## What torch does that krn does not {#board-torch}
Four studies of December 9 read PyTorch 2.15.0 (commit d0f2af8b, the bench environment's) family by family against
the board's lost cells (GH200 boards 10 to 19 at seven sizes, board 6 on the RTX cards at three, boards 7 and 8 on the
M4 Pro) and measured on pedro-cvlab's RTX 5080 with Nsight Compute and cProfile. Their scratch, SQL and the torch
sources are in the session's scratchpad, not kept. Two findings hold across every family. **The host path decides
most losses.** Torch's device kernels are rarely faster: krn's cuBLASLt route runs torch's own GEMM kernel (843 against
837 µs at fp16 4096), and its CUB scans are torch's (6.1 + 0.84 against 5.4 + 0.82 µs). What loses is the call. **The
stack does not reach torch's floor yet.** `each(cos)` costs 19.5 to 40 µs a call on main and 4.15 on the 125-diff
stack, against torch's 2.37 (its elementwise launch is C++); a raw `cuLaunchKernel` from cuda.bindings is 1.19, so the
floor is krn's Python (57 calls a launch on the stack, 235 on main). The stack also costs plain launches: GM_01 goes
from 4.2 to 5.2 µs on GH200 (torch 3.96), `Hot.take` paying 0.5 to 1 µs on calls it does not hold.

By cells each should turn, every one a mechanism serving many problems:

1. **One held launch for every library call**, extending the planned path to the calls that still pay the whole
   dispatch: a call that allocates its output (`la.softmax` 28 to 35 µs on the RTX 5080, against 6.3 for the same
   kernel into a kept output; `hots` serves only repeated object ids, `Kernel.match` and `_sharing` run twice a call),
   the library scans (31 µs at every n from 10³ to 10⁶, against torch's 4.6: the built CUB call is 4.3, the `cccl`
   wrapper 10.6, about 20 µs of General dispatch, allocation and method layer above it), cuDNN convolution (library,
   session, `cudnnSetStream` and a checked ctypes call each time), `bmm`, f64 products (flat at 62 to 64 µs to n = 100)
   and attention. Then flatten what every call pays: one context epoch in place of six reads in `Hot.current`, one kept
   launch record in place of admit, keep and produced, and no `Launch` built a call in `each`. Several hundred cells
   (about 340 of the RTX 5080's elementwise cells alone, 28 host-bound reduction cells and 73 convolution cells at
   n ≤ 100 on GH200, about 30 scan cells), the first lever of [#anatomy-order](anatomy.md#anatomy-order).
   The call ladder ([#anatomy-ladder](anatomy.md#anatomy-ladder)) times a held call rung by rung: the result's
   allocation was a third of it, and `profile-ladder.diff` takes held softmax, layer norm, sum, matvec and cumsum from
   9.5 to 13.1 µs to 6.3 to 8.5 on the RTX cards and 1.3 to 2.3 µs off each on the M4 Pro, against torch's 2.4 to 4.6.
2. **Instructions an element and a row.** `v / 6.0` compiles to FCHK and a slow-path call with the reciprocal rebuilt
   each element (torch multiplies); sigmoid rebuilds its constants and wraps each divide in BSSY/BSYNC (krn 30 to 34
   thread-instructions an element against torch's 25 to 29, hard sigmoid 23 against 9). The row fold of l1 and l2 runs
   109.7M instructions at 85 registers against torch's 9.6M at 30 (GH200 loses 3.2 to 4.1 times at 10⁴ rows), and a
   middle-axis sum takes a thread an output at 180 registers and 16% occupancy against torch's split of the reduced
   axis (1.23 times). Fixes: hoist invariant divides and constants and generalize the reciprocal-and-two-FFMA quotient
   that only `la/lines/chunks.py` has (cause 11); 16-byte loads and unmasked rounds in the block-class fold; a register
   cap and an axis split (`register-bound.diff`). About 30 GH200 cells and the RTX cards' larger sizes.
3. **Constants a kernel reads from its arguments.** A pooling body with window, stride and padding as arguments runs
   2,237 µs at 118 registers and 32% occupancy; the same body with literals 973 µs at 40 registers and 95%. Torch
   clamps the window once and indexes in 32 bits. The 15 GH200 pooling cells, conv1d and the depthwise convolutions.
4. **Short rows and narrow types in scans.** L1_089 at 3 × 1000 runs 7.3 µs on the device against torch's 2.88
   (7,803 warp instructions for three rows, 8% occupancy): a scan held in registers and shuffles, several rows a block,
   for rows to 1,024. bf16 scans move bytes at f32's rate (`_scan_plan` halves the lanes under 32 bits, steps of 4
   elements). Then krn's own single-pass look-back scan, which the M4 Pro lacks and CCCL gives only for six types and
   vectors. 40 to 60 cells at sizes 1 to 1,000.
5. **Attention in half types:** 13 to 21 times on GH200 at large sizes (flash_decode at 10⁶ f16 3,233 µs against
   153). Torch takes flash on sm_80 to sm_121 and cuDNN's SDPA on sm_90 and the 10x parts; krn's `_attend` is no fused
   TMA and wgmma body. About 25 cells, the largest single device gap, and the most work.
6. **Smaller:** cuDNN conv chosen by `cudnnFind` and `usable[0]` where torch keeps frontend heuristics and an LRU plan
   cache (eight outliers and five cells with no krn row); 4 to 8 cuBLASLt heuristics timed in the contest (the plan
   asks for 1; about 10 of the 28 product ties); a 2:4 sparse route (S3 runs dense at 23 to 34 times); `diag(a) @ b` as
   a row scale; GM_03 and A1 size their grids to n (`histogram-grid.diff`); GM_07 at size 1 returns its contiguous
   input as torch does.

Two cautions. kbench wraps torch's row in `Codec.decode` and `encode`, 0.6 µs on the RTX 5080's cos, so some GH200
E_functions wins rest on that wrapper rather than on krn. And the MX and NV formats have no torch row on Hopper (no
block-scaled tensor core), while torch's `_scaled_mm` reaches them through cuBLASLt's block-scale modes elsewhere:
adding those scale modes to `cublaslt.py` gives the RTX cards a reference row to time krn's own `kind::mxf8f6f4` route
against.

## The oracle of a product {#board-product-oracle}
The owner, 2026-11-30: "for matmul and mat-vec mul cases, our reference oracle should be cublas / nvmath. It is likely
very hard to beat it, but if we can match it should be enough, so we should not even need triton or torch in these
cases if it is indeed faster, maybe just serve as comparison for number of tokens." So a cell of a matrix product or a
matrix-vector product on an NVIDIA card is judged against the vendor library alone: the `nvmath` row (nvmath-python,
cuBLAS and cuBLASLt underneath), and krn wins the cell when its best correct row is as fast as that row. Triton's and
torch's rows stay in those folders as the comparison of how many tokens a version takes, not as the time to beat. Where
another row is faster than the library (a fused kernel the library lacks), the library still sets the cell and the
faster row is named beside it. BEST reads the 15 NVIDIA product problems from the same gold table as the example pages. It takes the fastest
eligible nvmath version and counts an equivalent product as a win. A required reference with no qualifying process
row appears in a missing-measurements table by device, dtype, size and harness. The share won describes the matched
cells. On the recovered whole-Hopper campaign, 2 of 28 observed product cells had both krn and cuBLAS timings.
Collect the other 26 reference cells. The square-product adapter now retains float16 and bfloat16 operands and outputs with float32 accumulation. MIG job 4361202 produced six correct rows across float32, float16 and bfloat16 at small and kb. [MIG reference receipts](../../evidence/bench/gh-products-1202/mig-narrow-cublas/) The scaled FP8 and FP4 adapters remain open. Replicate the
matched whole-device comparisons before treating the 70% target as measured.
[Whole-Hopper product coverage](../../evidence/bench/gh-products-1202/reference-coverage.log)

### Replaying the large MIG cases

The three-second run limit covers the full sample series. Both original-size cases passed their numerical check
before that limit expired. With the same sample counts and a 180-second diagnostic ceiling, they also completed
the timing series. The single-process steady medians were 137.88 ms for attention and 41.19 ms for masked cumsum
on Hopper 1g.24gb. Compare a reference using the same protocol and GPU partition. Use one pytest process per
folder from the workspace root. [MIG receipts](../../evidence/bench/gh-products-1202/mig-series/)

```sh
mb run --env krn pytest -c krn/krn.py/tests/bench/pytest.ini krn/krn.py/tests/bench/L1_scan/_krn.py --bench-places=sm_90a --bench-size=kb --bench-run-seconds=180 -k masked_cumsum
```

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

- [~] **Board 8, December 2.** All 16 whole-Hopper jobs returned shell status zero. The krn receipts contain 636 records across 63 of 64 dispatched folders. Competitor receipts cover 39 of 64 folders, including three shards that produced empty arrays after Warp failed during collection. Recover growing receipts by prefix, rerun missing folders separately, and preserve pytest’s exit status. A subsequent normalization replay recorded 50 rows from the 64th krn folder. Six timed out and five had no correctness check. The first two competitor reruns recorded 584 correct, 28 failed and four skipped rows. All 52 eager and compiled rows for the three affected functions subsequently passed on Hopper MIG. Matched independent replicates are still required for ranking. [Failure counts and replays](../../docs/leaderboard-bugs.md#board-8-receipt-audit-and-replays)

- [~] **Board 9, GH200, December 5** {#board-9}: every folder of `tests/bench` (67) in every environment on whole
  GH200 nodes (`debug-g`, 30 minutes), one recorded round (replicate 1), from the tree with the December 5 fixes;
  records under `krn/krn.py/evidence/bench/board9/gh200-<env>/`. The batch is
  [`tests/hardware/board9-gh200.toml`](../../tests/hardware/board9-gh200.toml): 15 krn jobs (`krn,krn_library`), 33
  bench jobs (the 16 heaviest folders alone, the rest three a job; an unrecorded fill session at a 1,200 s first-call
  bound for the languages that tune or compile in their first call, then the recorded session of 24 languages), and 2
  each for Julia and Mojo. PBS 4391592 to 4391709 (batch `krn-board9-gh200-cdd423d8`), queued 01:00 JST with an
  estimated start of 03:16. Two krn jobs (`krn-3`, `krn-4`) were refused at submission because a mainboard test was
  edited while the batch shipped its sources ("source blob mismatch"); `--only` resubmitted them at 01:42 as PBS
  4391864 and 4391870. A second replicate follows once the first lands, without a fill session, since mainboard now
  keeps the compile caches between jobs.
  - Most shards met the 30-minute limit before their folders ended. kbench now ends a series whose first warm call
    projects past twice its bound, shares one draw across the rows of a cell, and resumes every language
    ([board 9 findings](../../docs/leaderboard-bugs.md#board-9-on-the-whole-gh200-december-5)). The shards still queued
    with the old harness were cancelled; the unfinished folders run as
    [`tests/hardware/board9-gh200-v2.toml`](../../tests/hardware/board9-gh200-v2.toml), 117 jobs of 1,300 estimated
    seconds each in their own sessions (orders 100 and up, `--bench-resume`), so a job that meets its limit continues
    when submitted again with `--only`. Its krn part (34 jobs), N3 in session 13 after the grid fold, and a competitor
    pilot (one `E_functions`, one `L1_matmul` and one `L1_convolution` job) were submitted at 05:15 JST as PBS 4393191
    to 4393279 (batch `krn-board9-gh200-v2-6f8ec627`); the other 80 competitor jobs follow, sized by the pilot's
    measured costs. Of the first part, `krn-0`'s continuation (4392809, `E_functions`) stays queued.
  - krn's N3 failed at 10⁵ and 10⁶ rows on grid y's 65,535-block limit; the IL's `grid` pass now launches such a grid
    along x, verified on a quarter GH200 (job 4393120).
  - `axis_operations` has only krn's version, so its three competitor shards collected nothing: bench-215 exited 5,
    bench-214 and bench-216 were cancelled in the queue on December 5, and the spec dropped all three (119 jobs). The
    spec's generator now keeps a folder in an environment only where one of its languages has a version, and no other
    job of board 9 or the December 5 checks has such a folder.
  - Leftovers in their own sessions (orders 300 and up): the first part's `timeout` tuning cells and Pallas's layer
    norm after its fix (4393406, 4393407), and the languages two shards never reached before their limit, Torch,
    torch.compile and Triton in `H2_hash` and Warp in `L1_089_cumsum` (4393613, 4393614, batch
    `krn-board9-gh200-v2-103635a8`). Collection ingests each fetched folder into the lake and evicts the tree copy, so
    read rows after `mb data lake materialize krn/krn.py/evidence/bench/board9`. At 06:15 JST the rows covered 309
    of the 486 (folder, language) pairs a version file offers the GH200, 299 with a `correct` or `loose` row; every
    missing pair sits in a queued or planned job.
  - The `E_functions` pilot (4393276) measured four problems in 11 minutes, about 165 s a problem against the 300 s
    planned, all its refusals named. Its first four minutes went to seeding the Triton and Inductor caches from
    Lustre one file at a time; mainboard now copies them on 32 threads (`ISSUES.md`, December 5). The 35 lighter
    competitor jobs (`L1_001`, `L1_016`, the rest of `E_functions`, activations, reductions, norms, scan, flash
    attention, `L1_097`, `L1_024`, `L1_086`, `L1_087`, loss, pooling, U1, the attention block and axis operations)
    were submitted at 09:07 JST as PBS 4394832 to 4394881; the matmul (14) and convolution (33) jobs follow as the
    project's 64 accepted jobs free up.
  - By 09:40 JST twelve of krn's 34 jobs had ended: `krn-100`, `krn-111`, `krn-117`, `krn-124` and `krn-125`
    finished their problems (an exit of 1 there is a `timeout` row of a CPU cell), `krn-109`, `krn-110`, `krn-120`
    and `krn-123` met the session limit and continue with `--only` (krn-120 as 4394913), and PBS killed `krn-121`,
    `krn-122` and `krn-132` at their first cell of 10¹⁰ values, past the 100 GiB cgroup; they continue with a lower
    `MB_JOB_MEMORY_BYTES` ([findings](../../docs/leaderboard-bugs.md#board-9-on-the-whole-gh200-december-5)).
- [~] **Board 10, GH200, December 7** {#board-10}: krn's part alone (`krn,krn_library`), every folder in board 9's
  split, on whole GH200 nodes (`debug-g`), from `stack.txt`'s tree as it stood at dispatch, one resumable session a
  job, the GPU and Grace. The batch is [`tests/hardware/board10-gh200.toml`](../../tests/hardware/board10-gh200.toml)
  (47 jobs, PBS 4413516 to 4414179, batch `krn-board10-gh200-krn-0e25d0f9`, from 01:33 JST), written by
  `board_batch.py` from `board10-gh200.plan`; records under `krn/krn.py/evidence/bench/board10/gh200-krn/`.
  - Resumes, in the same sessions with `--bench-resume`: krn-12 (M1_matmul_f64 on Grace past its bound) and krn-133
    (flash_attention's mxfp8 prefill at 10⁶ stuck in native code) as `board10-gh200-resume1.toml` (4414541,
    4414542); krn-112, krn-113 (`L1_convolution`) and krn-128 (`L1_pooling`), which met the job's timeout, as
    `board10-gh200-resume2.toml` (4414716 to 4414718). A further resume stacks `fresh-floor` too: krn-123
    (L1_matmul, which never reached L1_009) and krn-127 (L1_normalization, which reached L1_034) met the timeout at
    about 07:00 JST and continue as `board10-gh200-resume3.toml` (4415336 to 4415338, L1_035 to L1_039 over two
    jobs), with the scratch moved under `/work` when a node's `/local` refuses it.
  - At 06:25 JST 18 jobs had finished, 3 ran and 26 waited behind board 9's stale shards in `debug-g`. Their 21
    sessions held 4,611 rows over all 67 examples: 1,835 `correct` or `loose`, 740 `capacity`, 1,988 `unsupported`,
    8 `empty` (GM_06_conv1d at n = 1, which has no output) and 40 `timeout`, and no `failed` row. The timeouts sit
    on Grace's matrix products at 10⁴ and up (L1_001, L1_002, L1_003, L1_010, M1_matmul_f64), Grace's convolutions
    at batch 100 (L1_062, L1_065, L1_080) and L1_072 at 1,000 on both, flash_attention's prefill at 10⁵ and up on
    both, and `projected_prefill` at 10⁴ tokens on Grace. The attention cells are read in
    [anatomy](anatomy.md#anatomy-attention) and the ledger's "Attention at large sizes" section.
  - At 10:20 JST on December 7, with board 10's rows over board 9's and board 9's other languages
    (`board_share.py`), krn held 1,076 of 1,905 cells (57.7%): 891 of 1,336 on the GPU (66.7%) and 185 of 569 on
    Grace (35.0%), against 40.3% from board 9 alone; the E1 functions moved to krn on the GPU with board 10's launch
    path (6 us a call at every size against torch's 7 to 8). Of the cells still lost, 291 have no krn row: L1_loss's
    session died of a segmentation fault in the CPU backend at its sixth test (PBS 4413604; 84 GPU and 26 Grace cells),
    attention_block's hung at its fifth until the timeout (4413629; `projected_causal_prefill`, 29), flash_attention's
    stopped in mxfp8 prefill before `flash_decode` (42), and L1_007 and L1_009 wait in resumes (48). Of the 497 with a
    slower krn row, 159 on Grace are the call's floor (numpy answers in 1.1 us at the median, krn in 5.7; E1 at 0.4
    against 5.2) and 94 on the GPU lose 11 to 17 us leaders with 33 to 63 us, the L1, M1 and GM families. E_functions'
    job met its timeout at 65% (4413516), its rows kept by the resumable session.
  - L1_loss is whole since the afternoon of December 7: the segmentation fault was memory, batch 100,000 by 32,768 in
    mxfp8 passing a size rule that budgeted Grace's arrays against the whole host, and `shared-budget.diff` refuses
    that size as capacity. Its rerun through the held line (`board10-gh200-held.toml`, h6b161c6aaf8152) wrote 124 GPU
    and 116 Grace rows correct, none failed. Board 9's competitor shards 134 and 135 (L1_001 and L1_016) ran out of
    two half hours at 65% on regular-g, the second time because the resume found no history on the mirror after the
    center's eviction; they continue as `board9-gh200-regular-resume.toml`'s second resume (4419224, 4419227).
  - The new linear cross entropy folder ([#nn-linear-cross-entropy](../12-neural-media/neural-fusions.md),
    `linear-cross-entropy.diff`) ran through the held line, a session a language and size
    (`checks-1207-linear-cross-entropy-rerun.toml` for the competitors, `-passes` and `-half` for krn). krn holds 10 of
    the 12 GPU cells and 1 of Grace's 2 float32 cells (every language passed 850 s at 10,000 there), losing the half
    types at one token to torch_compile, 1.51 times, on cuBLASLt's one-row product. On the M4 Pro's GPU it holds all
    six against torch on MPS with `mpsgraph-transposed.diff`; the M4 Pro's CPU loses to NumPy.
  - Three diffs join the stack after `mpsgraph-transposed`, each made against the stack's last line and checked on the
    Mac (docs/leaderboard-bugs.md has the numbers). `contest-cut` raises `CONTEST_MILLISECONDS` from 5 to 20 ms and
    stops timing a later body past the cut and `FAR` times slower than the fastest before it, so a 64-token product
    by the 128,256-class head keeps krn's body in every type (8.5 to 9.1 ms against the vendor's 14.9 to 18.1).
    `cross-entropy-rows` gives `lib.cross_entropy` the folder's one pass in every float type. `warp-index-loops` lets
    a warp's collective sit in a loop whose trip count follows the warp's index. On a 2g.24gb GH200 slice and its
    Grace share (`checks-1207-stack-tip.toml`, PBS 4421015) the whole stack with them passes the General, product,
    attention, cross entropy, collective, warp and barrier integration files: 148 passed, 10 skipped (Apple's routes
    and torch).
  - The AI interactive queue (`ai-interact-g`, enabled for the project for a day on December 7) is the held line's
    queue (`interact-queue` in `mb.toml`'s `[hosts.miyabi-g]`): `mb host hold miyabi-g` opened a whole GH200 in minutes
    while the same check as a `debug-g` job (4421199) stayed queued and was cancelled, and every check of the day ran
    on it in turn. The queue refuses batch jobs, so it serves only through the hold.
  - One token of the linear cross entropy folder skips the product: a warp a class keeps each block's maximum and sum
    of exponentials (`head`), and one block folds them (`head_loss`). Four 2-byte loads a lane bound it (0.2116 ms
    against one 8-byte load's 0.1699, `head_words.py`), and `vector-runs.diff` reads a thread's run of consecutive
    loads as one vector after one alignment check before the loop around the runs. A check inside that loop cost a
    branch each trip and was slower (0.2409). The GH200's one-token cells are now krn's in every type: 0.1528, 0.1531
    and 0.2857 ms against torch_compile's 0.1478, 0.1475 and 0.3016 (h6b16797a95c097). The M4 Pro still loses 100
    tokens to MLX, 1.49 to 1.89 times.
  - The M4 Pro's 100 tokens, measured by part (`mac_product_layout.py`, `mac_product_dump.py`, `lce_mac_pin.py` in
    the session's scratch): the product is the whole gap, and krn's own product was 24 to 29 percent slower with the
    right operand a transposed view (`x @ w.T`) than stored (k, n), at every size and type, where MLX times the two
    alike. The kept IL showed the cause: the stage of a transposed operand was filled one scalar load an element.
    `transposed-stage.diff` (the stack's 100th) stores that stage as memory holds the operand and loads its blocks
    with the transposed `simdgroup_load`: 2048 cubed in bfloat16 goes from 4.47 to 3.63 ms (stored 3.56, MLX 3.08), the
    head's 100 tokens from 17.49 to 13.98 (MLX 11.36), and the folder's own body takes 13.97, 13.92 and 15.08 ms
    against MLX's 11.37, 11.37 and 12.56 (1.23, 1.22, 1.20 times). The relative error equals the stored form's on six
    shapes and three types, and the Mac's product, tile, layout and library integration files pass. The board's
    cells do not move yet: unpinned, the General keeps the vendor body (19.9 to 23.9 ms), which sits on the 20 ms cut,
    and never times krn's (see Open).
  - Board 9's shards 134 and 135 finished on their second resume (4419224, 4419227). Numba's L1_001 and L1_016 at
    10,000 cubed on Grace are `unfinishable`: a warm call takes 3.69 s and 125 calls pass the 180 s bound.
  - The Jetson Thor joined as the host `thor` ([#hw-thor](../15-backends-bindings/hardware.md#hw-thor)). krn had no
    sm_110a target (`thor-target.diff` adds it). Its first integration suite passed 2,741 tests and failed 6: the
    target's missing subnormal row (now in the diff), three child processes that import the unstacked krn, and the
    known kept receipts.
  - `vector-runs` and `shared-budget` joined `stack.txt` (an A/B of three rounds showed the pass leaves the folder's
    100 tokens alone; `shared-budget` had closed L1_loss but was never appended), then `thor-target` and `child-krn`
    (the children of three tests now import the stacked krn, so a stacked check tests the stack in them too). Board 11
    was dispatched before these two.
- [~] **Board 11, GH200, December 7** {#board-11}: krn's part again, board 10's plan on `stack.txt`'s tree with every
  diff after board 10 (the floor calls, `contest-cut`, `cross-entropy-rows`, `warp-index-loops`, `rows-grid-places`,
  `vector-runs` and `shared-budget`), 47 half-hour jobs on `regular-g`, since `debug-g` held 139 queued jobs at
  18:45 JST (`tests/hardware/board11-gh200.toml`, written by `board_batch.py`; records under
  `krn/krn.py/evidence/bench/board11/gh200-krn/`). At 19:45 JST 7 parts had passed, part 0 had hit its in-job
  timeout (exit 124, it resumes) and 39 waited, PBS estimating their starts from 20:58 that night to 07:00 on
  December 9, while `ai-interact-g` ran 9 of its 1,023 nodes. So the held line was opened there again for 10 hours
  (PBS 4422709, a node in three minutes) and the 13 parts PBS placed last (105 to 113, 130, 131, 133 and n3) were
  cancelled on `regular-g` and submitted to it with part 0, the same commands and sessions, one at a time
  (`tests/hardware/board11-gh200-held.toml`). Those 14 build the stack as of 20:05 JST, 100 diffs: board 11's and
  `thor-target`, `child-krn` and `transposed-stage`, which change no NVIDIA code path
  (`checks-1207-transposed-stage.toml`, PBS 4422707: the product, staged tile, layout, library and attention
  integration files pass on a 2g.24gb slice with all 100).
  - The parts Mainboard lists as failed (116, 124, 125 at 20:15 JST) are whole sessions whose pytest exit is 1 for
    `timeout` rows, each named with its bound: Grace's products at 10,000 cubed and its transposed convolutions at
    batch 100 pass 180 s (warm calls of 3.8 to 4.7 s over a series of 125), and L1_077 at batch 1,000 on the GPU takes
    19.7 to 21.6 s a call. No row is `failed`.
  - The lost cells of board 10's share, banded by the leader's time (`floor_cells.sql`, `floor_gpu.sql`): on the GPU
    175 cells have a leader at 10 to 30 us and 61 one at 4 to 10 us, with krn near 24 us in both, which is 236 of the
    429 lost with a krn row. 128 of them are the E2 functions (expit, gammaln, i0e, i0, i1, erfinv, gamma, j0, j1,
    ndtr): krn reads 23 to 26 us at every size from 1 to 1,000,000 against torch's or CuPy's 9 to 12. Those rows are
    board 9's. Boards 10 and 11 hold E2 rows for 3 of its 12 functions only, at 6.2 and 6.5 us, since the E_functions
    session met its job's half hour at 65% both times, so the share still judges 9 functions on the launch path of
    December 4. On the M4 Pro the E2 functions run the hot launch as cos does (4.5 us, `e2_floor.py`). Part 0's resume
    is first on the held line. On Grace 102 lost cells have a leader under 1 us and 45 one at 1 to 2 us (numpy's
    call), where krn's held launch takes 5 to 7 us across about 53 Python calls (2.62 us on the M4 Pro,
    `floor_exact.py`), and 48 one at 2 to 4 us against krn's 8.3.
  - A krn cell's resume key pins krn's source (`tests/bench/conftest.py`, `_runtime_revision`), so the parts moved to
    the held line, built on 100 diffs, could not continue rows measured on 97: part 0 measured from the start there
    and met its timeout again. A resume has to build the stack through the line its first run had, and
    `board_batch.py` now takes that line (`stack.sh <dest> <line>`), so a board's jobs name it.
  - The short calls on the GPU read two to three times what `profile_cell.py` reads for them on a slice
    (`checks-1207-small-calls.toml`, PBS 4423002: C2_block_handoff 9.07 us against the board's 22.6,
    M2_mbarrier_phases 9.50 against 28.2, C3_grid_sync 23.79 against 69.1, log_softmax 19.19 against 34.2), since the
    profiler closed its batches with krn's `device.sync` and kbench closes a krn batch with `cuCtxSynchronize` alone.
    `tests/hardware/batch_ladder.py` times a cell in batches of 1 to 2,048 calls under both and traces kbench's
    (`checks-1207-batch-ladder.toml`, PBS 4423158): under kbench's the time rose to 23.1, 23.4, 65.6 and 35.6 us once
    the buffers earlier syncs had returned were spent, with `MappedPool.lease` (`cuMemHostAlloc`) and
    `FailureBuffer.__init__` on every launch. On CUDA a launch of a kernel that can fail keeps its page-locked error
    buffer until a marker after it settles the launch, and only a krn sync, an event wait or a read settled: the
    marker a stream records itself every 256 launches released arguments and settled nothing. So every such launch of
    a leaderboard session leased a new buffer, about 14 us, and the pinned memory grew a buffer a launch.
    `tests/hardware/unwaited-settle.diff` (the stack's 101st line) has the stream settle the launches of its own
    markers the device has passed when the next comes due, and keeps what they raised for the next sync, wait or
    read. With it (`checks-1207-unwaited-settle.toml`, PBS 4423250) the four take 10.5, 10.1, 21.6 and 20.6 us under
    kbench's synchronize, against torch's 12.3 and 12.1 and torch_compile's 22.7 on the first three,
    `unwaited_failures.py` finds a failure at the sync after 4,096 unwaited launches on the GPU and on Grace, and the
    integration files on errors pass on the slice and on the M4 Pro. log_softmax stays lost at one element (20.6
    against 10.5): a launch that can fail costs about 6 us more than softmax's, which cannot. Metal and the CPU did
    not leak.
  - Board 11 stops here: its parts still queued on the held line were cancelled at 21:00 JST (107 to 113, 130, 131,
    133, n3 and the resumes of 0, 100 and 114), its 13 queued `regular-g` parts were left to run as a fallback, and
    its short GPU calls are measured again by board 12.
- [~] **Board 12, GH200, December 7** {#board-12}: krn's part on the stack through `unwaited-settle` (101 diffs),
  board 10's plan, each job naming the stack's line. 18 jobs on the held line in this order
  (`tests/hardware/board12-gh200-held.toml`): E_functions twice, part 2 (the concurrency folders), 12 (memory), 6
  (GM), 100 twice (softmax, log_softmax), 129 (reductions, scans), 9, 1, 127, 119, 7, 13, then 130, 131, 133 and n3,
  which board 11 never measured. The other 31 parts wait on `regular-g` (`board12-gh200.toml`). Records under
  `krn/krn.py/evidence/bench/board12/gh200-krn/`; the share reads krn's rows newest first, so board 11's rows stand
  where board 12 has none yet.
  - At 23:00 JST on December 7, with board 12's first parts (2, 6, most of 0 and 12) over boards 11, 10 and 9
    (`board_share.py`), krn held 1,594 of 2,259 cells (70.5%): 1,340 of 1,626 on the GPU (82.4%) and 254 of 633 on
    Grace (40.0%). 1,305 of the cells still read an older board's row. (The script first printed 2,302 and 676 cells
    beside those shares: 43 Grace cells where the only other row is numpy's reference without a time were counted
    but could not be held or lost. They are no longer cells, since nothing is timed against krn there.)
  - At 00:27 JST on December 8 (board 13's first two files and 19 of board 12's over the older boards): 1,613 of
    2,259 cells (71.4%), 1,356 of 1,626 on the GPU (83.4%) and 257 of 633 on Grace (40.6%); 119 cells have no krn
    row yet. Parts 8, 108, 110 and 111 of board 12 and parts 1 and 8 of board 13 were running on `regular-g`.
  - Grace by the leader's time (`board_share.py`'s new table): under 1 us, 102 cells and none held (numpy at a
    median 369 ns against krn's 5.3 us); 1 to 10 us, 132 cells and 10 held (2.4 us against 10 us); 10 to 100 us, 49
    of 103; 100 us to 1 ms, 48 of 88; then 70 to 75%. A lower launch floor alone does not reach the first two bands:
    taking 1.6 us off every krn call flips 7 of Grace's 422 lost cells and 3.5 us flips 35
    (a query over the share's cells). A repeated CPU launch of one tiny kernel costs 2,178 ns on the M4 Pro
    against numpy's 303: the native chunk 177, the frame 154, marking the written tensors and keeping the launch 680,
    the pinned call and the queue 197, the held call's matching and context checks 858, the kernel's call 113. Holding
    a cell numpy finishes in 0.4 us needs a repeat path of about 0.5 us, which is a native dispatch, not a trim: open,
    and the owner's to weigh against the 224 Grace cells (and the same band on the M4 Pro's and the Thor's CPUs).
  - Parts 0 and 0-again (E_functions) ran out of their 26 minutes at 65% and 88%; a third pass is queued
    (`board12-gh200-held-resume.toml`). Part 12 failed on one cell, M1_matmul_f64 at 10,000 cubed on Grace, which
    overran the run bound in krn's own tile product (the CPU vendor BLAS route is the owner's to decide). Part 100 took
    two passes too and its second reached the end with four cells failed for the same cause: L1_016 at 10,000 cubed on
    Grace (mxfp8, float16, bfloat16 and float32) passed the 180 s run bound inside the CPU fan-out.
  - flash_decode and projected_causal_prefill had no krn row on any board (42 and 29 cells of the 123 without one):
    each sits behind its folder's large prefill sizes, where up to 18 cells run to the 600 s bound, so no half-hour
    job reached them. krn runs flash_decode correctly on the M4 Pro. Each is now its own job, selected by
    `--bench-problem` (`board12-gh200-attention.plan`), on the held line (`board12-gh200-held-attention.toml`) and on
    `regular-g` as the fallback with the same sessions (`board12-gh200-attention.toml`, PBS 4423961 and 4423962).
  - 25 more cells have no krn row of any status on any board (a query over the share's cells by krn's newest status):
    frobenius norm at batch 100 (4), average pooling 1d, 2d and 3d at batches 1 to 100 (9), and convolutions 050,
    059, 069, 072, 073, 076 and projected_prefill (12). Each sits in a part that ended at the 26-minute bound (exit
    124), so the cells after the cut were never started. A part is done only when a pass does not exit 124:
    `board_batch.py <board> <part> <queue> <line> <plan> again <labels>` writes another pass of the named parts with
    the plan's own sessions, which skip the cells already written. Part 109 (the first `regular-g` part to exit 124)
    has its second pass queued (`board12-gh200-again.toml`, PBS 4424440); every later part that exits 124 gets one.
  - The parts at 02:30 JST December 8 (the `jobs` view). Ended with every cell written: 101, 102, 108, 111, 117, 118,
    3, 4, 5 and the held line's flash_decode and third of E_functions (exit 0), and 103, 106, 107, 110, 115, 116 and
    8 (exit 1: a failed or loose cell, listed below). Cut at 26 minutes (exit 124): 104, 105, 109, 112, 113, 114 and
    119 (twice). Still queued or running: 120 to 126, 128, 132. Another pass of the cut parts and of 131 and 133 is
    queued (`board12-gh200-again3.toml`, PBS 4425315 to 4425332), and of projected_causal_prefill
    (`board12-gh200-attention-again.toml`, PBS 4425333, the original session `board12:krn:1:201`).
  - A session that ends early without a cut. kbench ends a session with exit 75 at a cell stuck in native code
    ("stuck 30 s past its timeout"), after writing that cell's timeout row, so every cell after it in the job was
    never started: parts 131 and 133 and projected_causal_prefill stopped this way at Grace's largest sizes. A resume
    with the same session goes on past the row, so `board_batch.py`'s jobs now start the session again while it exits
    75 and the job's 26 minutes last. The jobs written before that change (boards 12 and 13) need another pass each
    time.
  - flash_decode's first rows on the GH200, us a call against the best other language at 1, 10, 100, 1,000, 10,000,
    100,000 and 1,000,000 keys. bfloat16: 52.5, 63.1, 136.1, 146.9, 208.7, 574.8 and 3,238.9 against 29.7, 30.2,
    30.7, 49.7, 46.1, 74.7 and 304.6; float16 the same shape, 48.5 to 3,237 against 28.9 to 192.8 (torch); float32
    52.2 to 398.3 at 100,000 against 29.2 to 188.1, and 1,961.7 against 1,529.5 at 1,000,000, the one held cell
    (20 of 21 lost, up to 21.1 times Triton). The step from 63 to 136 us at 100 keys is the General's contest taking
    `products` (136 to 148 us at 100 to 1,000 keys) where `attended` took 59 to 61 us: the contest past the cut is
    the owner's to decide. flash_prefill is now correct at 100,000 tokens in four types on the GPU;
    projected_causal_prefill's float16 and mxfp8 cells there time out (warm calls of 34.6 and 46.1 s), and Grace's
    cells at that size are the ones that stick in native code.
  - Rows that are not `correct` on board 12, by status. `failed` on the GPU: L1_056's conv2d in float16 and
    L1_058's transposed conv3d in bfloat16, each at batch=100 alone (batch 1, 10 and, for L1_058, 1,000 are
    correct) and the same on boards 9 to 12, read under [board 14](#board-14); M1_async at 1,000,000 rows, the grid
    refusal `wide-grid` fixed and board 14 measured right. `failed` on Grace: the cells past the 180 s run bound
    (M1_matmul_f64 and L1_016 at 10,000 cubed). `loose` (inside the tolerance, outside the agreement bound of the
    other languages): GM_02 on Grace and L1_001, L1_016, L1_023 and L1_024 at their largest sizes. `empty`:
    GM_06_conv1d at n=1, whose output has no element.
- [~] **Board 13, GH200's Grace cores, December 7** {#board-13}: krn's CPU rows alone (`--bench-places neon`) on the
  stack through `whole-team` (102 diffs), for the 12 parts where Grace lost cells whose leader takes 10 us to 10 ms
  (93 such cells with a krn row; `board13-gh200-grace.plan`, most first: E_functions, L1_loss, the matmuls of part
  122, reductions and scans, GM_05 to H2, normalization, layernorm and L1_047, softmax, part 101, GM_01 to 04,
  L1_001, activations). 13 jobs on `regular-g` (`board13-gh200-grace.toml`, PBS 4423971 to 4424020); the project may
  queue 64 jobs, so the other parts wait. Records under `krn/krn.py/evidence/bench/board13/gh200-krn/`.
  - What the stack gained for it, `tests/hardware/whole-team.diff`: on Linux a CPU launch asked libgomp for a team of
    `min(chunks, cores)`, and libgomp ends the threads a smaller team leaves out and starts them again for the next
    larger one, so a call that launches kernels of different widths paid for threads at every launch (12 to 16 tasks
    born a call on a GH200 slice). The team is now every core and a launch of fewer than 4 chunks runs on its caller;
    a tile kernel's item counts as its tile's elements and an item weighs its body's arithmetic (11 operations an
    element, a math function 8), where 10,000 column sums and 10,000 gammas each ran as two chunks. On a quarter
    GH200's 18 Grace cores and the Thor's 14, us a call: L1_014 at n=100 234.7 to 36.4 and 618.3 to 60.7, L1_047 at
    100 cubed 529.8 to 49.6 and 613.2 to 72.6, L1_049 1958.2 to 170.1 and 2359.3 to 273.4, E2_gamma at 10,000
    651.3 to 61.1 and 1065.4 to 125.3, E2_i0 at 1,000 184.4 to 51.8 and 266.1 to 77.2, flash_prefill at 100 by 100
    359.2 to 202.4 and 497.5 to 331.4 (`checks-1207-item-unit-*.toml`, PBS 4423840, Thor handle 10; the ledger's
    "CPU fan-out" section has the rest).
  - The Thor's first board runs beside it (`board13-thor.toml`, Thor handle 12, since 23:27 JST December 7): krn's
    part of board 10's whole plan on sm_110a and the Thor's 14 Arm cores, on the stack through `held-readbacks`. The
    Thor has no queue, so `tests/hardware/host_board.sh` walks the plan in turn, one 26-minute session a part, then
    a second pass over the parts that exited 124. Records under `krn/krn.py/evidence/bench/board13/thor-krn/`. No
    competitor is built on the Thor yet (the `bench` environment), so its rows say what runs there, not a share.
  - Open on the CPU after it: the E2 functions' 86 to 190 ns an element serial; L1_014 at n=1000 (4.4 ms); L1_003's
    77 us of host path; the scans at 1,000 squared (152 to 158 us); softmax at 100 by 100 and E1_exp at 100,000 on
    the Thor, which the diff slowed by 21% and 15% (a whole team with few chunks runs slower there than on Grace);
    the ladder on a whole node's 72 cores (PBS 4423501, `debug-g`).
- [~] **Board 14, GH200, December 8** {#board-14}: the stack through `wide-grid` (104 diffs), then through
  `once-a-run` and `held-tile-rows` (106) for the parts that follow those diffs. Its first part is
  M1_async_copy_pipeline at every size (`tests/hardware/board14-gh200-async.toml`, one job on the held line and the
  same session on `regular-g`, PBS 4424531). Records under `krn/krn.py/evidence/bench/board14/gh200-krn/`.
  - What the stack gained for it, `tests/hardware/wide-grid.diff`: a plan was cached by its specialization key, which
    holds each extent's size class but not whether the grid fits the device, and the grid pass folds a grid past
    65,535 blocks along y onto x only for the call a plan is built for, with that call's grid held in the plan as a
    constant. Two faults on an NVIDIA GPU, both found with `tests/hardware/grid_key_probe.py` on a quarter GH200
    (PBS 4424241, 4424284):
    1. A tile kernel called where its grid fits and then, in the same key, where it does not, was refused. Board 12
       refused M1_async_copy_pipeline's four cells at 1,000,000 rows this way (125,000 blocks along y after the
       100,000-row cell); the Thor check that passed ran that size alone.
    2. A call past the limit after another past the limit reused the first's folded grid: 600,000 rows then
       1,000,000 launched 75,000 blocks and left the rows after 600,000 unwritten, with no error. A silent wrong
       result, reachable by any tile kernel called at two sizes past 65,535 tiles of rows in one size class.
  - The fix: `Launcher.planned` takes the plan of the call's exact extents where there is one, else the key's plan
    where the device launches its grid at this call's extents, else builds a plan for this call; a plan whose grid
    the pass folded is kept under the exact extents, so it serves the calls of those extents alone. On a quarter
    GH200 (PBS 4424429) five orders of 10,000 to 2,000,000 rows are all right, the kbench session of M1_async at every
    size exits 0, and 16 integration files exit 0 with the new `tests/integration/test_grid_past_device.py` on sm_90a
    and neon; the same files pass on the M4 Pro.
  - Open: a kernel called at many distinct sizes past the limit builds a plan a size. A folded plan that reads its
    grid from the launch instead of holding it as a constant would serve the whole key; that is a change to the grid
    pass, not started.
  - M1_async's rows (PBS 4424531): every cell correct at every size, 1,000,000 rows included, and all 21 GPU cells
    still lost, at 2.8 to 15.5 times Triton. Three causes, each measured on a quarter GH200:
    1. Each operand a check and its statement both read was built once a reading. Fixed by
       `tests/hardware/once-a-run.diff`, the stack's 105th line (`Bridge._run`): a run of compiler-inserted checks
       and the statement after them builds a repeated expression once. The three-stage kernel at 1, 1,000 and
       100,000 rows went 51.8 to 43.1, 83.8 to 64.5 and 5,615.6 to 4,048.2 us (PBS 4424461, 4424611), and 72 to 51 us
       at one row on the M4 Pro's GPU. Integration on the GH200: a to f, n to o and the math and matrix tail exit 0
       (PBS 4424612, 4424803, 4424960), g to o and l to m ran 73% and 85% with no failure before their half hours
       ended (4424614, 4424802), p to z has the one replay failure the stack had before it (4424616); ten files and
       the folder's kbench session exit 0 on the Mac.
    2. Open: the checks themselves. A body that converts once a result runs in 16.8, 20.3 and 1,703.4 us at the
       same sizes, since each lane carries a failed flag that gates every later load and check of the loop.
    3. Open: the block. `heuristics.threads` gives a tiled kernel 128 threads a block, and a GROUP class tile (at
       most 256 elements, the folder's `tile(8, 8)`) is held by 32 lanes, so 96 threads idle. At 128, 64 and 32
       threads a block the kernel took 44.25, 43.69 and 41.89 us at one row, 64.50, 61.38 and 57.06 at 1,000 and
       3,328.69, 1,720.60 and 1,071.91 at 100,000 (PBS 4424880). The same default reaches N3 (`tile(1, 64)`), the
       library's middle kernels (`Tiles(..., (1, 64))` in the reduce, scan and elementwise bodies) and
       `copy_matrix`; a 64 by 64 tile is BLOCK class and keeps 128. Not built: it moves many folders and needs a
       board, and M1_async stays lost after it, since Triton steps 128 columns with 4 warps where the folder steps 8.
  - L1_095_cross_entropy_loss, 21 GPU cells lost at 3.2 to 31.9 times torch on board 12 (float32, us a call at batch
    1 to 10^6: 660, 687, 1,015, 2,122, 2,886, 5,549 and 69,368 against 67.5, 68.5, 67.2, 66.6, 163.6, 1,337.7 and
    12,505.7). `explain()` named the cause: "kept one block (chunks): its reductions across rows run over 2 shapes
    ([(1,), (4096,)]), not one". The row folds its 4,096 logits and reads its one target through
    `targets[row, :].sum()`, and the chunks pass counted the one-element tile as a second shape, so each row's
    log-sum-exp ran in one thread. KL, whose two rows are both 16,384 long, maps to the grid and holds its cells.
    - `tests/hardware/cross_entropy_folder.py` times three forms, each checked against the folder's float64
      reference. On a quarter GH200 at 1, 1,000, 10,000 and 100,000 rows of float32 (PBS 4425004, 4425033): a thread
      a row 633, 2,148, 3,360 and 21,599 us; the library's one pass (`lib.cross_entropy` behind a kernel that draws
      each row's class) 316, 328, 741 and 5,082, of which the device is busy 6.8, 50, 519 and 4,958 (six to eight
      launches and a readback, about 320 us of host path); the folder's arithmetic on a `block.tile(1, classes)`
      30, 43, 356 and 3,478. On Grace's 18 cores at 1, 1,000 and 10,000 rows: 45, 1,258 and 12,852; 210, 2,735 and
      25,439; 43, 1,170 and 11,532, so the one pass is twice as slow on a CPU.
    - The fix, `tests/hardware/held-tile-rows.diff`, the stack's 106th line: a shape of at most `SERIAL_ELEMENTS` is no
      second shape beside a longer one (`ChunkPass._crossing_row`), so the row takes the level its long tile needs.
      On the uncut block path the planned stage then rejected the row's checked conversion ("an immediate failure
      under a condition that differs between threads"): each thread folds the short tile itself, so the verifier
      cannot prove the check's test alike in the block. `ChunkPass._reaching` emits such a check as the check of a
      tile of one element, deferred and recorded by the tile's first copy. A first form that only deferred the
      branch raised a `KernelErrorGroup` of 128 identical failures where a thread a row raised one bare error; the
      tile form raises the same bare ValueError and OverflowError as before
      (`tests/hardware/cross_entropy_refusals.py`, rows 0, 617, 999 and 3 of 1,000 on the M4 Pro's GPU and CPU).
    - The folder's own form on the M4 Pro's GPU at 1, 1,000 and 10,000 rows: float32 1,368, 5,538 and 11,712 us to
      59, 123 and 843; float16 to 54, 132 and 668. A CPU keeps a thread a row (54 us and 4.7 ms at 1 and 1,000 rows
      with and without the diff). Ruff, the format check, pyrefly, ty and the rules gate pass on the changed file.
    - With the diff on a quarter GH200 (`tests/hardware/checks-1208-held-tile-rows-gh200-mig.toml`, PBS 4425128):
      the folder's form 31, 41, 336 and 3,248 us at 1 to 100,000 rows of float32 and 34, 44, 419 and 4,075 of
      float16, from 633, 2,148, 3,360 and 21,599; Grace unchanged at 45, 1,242 and 12,715; the refusals right on
      both places; kbench's L1_095 rows correct at 33.7, 34.1, 35.3, 54.4, 339 and 3,188 us for batch 1 to 100,000 in
      float32 (torch on a whole node: 67.5, 68.5, 67.2, 66.6, 163.6 and 1,337.7). The two largest sizes are still
      2.1 and 2.4 times torch on the slice, where the kernel is bound by memory; a whole node decides them. The 58
      integration files whose kernels hold a rows loop with a reduction exit 0 on the GH200 but for the one replay
      failure the stack had before (PBS 4425129, 4425131, 4425133), and the same on the M4 Pro. On the M4 Pro
      L1_095's kbench session exits 0 with every cell correct (GPU float32 92, 221, 525, 402, 1,242 and 8,516 us at
      batch 1 to 100,000); without the diff the same session's first call at float16 and batch 1 on the GPU runs
      past kbench's default 10 s and kbench ends it (a slow compile, "Slow first calls" below).
    - Measured on a whole node as board 14's loss part: the L1_loss folder's GPU cells on the stack through
      `held-tile-rows` (`tests/hardware/board14-gh200-loss.toml`, PBS 4425291 and the held line, session
      `board14:krn:1:5`). The held line's pass ended first (03:30 JST December 8, exit 0): L1_095's GPU cells are
      all correct and all held, float32 at 47.4, 47.2, 47.6, 48.1, 122.5, 832 and 7,983 us for batch 1 to 1,000,000
      (torch 67.5, 68.5, 67.2, 66.6, 163.6 and 1,337.7 up to 100,000), float16 at 33.9, 133.9, 1,055 and 10,254 us
      from batch 1,000, mxfp8 at 50.3 to 31,721 us, and no first call over 0.7 s (26 s on board 12). The folder's
      GPU losses are down to one cell of L1_094_mse_loss (1.6 times torch).
    - Open beside it: on the M4 Pro's CPU the tile form is 3 times faster than a thread a row (1.4 against 4.7 ms at
      1,000 rows), which Grace does not show (1,170 against 1,258 us); `lib.cross_entropy`'s host path; and two
      cells whose first call ran past kbench's default 10 s on the M4 Pro's GPU, L1_095 at float16 and batch 1
      without the diff and L1_094_mse_loss in mxfp8 at batch=1000 with or without it, each ending its kbench
      session. They are not stuck: read under "Slow first calls" below.
  - Slow first calls. The Mac's two cells above were run without the board's `--bench-compile-seconds 300`; with it
    L1_094's mxfp8 cell at batch=1000 is correct at 70.9 ms a call after a first call of 88.9 s, and 0.8 s once
    Metal has cached the pipeline. A sample of the waiting process (`sample`, 3 s) has the main thread in
    `newComputePipelineStateWithDescriptor`, waiting on Metal's compiler, and krn's own passes take 80 ms
    (`tests/hardware/keep_plugin.py` keeps the steps of a kbench session). The kept AIR names the cause: the
    printer marks every loop over a thread's elements of at most 64 constant trips `llvm.loop.unroll.full`
    (`Printer._unrolled`, written for ptxas), whatever the body holds and whatever it is nested in. This kernel's
    thread walks 16 by 8 blocks of 32 MXFP8 elements, and one trip's body is 2,270 lines of AIR (the decode of two
    blocks and its checks), so the backend is asked for 128 copies, about 290,000 lines. The same rule reaches
    NVIDIA: board 12 has 15 GPU cells with a first call over 10 s and 4 over 60 s on the GH200 (L1_034_instance_norm
    at batch=100, 86.4 and 87.7 s in float16 and bfloat16 and 64.1 s in mxfp8; L1_095 at batch 1, 26 s in the three
    narrow types before `held-tile-rows`), 31 minutes of first calls over the GPU's 2,566 cells.
    `tests/hardware/checks-1208-slow-first-calls-gh200-mig.toml` (PBS 4425476) keeps the steps and the IR of three
    of them on a quarter GH200. Answered on December 8 by two diffs, `tail-block` and `bounded-unroll`, in that
    order:
    - Where a first call goes. cProfile cannot split a kbench session's first call (kbench's memory watch thread is
      charged to whatever frame it interrupts), so `tests/hardware/first_call_profile.py` runs the first call alone:
      instance norm at batch=100 in float16 spends 65.3 s in one libNVVM call, which returns 73,828 lines of PTX,
      32.5 s in the six links of the register search and 1.1 s in krn's own passes (PBS 4425618). The kernel is 40
      lines of IL before the tiles pass and 3,281 after it, with two nests of 4 by 8 trips over 1,240 operations.
    - `tests/hardware/bounded-unroll.diff`: a loop is unrolled whole only while its copies, with those of the
      unrolled loops inside it, write at most 4,096 operations (64 trips of 64); a loop past the bound stays a loop
      and the loops inside it are judged alone. Alternating against the stack in one job on one slice, whose rounds
      agree to 1% (`checks-1208-unroll-loss-abab-gh200-mig.toml`, `checks-1208-unroll-norm-gh200-mig.toml`): first
      calls of 2 to 86 s fall to about 1 s, and the kernels run faster, since a whole unroll of a large nest was
      costing steady time too. L1_094_mse_loss in the half types 55 to 36 us at batch 1, 409 to 194 at 1,000 and
      5,030 to 1,979 at 10,000; float32 9,692 to 2,770 at 10,000 and within 4% below; mxfp8 24,577 to 17,676.
      Instance norm at batch=10 1,898 to 1,628 us in the half types, 1,292 to 1,130 in float8_e4m3fn, 3,018 to 3,124
      in float32. Group norm at batch=100 20.7 to 15.9 ms in bfloat16, 20.8 to 17.2 in float16, 15.9 to 11.0 in
      float8_e4m3fn, 30.7 to 30.0 in float32. On the M4 Pro's GPU the float16 loss at batch=1000 4.18 to 0.90 ms,
      instance norm in float16 at batch 1 2.88 to 0.79 ms, the sums at batch=100 20.5 to 4.3 ms in the half types
      with first calls of 7.4 s down to 0.18.
    - The bound's one loss and its cause. L1_047_sum_over_a_dimension at 1,000 cubed went from 6.5 to 9.5 ms in
      float32 and 13.9 to 18 in the half types (PBS 4425769), and a sweep of the bound (unbounded, 32,768, 16,384,
      8,192, 4,096; PBS 4425893) has no value that serves both: the sums keep their time only from 32,768 up, with
      their first call of 8.3 s, and the float32 loss reads 2.76 ms only at 8,192 or less (4.08 at 32,768, 9.71
      unbounded). The kept modules (PBS 4425845) name a bug the whole unroll hid. A thread folds more than 64 rounds
      pairwise in blocks of 64, and where the last block is ragged (1,000 rounds are 16 blocks of 1,024 slots) every
      leaf of every block tested its round against the last, a compare, an index clamp and a select of the identity
      on 960 elements that never need it; only unrolling the blocks loop whole folded the tests away, at 18,324
      lines of PTX against 1,915.
    - `tests/hardware/tail-block.diff`: the whole blocks run in a loop without the test and the tail block follows
      alone, joined last, so the order of the sum and every bit of the result are the same (`fold`, and the moments
      and softmax in one pass of `online`). With both diffs on a quarter GH200, alternating in one job (PBS
      4425942): the sums 5.87 ms in float32 against 7.45 unrolled whole and 11.3 with the bound alone, 13.5 against
      16.7 and 22.3 in the half types, 33.4 against 34.8 and 39.0 in mxfp8, the same `max_error` in the three trees
      and a first call of 0.2 to 1.1 s against 8.3. Softmax, log_softmax, instance norm at batch=10 and the MSE loss
      at batch=10000 are correct in every cell with and without `tail-block`, with equal errors (50 cells, a median
      ratio of 1.00, 0.66 to 1.08). On the M4 Pro at batch=100 the GPU is unchanged (7.0 to 7.5 ms in float32, 4.0
      to 4.5 in the half types) and the CPU's fold goes from 9.5 to 5.2 ms in float32, 9.0 to 4.3 to 6.1 in the
      half types and 28 to 32 to 24 in mxfp8.
    - Group norm's float32 first call at batch=100 read 10.1 s in a kbench session with the bound alone (8.0 s
      without it) while the profile of that call outside a session had 0.24 s of compile and 0.25 s of links (PBS
      4425905). `tests/hardware/stacks_plugin.py` now samples every thread's stack through a session
      (`faulthandler`, from its own C thread, so kbench's memory watch does not spoil it) and
      `tests/hardware/stack_samples.py` counts where a named function's thread stood. With both diffs the cell's
      first call is 0.97 s and 0.48 s in two sessions in turn and float16's 1.39 s, every sample in the compile, the
      link or the verifier (`checks-1208-group-norm-first-call-stacks-gh200-mig.toml`, PBS 4426042), so the 10 s
      belonged to the tree without `tail-block` and is gone with it; which part of that tree held it was not read.
    - Listed at 05:13 JST December 8 as the stack's 107th and 108th lines. The whole integration folder in that tree
      exits 0 on a quarter GH200 and its Grace cores but for the kept-receipts replay test the stack already failed
      (`checks-1208-tail-and-bound-integration-gh200-mig.toml`, PBS 4425972 to 4425980), and the same on the M4 Pro.
    - `tests/hardware/tail-group.diff`, the stack's 109th line since 05:47 JST December 8: `tail-block` left a fold
      in groups of blocks, a CPU thread's form past 4,096 rounds, testing every round, since the loop over the groups
      clamped each group's end and so held the tail block. Now the whole groups run in a loop of loops of 64 whole
      blocks and the last group follows alone, in the same order. On the M4 Pro's CPU, both trees twice in turn
      (`tests/hardware/grouped_fold.py`): the digests of six sums are the same, and the ragged ones run 913 to 426 us
      (4 by 100,003 by 8 in float32), 906 to 374 (float16), 581 to 218 (3 by 70,000 by 5) and 9.0 to 3.4 ms (64 by
      1,000,003 by 1), with the two shapes without a tail unchanged (39.5 and 32.5 us). On 18 Grace cores of a
      quarter GH200 (`checks-1208-tail-group-gh200-mig.toml`, PBS 4426083) the digests are the Mac's and the same
      shapes run 3,200 to 1,820 us, 3,068 to 1,107, 977 to 356 and 14,300 to 5,410; GM_05_reduction at n=100000 on
      `neon` reads 109.6 to 79.7 us in float32 and 110.9 to 74.1 in float16, with n=1000000 and L1_047's sums at
      batch=100 unchanged, since they are not folded in groups. The whole integration folder exits 0 on a quarter
      GH200 and its Grace cores but for the replay failure the stack had
      (`checks-1208-tail-group-integration-gh200-mig.toml`, PBS 4426085 to 4426091), and the same on the M4 Pro.
    - Open beside it: a board of the folders the diffs reach (reductions, normalization, losses, softmax) on the GPU
      and Grace (`tests/hardware/board15-gh200.plan`).
    - How to compare on debug-mig, learned on the way: two kbench sessions run as two jobs at once are no
      comparison. The queue hands out slices of two kinds (`MIG 1g.24gb` and `MIG 2g.24gb`, in the row's `machine`),
      memory-bound cells share the card with other tenants, and kbench's lock is `/tmp/kbench.lock` on the node, so
      two of our jobs on one node run their sessions in turn (PBS 4425742 spent its half hour waiting). A comparison
      is one job that alternates both sides.
    - The same pair of shapes at 128,256 classes, `tests/hardware/lce_stages.py`'s `row_losses` (the row statistic
      that took 16.5 ms at one token on the GH200): on the M4 Pro's GPU 24.0 to 0.24 ms at one token and 29.5 to
      1.98 ms at 64 in float32, 22.5 to 3.44 ms at 64 in float16. One row is cut into 63 chunks of 2,048 in 3
      phases, and 64 or 300 rows take a block each; every result is within 2e-6 of numpy in float64 on the GPU and
      the CPU. Not measured on the GH200 yet, and the folder itself runs the other route (log-softmax and a gather).
  - The largest products. L1_004 at m=100000,k=100000 and L1_007 at m=100000,n=100000 end `capacity` for krn where
    torch and numpy ran (seven cells). Cause, in the board's plan and not in krn: `board10-gh200.plan` lowers
    `MB_JOB_MEMORY_BYTES` to 80 GiB for parts 121 and 132 and 48 GiB for part 122, board 9's answer to PBS kills
    past the 100 GiB cgroup, and kbench refuses a cell that needs more than 0.4 of that budget. The stack's
    `between-replicates` since removed `krn.tensor`'s private host copy, so the lowered budget is stale.
    `tests/hardware/board14-gh200-big.toml` runs the four (problem, place) pairs with the job's own 100 GiB and
    records each cgroup's peak (PBS 4424982, 4424984, 4424989, 4424990, queued on `regular-g`).
    - L1_004's two jobs ran at 04:01 and 04:20 JST December 8: float32, float16 and bfloat16 at m=100000,k=100000
      are correct on both places (11, 7 and 7 ms on the GPU, 161, 216 and 216 ms on Grace), so the three types'
      `capacity` cells are closed and the lowered budget was stale for them. Both jobs were then killed by the
      cgroup (exit 137) in the seventh cell, mxfp8, which no other language runs and which is outside the share:
      kbench's estimate admits an MXFP8 product of 10^10 values under 100 GiB and the cell needs more. Open: the
      estimate for a block format (the kill also loses the job's summary and the peak it was to log). L1_007's two
      jobs are still queued.
  - The share at 01:35 JST December 8 (boards 14, 13, 12, 11, 10 and 9 against board 9's competitors): 1,627 of 2,259
    cells, 72.0%; GPU 1,359 of 1,626, 83.6%; Grace 268 of 633, 42.3%; 116 cells without a krn row. Grace by the
    leader's time: none of the 102 cells under 1 us, 8 of the 132 from 1 to 10 us, 56 of 103 from 10 to 100 us, 57 of
    88 from 100 us to 1 ms, then 70 to 75%. GPU cells lost by folder: M1_async 21 of 21, L1_095 21 of 21, L1_099 3 of
    18, L1_048 1 and GM_07 1, plus the cells with no row: flash_decode and projected_causal_prefill (their jobs are
    queued), the seven `capacity` cells above, 25 that never ran (their board 12 parts are queued or need another
    pass) and the timeouts (L1_070 at batch 100, L1_077 at batch 1,000, flash_prefill at 100,000, and Grace's
    largest products).
  - The share at 02:35 JST December 8, with flash_decode's rows and more of boards 12 and 13: 1,647 of 2,259 cells,
    72.9%; GPU 1,363 of 1,626, 83.8%; Grace 284 of 633, 44.9%; 44 cells without a krn row (28 GPU, 16 Grace). GPU
    cells lost by folder (lost of cells, the worst ratio to the leader): L1_095 21 of 21 (31.9, torch; measured
    again by the loss part above), M1_async 21 of 21 (15.5, Triton), flash_decode 20 of 21 (21.1), flash_prefill 17
    of 18 (18.7), L1_024_log_softmax 12 of 15 (2.8), projected_causal_prefill 12 of 16 (256, torch),
    projected_prefill 10 of 16 (6.5), L1_023_softmax 8 of 15 (6.1), L1_035_group_norm 7 of 9, GM_02_prefix_sum 7 of
    7 (5.0), L1_003 7 of 12, L1_089_cumsum 6 of 15, L1_096_huber 5 of 18, L1_090 and L1_093 5 of 5 each, L1_038 4 of
    15, L1_050, L1_088 and M1_matmul_f64 4 of 5 each, L1_007 4 of 18, then folders of 1 to 3 (S3_matmul_2_4 at
    34.5, N3 12.7, GM_07 7.2, H2_crc32 7.1, R1 6.8, L1_040 6.6). By cause, the open GPU work in cells: attention
    59 (partly the contest decision), M1_async 21 (the block of a GROUP class tile and the failed-flag gating),
    softmax and log_softmax 20, the scans 28, group and instance norm, and conv_transpose3d at batch 100 and 1,000.
    Grace: flash_prefill 13 of 18, flash_decode 12 of 21, projected_causal_prefill 11 of 13, projected_prefill 9 of
    13, GM_05 7 of 7, L1_004 6 of 6, E1_floor 6 of 7, and the launch floor (none of the 102 cells under 1 us, 7 of
    the 132 from 1 to 10 us).
  - The share at 03:46 JST December 8, with board 14's loss part on a whole node: 1,672 of 2,259 cells, 74.0%; GPU
    1,388 of 1,626, 85.4% (bfloat16 89.7%, float16 87.7%, float32 81.3%); Grace unchanged at 284 of 633, 44.9%; 44
    cells without a krn row. L1_095's 21 GPU cells are held. The GPU's lost cells by folder are otherwise those of
    02:35, led by M1_async 21, flash_decode 20, flash_prefill 17, log_softmax 12, projected_causal_prefill 12,
    projected_prefill 10 and softmax 8; group norm is at 6 of 9 (1.7, torch_compile) and instance norm at 3 of 9
    (1.6).
  - The parts at 05:20 JST December 8 (the `jobs` view): part 119 ended with every cell written (passes 4 and 5 on
    the held line, exit 0); parts 104 and 105 ended at their third pass (exit 1, a failed or loose cell); part 127
    (normalization) was cut at 26 minutes for the sixth and seventh time and part 112 and projected_causal_prefill
    again (exit 124). Part 127 gets no eighth pass on this tree: board 15 measures the folder on the stack whose
    first calls take a second.
- [~] **Board 15, GH200, December 8** {#board-15}: the folders `tail-block` and `bounded-unroll` reach, on the stack
  through its 108th line (`tests/hardware/board15-gh200.plan`: normalization; softmax and its part; layernorm and
  the sums; reductions, scans and M1_async; the losses; cumsum's part; GM_05's part), one place a job, the GPU's
  first. The held line of December 7 ended at 05:56 with under 32 minutes left at 05:22, too short for a half-hour
  job, so it was released and held again for 10 hours on `ai-interact-g` (PBS 4426113; the first try closed at 150 s
  as its node came, `packages/mainboard/ISSUES.md`'s item of December 8). The seven GPU parts are on it
  (`tests/hardware/board15-gh200-held-gpu.toml`, batch `krn-board15-gh200-krn-gpu-519fc44a`, sessions
  `board15:krn:1:0` to `4`, `10` and `11`; records under `krn/krn.py/evidence/bench/board15/gh200-krn/`). Grace's
  parts follow them through `tail-group` and `cpu-row-chunks`, the stack's 110 lines, since both rewrite what a CPU
  does with a reduction: the six of the plan and two added for the folders whose kernels hold long rows, attention's
  and the products' (`tests/hardware/board15-gh200-held-grace.toml`, batch `krn-board15-gh200-krn-grace-a8c3b85f`,
  submitted at 06:21 JST, sessions `board15:krn:1:5` to `9` and `12` to `14`).
  - **A whole-tensor reduction ran on one CPU thread** (found while reading `tail-group`'s Grace check, where the
    loss sessions ended at their 150 s): a kernel with no items loop, such as `krn.lib.losses.mean_of`
    (`total[0] = term(...).sum(axis=1).sum() * scale`), is one region, and `size_class` called every region of a
    place without groups THREAD class while a CPU's `resident_blocks` was 0, so the chunks pass kept one block.
    `explain()` says so by name ("kept one block ... a CPU runs a tile as one thread";
    `tests/hardware/loss_team.py` prints it). Board 13 has L1_094_mse_loss on Grace at 35.5 us a row of 32,768
    elements from batch 10 to 10,000 on 72 cores: 355 ms at batch=10000 beside NumPy's 333.
  - `tests/hardware/cpu-row-chunks.diff` is the general fix: a CPU holds as many blocks at once as its team has
    threads (`CPU.workers`), and a row of a place without groups is GRID class once it cuts into two chunks or more
    of at least `PER_CORE` (16,384) elements, so the chunks pass that cuts a GPU's long row cuts a CPU's along its
    first axis (a chunk a core, partials in a workspace, a second phase that joins them). Against the stack with
    `tail-group`, each tree twice in turn on 18 Grace cores of a quarter GH200
    (`checks-1208-cpu-row-chunks-gh200-mig.toml`, PBS 4426161), the loss of rows of 32,768 float32 elements:

    | batch | stack, us | with the diff, us | NumPy, us |
    | ---: | ---: | ---: | ---: |
    | 1 | 50 | 46 | 16 |
    | 2 | 88 | 50 | 28 |
    | 4 | 160 | 50 | 62 |
    | 8 | 305 | 51 | 124 |
    | 16 | 593 | 52 | 260 |
    | 32 | 1,172 | 89 | 540 |
    | 100 | 3,629 | 234 | 2,100 |
    | 1,000 | 36,100 | 1,980 | 33,000 |

    The relative error is the same or smaller at every batch. On the idle M4 Pro (12 threads) batch 100 goes from
    2,197 to 391 us and 1,000 from 22.3 to 3.3 ms (NumPy 1,400 us and 19 ms), batch 1 unchanged at 30 us. kbench on
    `neon` in the same job, a session a tree and a problem: of 70 cells correct in both trees none is more than 7%
    slower and 43 are more than 10% faster; L1_094_mse_loss at batch=1000 36.2 to 1.99 ms in float32, 40.6 to 2.19
    in float16, 45.5 to 11.4 in mxfp8; L1_100_hinge_loss 38.0 to 2.72 ms; L1_037_frobenius_norm at batch=1 10.3 to
    1.12 ms; GM_05_reduction at n=1000000 335 to 36 us and at n=100000 42 to 22, the smaller sizes alike. The losses
    reach batch=10000 inside the session, six cells the stack never timed. Open: mxfp8 gains 4 times where the
    others gain 18, so its decode is not what the cut spreads; and a call still costs 44 to 50 us at batch 1 where
    NumPy takes 16 (the launch floor, the owner's repeat-launch decision). The whole integration folder exits 0 on
    a quarter GH200 and its Grace cores but for the replay failure the stack had
    (`checks-1208-cpu-row-chunks-integration-gh200-mig.toml`, PBS 4426162 to 4426174), and the same on the M4 Pro;
    ruff, the format check, pyrefly and ty pass on its five files. Listed at 06:19 JST December 8 as the stack's
    110th line.
  - What to expect, from the whole-node check of the two diffs against the stack's 106 lines, alternating in one
    job on the held line (`tests/hardware/checks-1208-tail-block-gh200-held.toml`, handle `h6b170e42f06e86`; a
    whole GH200 and 72 Grace cores, two rounds of the sums agreeing to 1%): L1_047 at 1,000 cubed on the GPU 1,707
    to 1,347 us in float32, 3,820 to 3,057 in the half types, 7,461 to 7,110 in mxfp8, first call 8.3 to 0.7 s; the
    same problem at batch=100 on Grace 3,272 to 1,938 us in float32, 2,042 to 1,362 in float16, 2,115 to 1,316 in
    bfloat16, 7,017 to 5,712 in mxfp8; L1_094_mse_loss at batch=10000 2,494 to 723 us in float32, 1,479 to 603 in
    the half types, 1,565 to 544 in float8_e4m3fn, 6,312 to 4,533 in mxfp8, first calls of 5.5 to 17.8 s down to 0.6
    to 2.5; instance norm at batch=10 529 to 465 us in the half types and 379 to 315 in float8_e4m3fn, first calls
    of 3.2 to 9.8 s down to 0.9 to 1.8 (the stack's mxfp8 cell did not fit the session's 80 s); group norm at
    batch=10 532 to 469 us in the half types and 391 to 326 in float8_e4m3fn; softmax unchanged in every cell.
  - The GPU parts at 06:03 JST: normalization (127g), softmax's part (100g), layernorm and the sums (9g) and the
    reductions and scans (129g) each ended with every cell written inside one half hour (exit 0), where board 14's
    normalization part was cut seven times; the losses were running, and cumsum's and GM_05's parts waited.
  - The share at 06:03 JST with those four parts (boards 15 to 11 against board 9's competitors,
    `board_share.py`): 1,677 of 2,259 cells, 74.2%; GPU 1,393 of 1,626 (85.7%: float32 80.9, float16 88.5,
    bfloat16 90.8), Grace 284 of 633 (44.9%, not measured again yet); 31 cells without a krn row, from 44. Grace by
    the leader's time: under 10 us 234 cells and 5 held (the launch floor, the owner's repeat-launch decision), and
    from 10 us up 279 of 399 held (69.9%), the cells `cpu-row-chunks` reaches.
  - Softmax and log_softmax at the small sizes are host time, read with `tests/hardware/profile_cell.py` on a quarter
    GH200 (`checks-1208-softmax-call-profile-gh200-mig.toml`, PBS 4426242). Board 15 has softmax at 13.6 to 16.1 us
    from batch=1,dim=1 to batch=100,dim=100 and log_softmax at 16.9 to 19.8, where torch reads 8.4 to 11.5 and
    Mojo's float32 softmax 2.3 on the steady series (a native loop that enqueues into a buffer it made once; 7.3 us
    with a synchronize a call). A call is one kernel in both (`tile_softmax`, `tile_weights`) with 0.9 to 1.0 us of
    device time, and 7.4 to 11.7 at batch=1000,dim=1000 of a 17 to 23 us call. Softmax's 13.0 us by function: the
    result's allocation 2.7 (a spare buffer is reused; the cost is the tensor's own objects and its finalizer), the
    held call 1.6, `Hot.current` 1.2, the pinned launch 1.9 in two frames, the keeper 0.7, the rank check 0.4.
    Log_softmax's 18.5 adds what a kernel that can fail pays: `Hot._queue` 2.0 with the caller's origin, the error
    buffer's read 0.7, the expected launch and its object 1.1. So softmax's half cells are held at 1.33 to 1.36 of
    torch already, its float32 cells are Mojo's unless a launch costs under 3.4 us, and log_softmax without its
    `raise` would read about 13 us, inside 1.43 of torch in the cells torch takes 9.6 us or more (the owner's
    decision on whether it should raise).
  - The GPU parts all ended by 06:45 JST with exit 0 (the losses 119g, cumsum 101g and GM_05 7g after the four
    above). The share at 06:55 JST with the seven GPU parts and the first two Grace parts (9n, and 129n still
    writing): 1,681 of 2,259 cells, 74.4%; GPU 1,399 of 1,626 (86.0%: float32 81.3, float16 89.0, bfloat16 91.1).
    The Grace share waits for its eight parts.
  - Attention at the small sizes is host time too. flash_decode at one key reads 43.3 us a call with one kernel and
    1.9 us of device time (`checks-1208-decode-call-profile-gh200-mig.toml`, PBS 4426275), where Triton's whole call
    takes 20: `lib.attention` was the one library function that ran its whole body on every call.
    `tests/hardware/held-attention.diff` holds it (`krn.lib.held`). On a quarter GH200, alternating in one job (PBS
    4426307, us a call): float32 decode 43.4 to 22.4 at 1 key, 43.1 to 22.3 at 10, 58.5 to 41.2 at 100 and 59.4 to
    47.3 at 1,000; prefill 41.9 to 23.2, 43.6 to 20.8 and 81.6 to 82.0; bfloat16 decode 41.6 to 23.0, 43.4 to 22.9
    and 63.4 to 52.4, prefill 41.6 to 22.8 and 46.7 to 23.5; projected_prefill at 1 token 103.4 to 95.2; L1_097 at
    seq=1 51.3 to 26.9. On the M4 Pro: GPU decode 35.5 to 16.9, 36.5 to 18.7 and 61.2 to 51.7, prefill 35.3 to 17.2
    and 34.6 to 17.4; CPU decode 30.1 to 13.0, 33.0 to 14.8 and 59.5 to 35.5, prefill 30.0 to 13.2 and 54.7 to 36.9.
  - Two bfloat16 cells went the other way in that job (decode at 1,000 keys 58.75 to 381.85, prefill at 100 by 100
    76.9 to 298.2): held, the General's contest kept `products` (cuBLAS, never replayed) over `attended`. The cause
    was measured with a new tool, `tests/hardware/held_routes.py` (the contest's first run, its waits, what each held
    call did, the time inside named functions by 64 calls in order, each garbage collection). One generation 2
    collection of 274 to 360 ms over the 1.13 million objects a process tracks after a compile falls inside the
    1,024-call batch (291.6 ms of one group of 64 replays against 290.1 ms of the collection, PBS 4426611), so
    `attended` read 393 to 582 us a call where a call takes 59 to 80. A body that short spends its budget in one
    round, so nothing corrected it. Whether the collection falls in a batch depends on what the process allocated
    before, which is why a job's first process read right and later ones did not, and why a node seemed to matter.
    Measured first and not it: the cut of `_taking` (20 ms), a batch of one call (the first run was 167 us and the
    batches 256 and 1,024 calls, PBS 4426458), page-locked error buffers (767 to 1,023 leases in 1.2 to 4.1 ms,
    PBS 4426526), the tool's counters (PBS 4426551) and the driver's launch call (4.8 ms for 1,536 launches, PBS
    4426591). The two diffs written for the second and third of those were removed.
  - `tests/hardware/contest-collector.diff` is the fix: `_timed` keeps the cyclic collector off for a batch and its
    wait, as `timeit` does. Alternating two trees in one job on a quarter GH200 (PBS 4426643, `MIG 1g.24gb`): with
    it `attended` is kept in 5 of 5 processes (decode 59 and 60 us, prefill 80), without it `products` in 4 of 5,
    each with a collection of 343 to 360 ms. The integration tests of attention, the General and its dispatch pass
    there with both diffs. On the M4 Pro the choice is `attended` in 16 of 16 runs on the GPU and the CPU in both
    trees, and no contest had a full collection. Both diffs are the stack's lines 111 and 112. Every General's
    contest was open to the same reading (matmul, the convolutions, the losses), at random by process, so some
    lost cells of earlier boards may have been a slower body kept.
  - Open beside it, each read and none fixed: a full collection of 0.3 s also falls in a user's loop after a
    compile (freezing the compiler's objects after a compile, `gc.freeze`, is the idea to measure, with the
    collections a first call pays); on the Apple GPU launches into one reused output do not overlap (276 us of
    device time a call against 144 with a fresh output), so the Mac's contest reads `attended` at 246 to 268 us
    where a steady call takes 153, and `products` at 200 to 468 where it takes 294; on a CPU `products` builds 3
    `Hot` objects a call at 27 us each.
  - Grace part 100n ended with exit 1: L1_016 at 10,000 cubed overran 180 s in all four types, the product on Grace
    the owner decides on (a vendor BLAS route). Its other rows are in. Grace part 97n (the attention folders) ended
    with exit 124, out of its time; board 16's 97n measures the same folders on the newer stack.
  - The share at 08:05 JST December 8, board 15's rows over the older boards': 1,688 of 2,259 cells (74.7%). The
    GPU holds 1,399 of 1,626 (86.0%: float32 81.3, float16 89.0, bfloat16 91.1); Grace holds 289 of 633 (45.7%;
    float32 232 of 542), with 434 Grace cells still from older boards. On Grace 229 of the 344 lost cells are ones
    where the fastest other takes under 10 us and krn 5.4 to 10.4: the launch floor of a CPU place, which waits on
    the owner's decision about a native repeat-launch path. The GPU's losses by family: M1_async_copy_pipeline 21,
    flash_decode 20, flash_prefill 17, projected_causal_prefill 12, log_softmax 12, projected_prefill 10, softmax 8,
    L1_003 7, GM_02 7 (no krn row in board 15), L1_089 6, and L1_090 to 093 5 each.
  - The one cost: the float32 norms are 5 to 6% slower with the bound (instance norm 814 to 862 us, group norm 835
    to 874, and 1.035 on a quarter node), and group norm's mxfp8 1,804 to 1,843. Open: which loop of `centered`'s
    float32 nest paid for its whole unroll, read from the kept modules of both trees.
- [~] **Board 16, GH200, December 8** {#board-16}: the folders the stack's lines 111 to 113 reach, on the held line
  (PBS 4426113, `ai-interact-g`, until 15:25 JST). `tests/hardware/board16-gh200.plan` and `board16-gh200-held.toml`.
  - Parts 97g and 97n: the attention folders (L1_097, flash_attention, attention_block) with `contest-collector` and
    `held-attention`, queued behind board 15's last Grace part.
  - The scans (L1_090 cumprod, L1_091 reverse, L1_092 exclusive, L1_093 masked cumsum). Board 15 reads them at 22 to
    29 us at the small sizes against Triton's 13.6 to 15.5 (ratios 1.47 to 1.54) and 670 to 716 us at 10,000 rows of
    10,000 against Triton's 234 to 236; the masked cumsum 75 to 94 and 1,010 against 13.8 to 16.4 and 352.5. Measured
    on quarter GH200s before any change:
    - a profile of a call (`tests/hardware/profile_cell.py`, PBS 4426701): the held reverse cumsum at one value
      takes 20.4 us, all host time: `CUDADevice._allocate` 4.74 (two allocations, the chunks' folds `parts` and the
      output), `HeldCall.__call__` 2.18, `_placed` 1.62, `Hot.current` 1.24, `PinnedCall.__call__` 1.02. The masked
      cumsum is not held (`where=` calls `row_scan` directly) and makes two launches, the bench's compare and the
      scan: 60.6 us at one value.
    - the declared kernel against the library (PBS 4426723, float32): L1_089's `cumsum(1)` kernel takes 6.2 / 22.0 /
      1,095 us at 1 / 1,000 squared / 10,000 squared on a 1g slice, the library's reverse, exclusive and product
      scans 20 / 24 to 25 / 3,048 to 3,236. The kernel's block has 128 lanes of 9 registers; the library planned
      1,024 lanes a block for rows of 4,096 values or more.
    - the plan's constants (`tests/hardware/scan_plan_sweep.py`, new: every combination of
      `krn.lib.tensor_scan`'s constants over shapes, the reverse cumsum not held, by `profile_call`). Lanes of 1,024
      / 256 / 128 / 64 (PBS 4426744, device us): 10,000 rows of 10,000 take 2,742 / 1,292 / 1,173 / 1,128, 100 rows
      of 100,000 take 326 / 187 / 174 / 172, one row of 1,000,000 takes 32.6 / 19.3 / 17.8 / 17.4. The half types,
      whose lanes were halved, read the same shape: 10,000 rows of 10,000 take 1,469 at 512 lanes and 915 to 964 at
      64 to 128. `ROW_BLOCKS` of 1,048,576 was worse everywhere. The M4 Pro's GPU: 11,684 to 7,466 at 10,000 rows
      of 10,000 and 1,420 to 799 at 100 rows of 100,000.
    - a row whole against cut (PBS 4426756; the old plan / 128 lanes cut / 128 lanes whole): 1,000 rows of 10,000
      take 391.5 / 176.6 / 128.3, one row of 100,000 takes 8.8 / 4.6 / 118.3. A block walks its row a step after a
      step, so few long rows want chunks and rows that fill the device want one launch. On Grace 100 rows of 10,000
      take 236.5 / 245.6 / 165.0 a call and one row of 100,000 takes 84.7 / 82.1 / 242.5.
    - the least steps of a chunk (PBS 4426779, 1 / 4 / 8 / 16): 8 keeps rows of 4,000 to 10,000 whole in one launch
      (one row of 10,000: 55.3 / 55.8 / 36.6 / 36.7 us a call on the Hopper, 64.1 / 66.6 / 53.5 / 53.0 on Grace,
      78.7 / 75.4 / 40.0 / 40.3 on the M4 Pro's CPU) and still cuts a row of 100,000.
  - `tests/hardware/scan-plan.diff`: a block of 128 lanes at most for every element type, and a row cut only into 4
    or more chunks of 8 steps or more. 1,000 rows of 100,000 take 1,253 us where the old plan took 2,782. The scan
    integration tests (eight files) exit 0 on a quarter GH200 (PBS 4426803) and on the M4 Pro, with the one known
    expected failure; ruff, pyrefly and ty pass and the rules gate's findings equal the base's. kbench sessions of
    L1_scan, L1_089_cumsum and GM_02_prefix_sum alternated with the 112 lines in one job a place
    (`checks-1208-scan-plan-abab-gh200-mig.toml`, PBS 4426804 on a 1g slice and 4426807 on Grace, two rounds a
    tree): at 10,000 rows of 10,000 the float32 reverse cumsum goes from 3,341 to 1,345 us, exclusive 3,378 to
    1,208, cumprod 3,200 to 1,207 and masked 4,505 to 2,558; the half types 1,664 to 1,790 before and 909 to 1,158
    after; mxfp8 5,838 to 6,129 before and 3,910 to 4,056 after. GM_02 at 10,000 values goes from 36.4 to 24.0 us
    on the GPU (one launch where two ran) and 61.9 to 44.8 on Grace, at 100,000 from 42.6 to 34.9. L1_089, whose
    kernel the plan does not reach, is unchanged, and every other cell moves inside the noise of cells whose plan
    is the same in both trees (the float32 cells at 1,000 squared read 26 or 29 us in either tree; a one-value
    scan on Grace reads 22.3 to 25.4). Listed as the stack's 113th line.
  - `tests/hardware/scan-whole.diff`: a scan of one chunk a row launched `scan_rows` with an allocation for the
    chunks' folds, which it never reads (2.4 us of the 20.4 us call above). `scan_whole_rows` takes no folds, over
    one helper `_scan_chunk` both kernels share. On the M4 Pro, alternating trees twice (`profile_cell.py`): the
    GPU's reverse cumsum at one value 14.95 and 15.09 to 12.21 and 12.16 us, cumprod 15.27 to 11.86, masked 54.8 to
    48.9; the CPU's 12.03 to 9.55, 11.42 to 9.02 and 41.8 to 36.4. The scan integration tests exit 0 on the M4 Pro;
    the GH200's tests and A/B are PBS 4426941, 4426942 and 4426945.
  - Seen on the M4 Pro during that A/B: in one process of four the contest read `scanned` at 172.7 us where a
    call takes 13 and kept `mpsgraph_scan` (66.8 us a call), the open item on the Apple GPU's contest readings.
  - What the two diffs cannot hold on the GPU, by the fastest other of board 9 (float32): L1_089 at 1.9 to 3.9 us
    (Mojo) and GM_02 at 9.2 to 11.1 (torch) are under a held call's host time, 18 to 20 us; cumprod's small sizes
    need 12.8 to 19.3; the masked cumsum is two library calls, a compare and a scan, against Triton's one kernel
    (13.8 to 16.4), and its scan is not held.
  - Part 97g ended at 09:12 JST with its rows whole: L1_097, flash_decode, flash_prefill, projected_prefill and
    projected_causal_prefill on the Hopper, 104 correct rows, 32 named capacity rows and 4 timeouts
    (projected_causal_prefill at 100,000 tokens, a warm call of 34 to 46 s). Its exit is 1 by those four overruns.
    At exit three `HeldFailures.__del__` raised `'NoneType' object has no attribute 'give'`
    (`core_stream.give_mapped`): the stream's pool is gone before the held error buffers at interpreter exit
    (docs/leaderboard-bugs.md).
  - Part 97n was killed four minutes in (exit 137) after flash_prefill's 10,000 queries on Grace (87 to 117 ms a
    call), in the 100,000 query cell. The Hopper refuses that cell by name when the device has no 6.2 GB free; on
    Grace the same arrays are host memory, which Linux grants until the job's limit kills the session, so the
    rest of the part (flash_decode and attention_block on Grace) has no rows. kbench's estimate counts a folder's
    inputs and outputs (51 MB a tensor here), not what the version allocates. Open: a bound on a CPU place's
    allocations that ends the cell with a named capacity row.
  - Board 15's part 1n (L1_matmul and L1_001 on Grace) ended at 29% by its bound (exit 124); its `again` pass
    started on the held line at 09:16 JST and ended the same way at about 40%, with four failed cells; a third
    pass started at 09:59 JST.
  - Parts `scang` and `scann`: L1_scan, L1_089_cumsum, GM_02_prefix_sum, R1_scan_cumsum_inclusive_exclusive and
    C2_block_handoff through `scan-plan` (the 113th line) on the held line (`board16-gh200-held-scan.toml`, the
    pass `scan` of the plan), both exit 0.
    - Hopper, float32 at 10,000 squared against board 9's fastest other: cumprod 285.7 us (235.3, held),
      exclusive 286.2 (235.6, held), reverse 343.0 (234.4, 1.46: lost by 8 us) and masked 596.5 (352.5, lost).
      At one value 21.7 / 22.4 / 22.1 us and masked 74.4; GM_02 at 10,000 values 24.2. Open: why reverse is 17 to
      20% slower than exclusive at that size, and the masked scan.
    - Grace: 11 of the 32 cells another language ran are held, two of five in each L1 folder (the two largest
      sizes) and one of six in GM_02. The small cells are numpy's at 1.3 to 2.1 us against 10 to 26 for krn,
      which is the launch floor of a CPU place (the owner's decision on a native repeat-launch path).
  - `scan-whole.diff` on quarter GH200s. The scan integration tests exit 0 (PBS 4426941). kbench sessions in turn
    on a 2g slice (PBS 4426942): every small cell reads 0.76 to 0.84 of its time before (float32 reverse 22.3 to
    18.6 us, exclusive 22.8 to 19.2, cumprod 22.1 to 17.7; the half types 19 to 20 down to 15 to 16; 1,000 squared
    27.2 to 23.0; masked 74.9 to 67.4; GM_02 float32 24.3 to 19.6), 10,000 squared reads 0.97 to 1.01, and one cell
    regresses: cumprod of float16 and bfloat16 at 10,000 squared, 756 to 862 us (1.14). It is device time
    (`profile_cell.py`, PBS 4427061: 758.6 us in `scan_rows`, 859.2 in `scan_whole_rows`; float32 cumprod 1,078 in
    both, float16 reverse 963 and 960). The two kernels' kept PTX loops are the same instruction for instruction
    (the first constant's register, the labels and the shared array's name differ; 219 and 146 registers
    declared). Where the output lands does not matter (`tests/hardware/scan_placement.py`, new, PBS 4427085: 857 us
    with 0, 4,096, 40,000, 65,536 or 2,097,152 bytes allocated before it). The SASS of both loops (PBS 4427248,
    `profile_cell.py` with `SASS=1`) is 218 instructions of the same opcodes in another order: other registers,
    and the products and the half conversions placed differently around the shuffles and the stores. So the cell
    is the assembler's ordering of the same loop, and stays open as that. Listed as the stack's 114th line, since
    every other cell reads the same or faster.
  - The float32 small cells. On boards 14 and 15, in 19 folders of krn's own kernels the smallest float32 cell
    costs 2.6 to 6.6 us more than float16 (L1_089: 11.1 against 6.0). Measured, in order:
    - not the launch path of the type (`profile_cell.py` alone, PBS 4426998: float32 6.16, float16 5.92, bfloat16
      5.96 us), not the order of types in a process, their 3,000 earlier calls, their tensors alive or
      `with device:` (PBS 4427023 and 4427056: 6.0 to 6.5 us), and not on the M4 Pro with both places in a session.
    - in a kbench session the kernel's second float32 user is the slow one: mxfp8 first 11.3 and float32 last 11.1
      on board 15 (both 128 calls a batch where the half types make 256, and float32's first call takes 0.8 ms, no
      compile); float32 first 6.4 and mxfp8 last 21.6 in a session of one value (PBS 4427056). The isolated call
      shows it too (18 us against 11.8).
    - whole sessions under cProfile (`tests/hardware/top_functions.py`, new, PBS 4427073): the same own time a
      call in every launch function, and 30,507 `Hot.take` for 24,245 pinned launches where the cells alone make
      one a launch. Python's collector is paused in a timed series, so it is not that.
    - `tests/hardware/launch_paths.py` (new: a pytest plugin that counts, test by test, the calls a hot launch
      took, those it refused with the reason, those a recent launch served and those a launcher built; PBS
      4427185): every cell makes its own hot launch but the second float32 user, which the first one's hot launch
      takes as a call of other tensors of the same views. That hot launch keeps its place behind the newer ones,
      and a call asks them in order: 32,232 refusals for 10,742 calls in the mxfp8 cell of the one-value session
      (three a call), and in the folder's whole session 36,072 / 26,164 / 25,276 / 18,658 refusals in the float32
      cells at 1 / 10 / 100 / 1,000 squared. A refusal costs 2.6 to 3.3 us on Grace.
  - `tests/hardware/hot-first.diff`: `Hot.take` says how it matched, and a hot launch that takes a call of other
    tensors goes first in its kernel's list (`Placed.lead`), as one made for the call would. Calls of the very
    tensors keep the order, so argument lists that alternate still meet their own. On the M4 Pro (one place a
    session, L1_089 at one value): the mxfp8 cell's refusals go from 14,343 to 9 on the GPU and 54,480 to 9 on the
    CPU, whose cell goes from 11.5 to 7.28 us; the other cells read the same. On quarter GH200s, sessions in turn
    twice: Grace (PBS 4427236, L1_089 and GM_05) reads its float32 cells at 0.54 to 0.91 of their time (L1_089 at
    one value 9.9 to 5.3 us) and none slower; the Hopper reads the median float32 cell at 0.694 (PBS 4427233,
    L1_089, L1_040, GM_07) and 0.633 (PBS 4427234, GM_05, GM_06, L1_047). Two mxfp8 cells read slower with it
    alone (GM_07 at 100 by 100, 11.3 to 12.1 us up to 15.6 to 16.6; GM_06 at 100,000 values, 22.9 to 23.4 up to
    26.1 to 26.2), which `hot-values` ends. Every integration test: six jobs on quarter GH200s (PBS 4427885,
    4427887, 4427888, 4427892, 4427894, 4427895), five exit 0 and one exits 1 by the one replay test that fails on
    the stack before, as the M4 Pro's suite does. Listed as the stack's 115th line.
  - `tests/hardware/hot-values.diff`: a hot launch that took a call of other tensors went on holding the other
    values (a float, a struct) of the call it was made from, so the taking caller's equal number of another object
    sent every later call through the comparisons of `_match` instead of the identity test. `launch_paths.py` now
    splits the taken calls into `the same objects` and `compared`: with `hot-first` alone the two slower mxfp8
    cells make every `decode` call a compared one (PBS 4427388 and 4427481), and on the M4 Pro's CPU the compared
    calls of the session go from 40,291 to 806. `Hot._hold` now holds the taking call's tensors and other values
    together. Three trees in turn twice on quarter GH200s (the stack, with `hot-first`, with both): against the
    stack the median float32 cell reads 0.658 with 11 of 13 faster (PBS 4427630; L1_040 in mxfp8 at 10 to the 4th
    38.0 to 38.6 us down to 22.3 to 22.5, GM_07 in mxfp8 at 100 by 100 back to 11.4 to 12.5) and 0.595 with 16 of
    17 faster (PBS 4427713; GM_06 in mxfp8 at 10,000 values 33.5 to 35.0 down to 22.1 to 23.6); no cell is slower
    in both rounds past 4.1%, a bfloat16 cell that moves as much between two sessions of one tree. Grace against
    `hot-first` (PBS 4427631): 12 cells faster, 6 slower by at most 1.1%. One cell is not explained: on the M4
    Pro's CPU L1_040 in mxfp8 at 100 to the 4th reads 36.6 to 37.4 ms before and 41.1 to 41.2 after in both rounds
    (the Hopper's same cell reads 0.998, and a probe file was linted on the Mac during those rounds). Every
    integration test on the tree with both: six jobs (PBS 4427523, 4427524, 4427526, 4427527, 4427529, 4427532)
    and the M4 Pro's suite, each failing only the one replay test. Listed as the stack's 116th line.
  - `tests/hardware/host-bound.diff` (kbench): part 97n died at exit 137 because Linux grants an array of any size
    and kills the process once its touched pages pass the job's limit, and kbench's size gate counts a folder's
    declared inputs and outputs, not what a version allocates. Measured first (`tests/hardware/host_bound_probe.py`,
    new, PBS 4427648, a 25 GiB job): `MB_JOB_MEMORY_BYTES` and the group's `memory.limit_in_bytes` both read
    26,843,545,600, `RLIMIT_DATA` is unlimited, and under a bound NumPy raises `Unable to allocate 40.0 GiB` while a
    kernel still runs on both places. The diff sets a benchmark session's `RLIMIT_DATA` to the host budget at its
    first benchmark item, on Linux, and the budget now also reads the limit of the process's control group. The
    two attention folders on Grace in a 25 GiB job (PBS 4427706): exit 1 where the part exited 137, 196 rows, the
    cells that outgrow the job ending as `capacity` rows that name the allocation (`Unable to allocate 6.21 GiB`
    to `13.1 GiB`), flash_decode 28 correct, flash_prefill 20 correct up to 10,000 queries. Twelve other languages
    each write a correct row under the bound (PBS 4427712). The rules gate then moved the call from the collection
    hook to the first item's setup, checked again by PBS 4427973. Listed as the stack's 117th line.
  - `tests/hardware/held-failures-exit.diff`, built and **not listed**: part 97g's log ended with three `Exception
    ignored while calling deallocator HeldFailures.__del__` (`'NoneType' object has no attribute 'give'`). The diff
    gives a pinned launch's quiet error buffers back from a `weakref.finalize` instead of `__del__`. Four forms
    read no such line in either tree (PBS 4427735, 4427875, 4427905 with `tests/hardware/exit_held.py`, new, and
    4427920), so the change is unmeasured and waits for a session that shows the error on the stack.
- [~] **Board 17, GH200, December 8** {#board-17}: the folders a faster reused launch reaches, on the stack through
  `host-bound` (117 diffs; `tests/hardware/board17-gh200.plan`). By board 16's rows a call 4 us faster would hold
  45 more float32 cells on Grace and 27 on the GPU (`tests/hardware/board_share.py`), where krn holds 291 of 633
  (46.0%) and 1,416 of 1,626 (87.1%), 75.6% of 2,259 together. Five parts on the held line in turn
  (`board17-gh200-held.toml`: `an` Grace's activations and small folders, `ag`, `sg` with `scan-whole`, `ng`, `rg`)
  and three Grace parts on debug-g (`board17-gh200-debug.toml`, PBS 4428019, 4428022, 4428023: `en`, `97n` again
  through `host-bound`, `rn`), dispatched at 11:22 JST.
  - Cells without a krn row: `tests/hardware/board_gaps.sql` lists the cells another language ran correctly where
    krn has no row on that place. It found 12, none ever given a krn session: on the GPU L1_050 at batch 10,000,
    L1_069 at 1,000, L1_073 at 100 and average pooling in 1, 2 and 3 dimensions at their smallest batches, on Grace
    the same pooling cells. Three more parts cover them (`board17-gh200-held-gaps.toml`: `pg`, `cg`;
    `board17-gh200-debug-gaps.toml`: `pn`, PBS 4428076).
  - With `an` and `ag` in: GPU 1,416 to 1,423 of 1,626 (87.5%), Grace 291 to 292 of 633 (46.1%), 1,715 of 2,259
    together (75.9%). GM_05's small Grace cells went from 9.9 to 6.2 us a call; Grace's other small cells stay at
    4.35 to 5.5 us a call against NumPy's 0.3 to 3, the launch floor that waits on the owner's word (a native
    repeat-launch path for the CPU places).
  - Grace cells that got slower between boards (an observation, no cause yet): from boards 10 to 12 (the stack
    through line 101) to boards 13 to 17, 159 Grace cells read 1.25 times slower or more by over 4 us, and 8 went
    from held to lost: GM_01_vector_add at 100,000 values (10.0 to 22.5 us; NumPy 12.0), E1_floor at 100,000 (10.1
    to 22.7; 8.2), L1_048's mean at 1 and 1,000 values (4.8 to 10.0, 5.6 to 10.4), L1_040's layer norm at 1 and
    10,000 (13.5 to 21.5, 22.0 to 38.2), L1_051 and L1_052 at 100 cubed (706 to 996). By type: mxfp8 53 cells,
    float32 51, bfloat16 28, float16 21. `checks-1208-grace-moves-gh200-held.toml` times five of these cells on four
    prefixes of the stack (through lines 101, 102, 110 and 117) in turn, twice, on the held whole node.
  - The cells of 4 to 16 chunks have a measured cause: `whole-team` (line 102) runs every Linux CPU launch on a team
    of every core, and on a node's 72 Grace cores that team costs a launch of 4 chunks 20.3 us where a team of 4
    took 7.7, and one of 16 chunks 23.8 against 10.3 (`team_sizes.py` on a whole node, PBS 4423501, December 7). The
    line was listed on its quarter-node and Thor checks (18 and 14 cores), where the two forms were level, although
    this ladder already existed: the mistake was mine. `tests/hardware/team_widths.py` (new;
    `checks-1208-team-widths-gh200-held.toml`) times the forms that could replace it on the whole node: a team of
    the launch's chunks, fixed teams of 18, 36 and 72, a whole team whose idle members never touch the claim counter,
    and a team that grows to a wider launch at once and narrows after 256 narrower launches in a row.
    `tests/hardware/settled-team.diff` (not listed) is the last form in `Teamed`; its 14 CPU integration files exit 0
    on a quarter node (PBS 4428365) and its A/B on the whole node is queued
    (`checks-1208-settled-team-gh200-held.toml`).
  - The one-value float32 cells have a measured cause too, and it is the session's order, not a line of the stack.
    A profile of the mean of one value on a quarter node read the same call path through line 101 and through line
    117 (PBS 4428666). A bench session runs a problem's types in turn and float32 last, and until `hot-first` and
    `hot-values` (lines 115 and 116) a kernel's fourth type paid for the three kept before it on every call: the
    mean as the fourth type reads 5.0 us a call on the 117-line stack (PBS 4428691) against the 10.0 to 10.4 of
    boards 13 to 15. The plain kernels with this signature (GM_05, GM_06, GM_07, the cumulative sum) have not been
    measured since those two lines.
  - The held library functions kept the same fault past line 117: `Held` asked its four kept recordings newest
    first and a recording that answered kept its place. The mxfp8 cell of `krn.la.normalize` normalizes an unpacked
    float32 tensor, so its recording answers the float32 cell, after two refusals a call that each compare a
    `partial` by its function and bound values. `tests/hardware/held-lead.diff` (the stack's 118th line) puts the
    answering recording first and has it hold the values that matched by comparison, so the next call matches by
    identity. The layer norm in us a call, alone and as the session's fourth type, 117 lines to 118 (PBS 4428874
    and the M4 Pro): Grace at 1 value 11.77 to 12.10 and 23.79 to 12.12, at 10,000 values 20.08 to 20.18 and 32.06
    to 20.23; Hopper at 1 value 14.99 to 14.59 and 27.43 to 14.82, at 10,000 values 15.09 to 15.06 and 27.50 to
    15.34; M4 Pro CPU 7.42 to 7.67 and 15.92 to 7.81, GPU 13.38 to 12.19 and 20.63 to 12.59. Ten integration files
    exit 0 on the M4 Pro and on a quarter GH200 (PBS 4428875).
  - `tests/hardware/board_fourth_type.sql` (new) lists the GH200 cells whose float32 row is 1.3 times and 4 us or
    more above both half types in krn's newest board: 80 cells. On the GPU: L1_matmul 13, L1_loss 9,
    M2_mbarrier_phases 5, GM_06_conv1d 5, L1_normalization 5, axis_operations 4, GM_05_reduction 4, GM_07_transpose
    4, S3_matmul_2_4 3, M1_async_copy_pipeline 3, L1_040_layernorm 2 and four folders with 1. On Grace: L1_reduction
    6, L1_matmul 3, L1_089_cumsum 2, GM_06 2, GM_07 2 and four folders with 1. Many of these rows predate
    `hot-first`; board 18 measures the folders again.
  - L1_051 and L1_052 (argmax and argmin at 100 cubed, 706 to 996 us on Grace) are an observation with a shown
    mechanism, not yet a measured cause on Grace: the kernel's geometry is 3 blocks, `whole-team` set the least
    chunks of a parallel launch to 4, and `_step` then runs the 3 heavy chunks as one
    (`tests/hardware/chunks_seen.py` shows it on the M4 Pro with a least of 4). The bisect's step from line 101 to
    102 is the measurement.
  - The bisect (a held job, four prefixes in turn twice, us a call in float32) agrees: GM_01 at 100,000 values reads
    10.0 through line 101 and 22.2 through lines 102, 110 and 117, E1_floor 10.5 and 22.8, the layer norm at 10 to
    the 4th 21.6 and 30.6, argmax at 100 cubed 716.6 and 991.2. The mean of one value reads 4.8 to 5.0 on all four,
    as a session of one cell has no other type before float32. The same line made the mxfp8 cells faster, whose
    decode and operation alternate widths: the layer norm 184.7 to 74.0, argmax 2,234 to 962.
  - The forms on the whole node (`team_widths.py`, a held job, twice; us a launch of 4 chunks, then a wide and a
    narrow launch in turn): a team of the launch's chunks 7.9 and 2,206 a pair (55 threads born); a fixed team of 18
    9.9 and 31.6; of 36 13.3 and 37.7; every core 21.1 and 52.8; every core with idle members that leave the claim
    counter alone 13.8 and 37.3; the settled team 7.8 and 54.1. Waking a team costs by its width, about 0.2 us a
    thread, and the shared claim counter another third of the whole team's cost.
  - `settled-team` is the stack's 119th line. The A/B on the whole node, 117 lines against the same with the diff,
    sessions in turn twice (us a call in float32): GM_01 at 100,000 values 22.3 and 22.0 to 11.1 and 10.5, E1_floor
    22.8 and 22.6 to 11.2 and 11.5, the layer norm at 10 to the 4th 31.6 and 31.5 to 21.8 and 22.4, gelu at 100
    values 21.4 and 21.3 to 16.8 and 17.1. The cells the whole team made faster keep it (the sum over a dimension at
    100 cubed 33.0 and 32.5 to 34.1 and 31.9; the layer norm in mxfp8 73.1 and 76.5 to 65.3 and 65.7), and no cell
    of 34 is slower in both rounds past 5%. Not built: the gate on idle members, which would take a pair in turn
    from about 54 to 37 us on 72 cores for cells that alternate widths.
  - Argmax and argmin at 100 cubed stay at 991 with `settled-team`, as the rule of 4 chunks is in `_step`.
    `tests/hardware/work-chunks.diff` (the stack's 120th line) makes the rule one of work: a launch is one chunk
    when its whole work is under 4 chunks of 8,192 elements, and an item that runs a `for` loop counts the elements
    it walks. The A/B on the whole node, 118 lines with `settled-team` against the same with the diff, sessions in
    turn twice (`checks-1208-work-chunks-gh200-held.toml`): argmax at 100 cubed 990.6 and 990.2 to 363.6 and 361.8
    us a call in float32 (716.6 through line 101), 1,110 to 407 in float16, 1,250 to 458 in bfloat16, 956 and 962
    to 418 and 412 in mxfp8, argmin the same; argmax at 10 cubed stays one chunk (8.2); GM_06_conv1d in mxfp8 at
    10,000 values 95.9 and 95.1 to 83.7 and 82.9, and the other 19 cells within 3%. Its 14 CPU integration files
    exit 0 on a quarter node (PBS 4429073) and on the M4 Pro. What it does not fix: a kernel that can fail keeps
    blocks of 256 threads on a CPU (`plan._walks_alone`), 4,096 items a block, so 10,000 heavy items are 3 chunks
    on 72 cores.
  - That limit is measured (`tests/hardware/fail_blocks.py`, new: the argmax and a gather by
    `schedule.element_threads` and `schedule.unroll`; a quarter node's 18 Grace cores, PBS 4429395, twice): the
    argmax at 100 cubed takes 357 and 362 us a call on blocks of 256 threads, 109 and 112 on 64, 89 and 78 on 16, 66
    and 68 on 4; at 300 cubed 2,071 against 1,825, 1,370 and 1,508; a gather of 1,000,000 items reads 158 to 161 on
    all of them. The boards show the same shape wherever a kernel can fail: on Grace the md5 rows of H2_hash take
    1,625 us at 10,000 keys and 979 at 100,000, sha256 2,636 and 1,567, xxh64 147 and 97, GM_06_conv1d 50.9 at
    10,000 values and 36.5 at 100,000. `tests/hardware/narrow-blocks.diff` took four forms.
    The first gave such a kernel's block fewer threads by the launch's count (the M4 Pro's argmax at 100 cubed: 3
    chunks and 152.9 us to 25 chunks and 108.8). It was wrong: the threads of a block are compiled into the kernel
    and the grid is planned at each launch, so a kernel compiled at one count and launched at another ran half its
    items, and a launch of a few items put them all in one lane, where one failure ends the others. Three
    integration files failed on the quarter nodes (PBS 4429459 assertions, 4429462 raise statements, 4429464
    narrow floats; `schedule.element_threads` set by hand does not show it, since the setting is part of what
    compiles). My mistake was planning a compile-time fact from a launch-time number without reading where the
    threads are used. The second form shortened every run of a block of several threads to one item: an item with
    no loop then pays for its thread, the gather of 10,000 items going from 8.0 to 19.6 us on the M4 Pro. The third
    form shortened the run only where an item runs a loop of its own (`space.loops`, which `_cpu.Program.looped`
    now calls too: a `for`, a `while` inside the run's own `while`, or a loop of a called function). On 18 Grace
    cores it took the argmax at 100 cubed from 355 to 78 to 85 us with the gather level (PBS 4429843), but on the
    whole node (`checks-1208-narrow-blocks-gh200-held.toml`, the held job of 14:32) GM_06_conv1d, whose loop is a
    few taps, went from 46 to 79 us at 10,000 values and from 30.5 to 44 at 100,000: a loop says nothing of how
    much an item walks. The fourth form, the one kept, states the floor in work: a run walks at least 16 elements,
    not 16 items. The CPU backend hands the plan the elements an item walks (`_cpu._walked`, the count `_step`
    already used), the run is planned at each launch and the threads stay what the kernel compiled with. Against
    the 120 lines, sessions in turn twice on the whole node's 72 Grace cores (the held job of 14:55, read by the
    rows written after it, since the folder also keeps the third form's): the argmax and argmin at 100 cubed 356
    to 44 us in float32, 407 to 48 in float16, 457 to 51 in bfloat16, 420 to 102 in mxfp8; H2_hash's md5 rows 815
    to 77 at 10,000 keys and 232 to 69 at 1,000, sha256 rows 1,317 to 113, xxh64 rows 79 to 24, crc32 blocks at
    1,000 keys 12,575 to 3,250 and 3,307; GM_06_conv1d, GM_01, GM_03, max pooling at batch 1 and the sum over a
    dimension level, no cell of 35 slower past 5%. On 18 cores (PBS 4430265) the argmax 360 to 368 against 81 to
    84, at 300 cubed 2,093 and 2,200 against 1,699 and 1,707, the gather level at three sizes. On the M4 Pro the
    argmax 152 to 127 and the gather 8.0 to 8.2. ruff, pyrefly and ty are clean, and the rules gate finds nothing
    new. The whole integration folder on six quarter nodes (PBS 4430253 to 4430264) and on the M4 Pro has one
    failure on each, the kept receipts' replay, which fails without the diff too (the receipts are re-recorded
    when the stack lands). Listed as line 122 of stack.txt at 15:27 JST; the tree of the 122 lines is the tree the
    checks ran. Open: `explain()` plans without the tensors and still names a run of 16 items.
  - A test that read its job's checkpoint. The third form's integration job int4 (PBS 4429868) failed
    `test_resume_keeps_distinct_cpu_allocations_even_at_the_same_core_count` with 4 rows where it wants 2. Not the
    diff: the test's three bench sessions inherit the job's `MB_CHECKPOINT`, which outlives the run, and kbench
    restores a checkpoint's receipts into the folder it resumes from, so a resubmitted job or a second run in one
    job finds earlier receipts. Alone on a quarter node, five times in each of two trees, it passed once, the
    job's first run (PBS 4430103). `tests/hardware/resume-test-checkpoint.diff`, line 121 of stack.txt, gives the
    sessions a checkpoint under the test's temporary folder: four runs of four pass in one job where the control's
    second run fails (PBS 4430145).
  - An observation from that A/B, no cause yet: one session of the sum over a dimension in mxfp8 read 626 us a call
    in batches of 2 calls where its other round and both rounds of the base read 91 in batches of 16, and its
    isolated calls read 151 as the others'. Rows whose steady reading is over twice the isolated calls' median are
    rare on Grace and older than these lines: 1 of board 15's 898 rows and 5 of board 17's 1,467 (tanh and elu at
    1,000 squared, gelu at 100 squared, GM_02 and E2_gamma at 100,000 values; 280 to 650 us against 83 to 190).
    A batch is back to back, so it is no wake after a pause.
  - Parts: `an`, `ag`, `sg`, `ng`, `pg`, `pn`, `en` and `rn` exit 0. `rg` stopped at its walltime 36% in (exit 124)
    and its other pass was cancelled for board 18's, which measures the same folders one line later. `cg` and `97n`
    stopped at their walltimes too (exit 124), `97n` with three failures to read.
  - **Read at 13:25 JST with every part in**: GPU 1,433 of 1,626 (88.1%), Grace 308 of 633 (48.7%), 1,741 of 2,259
    together (77.1%), from 75.6% on board 16. By the fastest other's time on Grace: under 1 us 0 of 102 cells, 1 to
    10 us 8 of 132, 10 to 100 us 64 of 103, 100 us to 1 ms 69 of 88, 1 to 10 ms 71 of 86, 10 to 100 ms 45 of 56,
    0.1 to 1 s 41 of 52, over 1 s 10 of 14. The 234 cells under 10 us are the launch floor (4.35 to 5.5 us a call),
    which waits on the owner's word; without them Grace reads 300 of 399 (75.2%).
  - Cells with no correct krn row, 18: 2 never given a session that finished (the GPU's L1_073 at batch 100, in
    `cg`; Grace's L1_015 at n 10,000), 2 `loose` (Grace's L1_001 at 10,000 cubed and L1_023 at 10,000 squared) and
    14 `timeout` rows that name the bound: on the GPU four transposed or dilated convolutions at their largest
    batches and projected_causal_prefill in float16 at 100,000 tokens; on Grace four written products at their
    largest sizes (the BLAS route, the owner's decision), flash_prefill at 100,000 queries in three types and the
    two projected prefills at 10,000 tokens.
  - What a lower launch floor would hold on Grace, counted on this board's rows: a call 1 us faster holds 7 more
    cells, 2 us 13, 3 us 30 and 4 us 48, of the 234 under 10 us. The floor itself waits on the owner's word.
  - Open, measured but not explained past its plan: GM_06_conv1d on 72 Grace cores takes 46 us at 10,000 values
    and 30.5 at 100,000. At 10,000 the launch is one chunk (4.6 ns a value, serial): the work rule counts an item
    as its arithmetic and the elements of the largest tensor an item, which is one for a convolution, so the taps
    an item walks are not counted. The fourth form of `narrow-blocks` leaves it as it was.
- [~] **Board 18, GH200, December 8** {#board-18}: the folders of the 80 fourth-type cells, on the stack through
  `held-lead` (118 diffs; `tests/hardware/board18-gh200.plan`). The Hopper parts first, on debug-g
  (`board18-gh200-debug.toml`, PBS 4428976, 4428978, 4428987, 4428993, dispatched at 13:05 JST): `g1` GM_05, GM_06,
  GM_07, M1_async_copy_pipeline, M2_mbarrier_phases, L1_040 and L1_loss; `g2` L1_normalization, axis_operations,
  S3_matmul_2_4 and attention_block; `g3` L1_matmul; `g4` L1_convolution. The Grace parts run through
  `work-chunks` (120 diffs), dispatched at 13:31 JST: `n1` (the activations, GM_01, GM_04, GM_05, the two gelus and
  the layer norm), `n2` (E_functions) and `n3` (L1_reduction, L1_scan, L1_089 and GM_02) on the held line in turn
  (`board18-gh200-held.toml`), and on debug-g (`board18-gh200-debug-grace.toml`, PBS 4429273, 4429276, 4429278,
  4429282, 4429286) `n4` (GM_06, GM_07, GM_03, the hashes, L1_047 and C3_grid_sync), `n5` L1_loss, `n6`
  L1_normalization, `n7` (L1_016, the softmaxes, two convolutions and M1_async_copy_pipeline) and `n8` (L1_matmul
  and L1_001).
  - At 15:15 JST: `g1`, `g3`, `n1`, `n2` and `n3` exit 0; `g2` and `g4` stopped at their walltimes (exit 124) and
    wait as another pass (first queued on debug-g, which named 17:55 for them, then moved to the held line);
    `n4` to `n8` still wait on debug-g (15:40 to 17:30 named). Rows so far: GPU 1,005 correct, 2 failed (the half
    convolutions L1_056 in float16 and L1_058 in bfloat16 at batch 100, the owner's half convolution decision),
    Grace 1,375 correct and 1 loose.
  - The held line was worth having today: ten whole-node jobs ran on it with no queue wait (three board parts, the
    bisect, two probes and four A/B passes), where debug-g named waits of 2 to 3 hours for jobs of the same size.
    Kept again at 15:27 JST for three hours (allocation 4430475 on `ai-interact-g`, until 18:27), and `g2` and `g4`
    moved to it as the pass after board 19's parts (`board18-gh200-held-again.toml`; their debug-g twins cancelled).
    My first submission of those five held jobs failed in seconds (exit 2): I gave `board_batch.py` a line number
    where `stack.sh` takes a diff's name. Resubmitted at 15:33 with `narrow-blocks` and `held-lead`.
  - At 17:10 JST: `n4`, `n5` and `n6` exit 0 on debug-g; `n7` stopped at its walltime and waits as another pass on
    the held line (`board18-gh200-held-again-n7.toml`); `n8` runs. The second pass of `g2` ended its session (exit
    1): attention_block's projected_causal_prefill at 100,000 tokens overruns kbench's run bound in all four types
    (a warm call of 36 to 46 s against the 125 calls of a series), which are timeout rows and not new. The session
    then ended with three `Exception ignored while calling deallocator HeldFailures.__del__` (`'NoneType' object
    has no attribute 'give'`), the error board 16's part 97g showed and four quarter-node forms did not reproduce:
    both sessions had overrun that cell under the default bound and then ended as pytest ends.
    `checks-1208-held-failures-exit-gh200-held.toml` runs that cell so, in the stack's tree and with
    `held-failures-exit.diff`, on the held line (h6b17b649d31bee). It read no such line in either tree (17:40 to
    17:45 JST, one timeout row each): the float32 cell alone does not reproduce it. `g2` had three lines after
    four overruns, one a type, so `checks-1208-held-failures-exit-types-gh200-held.toml` runs the float16,
    bfloat16 and mxfp8 cells the same way (h6b17c4053d1040). It read no such line either (three timeout rows in
    each tree, node mg1019): six forms now miss it, and the two sessions that showed it ran a whole part first.
    The diff stays unlisted; the next reproduction to try is `g2`'s own selection, a part's length each way.
  - Interim share at 17:08 JST, board 19's and board 18's rows over the boards before: 77.6% (1,753 of 2,259), the
    GPU 88.1% and Grace 50.6% (320 of 633, from 48.7%).
  - The GPU capacity rows of `g1` name a budget of 40,802,189,312 bytes. Read on December 8: it is kbench's rule,
    40 percent (`MEMORY_SHARE`) of the card's 95 GiB (`plugin.py`'s `case`), the same for every language on the
    node, so those rows are refusals by rule and not a wrong reading of the card.
- [~] **Board 19, GH200, December 8** {#board-19}: Grace only, the folders `narrow-blocks` reaches, on the stack
  through it (122 diffs; `tests/hardware/board19-gh200.plan`, `board19-gh200-held.toml`, dispatched at 15:29 JST on
  the held line, a whole node's 72 cores): `r1` L1_reduction and L1_pooling, `r2` the two hash folders, GM_03,
  GM_06 and C3_grid_sync, `r3` L1_loss. Board 18's `n3` to `n5` time the same folders through 120 lines, so the
  two boards are the diff's A/B at a board's width. Its limits: one job at a time, and a job must fit what is left of the allocation.
  - The reach, measured instead of guessed (`tests/hardware/narrowed.py`, a pytest plugin that wraps the CPU plan
    and lists each `items` launch whose run is under 16 items; `narrowed_reach.py` spreads the 72 bench folders
    over eight quarter-node jobs, 150 s a folder; `checks-1208-narrowed-reach-gh200-mig.toml`, PBS 4430528 to
    4430537, 15:37 to 16:05 JST, lists under `evidence/bench/checks-1208/narrowed-reach-gh200-mig/`). Eleven
    folders list a kernel: H2_hash (`crc32_blocks`, `xxh64_rows`), GM_06_conv1d (`conv1d`), C3_grid_sync
    (`read_columns`), L1_loss (`_loss_rows`), and seven the first plan did not hold: L1_normalization (`centered`),
    L1_047 (`sum_over_dim1`), S3_matmul_2_4 (`spmm`), F8_fp8_decode (`decode`), and `_attend` in attention_block,
    flash_attention and L1_097. Five of these kernels keep one thread a block, which the whole-node A/B of the
    diff did not cover: their runs go from 16 items to as few as one, so a launch of 640 centered rows is 80
    blocks where it was 40. Three folders ran out of the quarter node's 25 GB before a list was written
    (L1_reduction, L1_scan, axis_operations) and are measured anyway; GM_04 did too and holds no loop and no
    `raise`. Limits of the list: 18 cores, where a run is `count // (threads * 72)` against `count // (threads *
    288)` on a whole node, so it names folders and not every cell; and a folder cut at 150 s lists the cells it
    reached.
  - `r1` reached 57% of its cells in its 26 minutes (exit 124); its second pass waits on the held line
    (`board19-gh200-held-again.toml`). Parts `r4` (L1_normalization), `r5` (L1_047, F8_fp8_decode, S3_matmul_2_4,
    L1_scan) and `r6` (attention_block, flash_attention, L1_097, axis_operations) went to debug-g at 16:06 JST
    (`board19-gh200-debug.toml`, PBS 4430756, 4430768 and 4430778; debug-g names 19:35 for them).
  - `r1` against board 18's `n3`, 80 cells of L1_reduction in common: the argmax and argmin at 100 cubed are 8 to
    9 times faster in the three float types (362 to 44 us in float32) and 4 times in mxfp8, no cell is lost, and
    the argmax and argmin at 1,000 cubed are 14 to 21% slower in float32, float16 and bfloat16 (16.4 to 18.8 ms in
    float32). The diff's own A/B had no cell of that size: my check of it stopped at 100 cubed on the whole node.
  - The cause of the slower cells is older than the diff and wider: the plan rounds a thread's run down
    (`count // (threads * 4 * workers)`), so a launch has a few more blocks than 4 a worker, and `_step` rounds
    the blocks a chunk up, to 2. A large launch whose run is not capped gets about 2 chunks a worker where 4 were
    meant: every kernel that can fail from 256 * 4 * workers items on, and every heavy kernel of one thread a
    block under 4,096 * 4 * workers. Before `narrow-blocks` the floor of 16 items happened to give the argmax at
    1,000 cubed 245 blocks on 72 cores (under 288, so 245 chunks); with it the run is 13, the blocks 301 and the
    chunks 151. Measured with `tests/hardware/run_rounding.py` (the plan's run against runs rounded up, with the
    blocks and chunks of each launch): on 18 Grace cores (PBS 4430895) the argmax at 300 cubed reads 1,670 us at
    44 chunks and 1,459 at 71, at 1,000 cubed 52.7 ms at 37 chunks and 50.9 at 72, a gather of 10,000,000 items
    1,846 us at 37 and 1,709 at 72, and a gather of 1,000,000 and a sum of two vectors are level; on the M4 Pro
    every row is level within its 4% of noise.
  - Two candidates, in turn twice on 18 Grace cores (`checks-1208-chunk-rounding-gh200-mig.toml`, PBS 4430963) and
    on the M4 Pro: `whole-run.diff` rounds the run up, `near-chunks.diff` rounds the chunk's blocks to the nearest
    count. Both give the argmax at 300 cubed 1,647 and 1,657 us to 1,386 to 1,430 (14%), the gather of 10,000,000
    2 to 4%, and leave the rest level, on the Mac too. `near-chunks` is the one going on: it corrects the rounding
    where the chunks are counted, so it also covers a run the user sets, a capped run and a grid of blocks. Its
    whole-node A/B waits on the held line (`checks-1208-near-chunks-gh200-held.toml`: the three reductions at
    1,000 cubed, and eight cells that must hold), its integration folder runs on six quarter nodes (PBS 4431057 to
    4431083) and on the Mac. Neither diff is listed.
  - `r2` and `r3` against board 18's `n4` and `n5` on Grace (17:08 JST): H2_hash, 49 cells in common, 15 faster
    (10 at half or less), 7 slower and 1 lost, the xxh64 rows at 1,000,000 keys (342 to 516 us); the md5, sha256
    and crc32 rows at 1,000,000 keys are 19 to 20% slower. L1_loss, 136 cells, 24 faster (23 at half or less) and
    10 slower: the cross entropy at a batch of 1,000 by 17 to 31%, the KL divergence by 10 to 16%. GM_06 and
    C3_grid_sync are level and GM_03 reads 3 of 7 cells slower by 6 to 16%. Every slower cell past 10% is at its
    problem's largest size. The interim share with boards 18 and 19 in: 77.6% of 2,259 cells, the GPU 88.1% of
    1,626 and Grace 50.6% of 633 (from 48.7%).
  - `near-chunks` passed the integration folder on six quarter nodes and on the Mac: one failure each, the known
    `test_the_kept_receipts_of_every_machine_replay_here_in_another_process`.
  - Why few chunks cost: the rounds of equal cores. The team's members claim chunks from one counter, so a launch
    of `n` equal chunks on `w` equal cores lasts `ceil(n / w)` chunks where its work is `n / w`: up to a round is
    idle. It fits every reading: on 18 Grace cores the argmax at 300 cubed is 1,670 us at 44 chunks (3 rounds for
    2.4), 1,640 at 59, 1,459 at 71 and 1,415 at 88; on 72 cores the argmax at 1,000 cubed is 16.4 ms at 245
    chunks (4 rounds for 3.4) and 18.8 at 151 (3 for 2.1), and the loss rows at 63 chunks are 17 to 31% slower
    than at 167. A launch bound by memory shows it less, and the M4 Pro (two kinds of core, libdispatch) does not
    show it. My first reading, members idle by a static share, was wrong: `runtime/fan_out.py` claims dynamically.
    So `near-chunks` only restores about 4 chunks a worker (301 chunks at 1,000 cubed on 72 cores, 5 rounds for
    4.2), while more chunks a worker bound the waste for every count.
  - Candidate C, `fine-chunks.diff`: one constant `CHUNKS_PER_WORKER` in `compiler/plan.py`, 16 where the plan and
    `_cpu.py` each held 4. Swept in its tree at 4, 8, 16, 32 and 64 a worker, one process a setting, twice
    (`tests/hardware/chunk_rounds.py`). A first sweep (PBS 4431155) measured nothing: it changed the constant
    between launches of one process, and a launch of a layout already seen reuses its staged plan
    (`runtime/launcher.py`), so every setting ran the first plan. On 18 Grace cores (PBS 4431259), 4 against 16 a
    worker: the argmax at 300 cubed 1,714 us to 1,451 (15%), at 1,000 cubed 58.3 ms to 56.1 and 54.5 at 32 (4 and
    7%), the gather of 10,000,000 items 1,820 us to 1,634 (10%), and the gather of 1,000,000 and the sums of two
    vectors level at every setting. On the M4 Pro every row is level from 4 to 32 within its 10% of noise, and the
    sum of 10,000,000 values is 15% slower at 64 (408 us for 353), where a chunk is 3 blocks of 4,096 values.
  - `near-chunks` on the whole node, job `big` (17:22 to 17:30 JST, node mg1019, 72 cores, in turn twice): the
    argmax at 1,000 cubed reads 19.8 and 19.2 ms in the stack's tree and 16.4 and 16.7 with the diff in float32,
    28.8 and 28.8 to 24.3 and 24.3 in float16, which is board 18's level (16.4 and 23.9); the mean and the sum
    over a dimension, bound by memory, are level (22.1 to 22.7 ms in float32 and 16.3 to 16.7 in float16, in both
    trees). So the loss board 19 read is the chunk count, on 72 cores as on 18. Job `mid` (17:31 to 17:44): the
    md5 rows at 1,000,000 keys 4,542 us to 3,820 and the xxh64 rows 500 to 345 (board 18: 3,792 and 342), the md5
    rows at 100,000 keys 409 to 382, and the argmax at 100 cubed, GM_01, GM_03, GM_06 and GM_07 level in every
    type. `near-chunks` gives back all that board 19 lost and moves nothing else.
  - `r1` ended at its second pass (exit 0): 105 correct rows of L1_reduction and 60 of L1_pooling on Grace, the
    rest refusals by name (the four-bit types) and capacity rows. `n8` of board 18 stopped at its walltime and
    waits as another pass on the held line (`board18-gh200-held-again-n8.toml`). The share at 17:35 JST: 77.6%
    (1,754 of 2,259), Grace 50.7% (321 of 633).
  - The cells with no correct krn row, listed on December 8 (18 over both places;
    `tests/hardware/board_no_row.sql`). Five are on the GPU in L1_convolution: L1_070, L1_073 and L1_076 at a
    batch of 100, L1_072 and L1_077 at 1,000. One
    cause: a tensor of 2**31 elements or more made both cuDNN bodies decline (`_decline_unless_cudnn_reads`), so
    krn's own strided kernel ran, 1.8 to 19.7 s a call where torch takes 43 to 312 ms (boards 9 to 12; L1_077 at a
    batch of 100, under the count, equals torch at 30.5 ms). torch splits such a batch. `cudnn-runs.diff` (not
    listed) makes `cudnn.convolve` queue runs of whole images, each within a descriptor's count and planned by its
    own shape; a call that fits is queued as before. `tests/hardware/cudnn_runs.py` on a quarter GH200 (PBS
    4431816): four convolutions in float32 and float16, 10 images in runs of 3, equal one run in 6 of 8 cases and
    within 1.1e-7 (float32) and 1.1e-4 (float16) in the two whose algorithm cuDNN picks by shape, and within
    4.7e-7 and 3.4e-4 of krn's own kernel; the convolution file of the integration folder exits 0 there. The five
    cells on a whole card wait on the held line (`checks-1208-cudnn-runs-gh200.toml`). The rules gate reads no new
    finding (two counts of old ones rise: the members of `libraries.py` and of `Session`). The other 13 cells:
    six Grace matrix products and five Grace attention cells that overrun kbench's bound (the vendor BLAS route,
    the owner's), the GPU's projected_causal_prefill at 100,000 tokens in float16, and two Grace rows that are
    `loose` and not slow (L1_023_softmax at 10,000 squared reads 24.1 ms where numpy, the one correct row, reads
    385, and L1_001 at 10,000 cubed).
  - The whole-node reading that decides between them waits on the held line
    (`checks-1208-fine-chunks-gh200-held.toml`, four jobs, dispatched at 17:24 JST): the stack's tree, `fine-chunks`
    and the same at 32 a worker (`finer-chunks.diff`, a variant for this reading only), in turn twice, on the
    cells board 19 read slower (the three reductions at 1,000 cubed, the hash rows at 1,000,000 keys, the losses
    at a batch of 1,000) and on cells that must hold. No chunk diff is listed until it is read.
  - `fine-chunks` in the integration folder: six quarter nodes exit 0 (PBS 4431670, 4431674, 4431678, 4431682,
    4431684, 4431691) and the M4 Pro's whole folder fails only the known replay test
    (`test_the_kept_receipts_of_every_machine_replay_here_in_another_process`). Its rules gate adds one entry of an
    old kind: `CHUNKS_PER_WORKER` is read by another module, as `CPU_WORKERS` is.
  - The late parts: `r4` exit 0; `r5` exit 1 (S3_matmul_2_4 at 10,000 squared fails its tests on Grace in every type,
    its other rows written); `r6` (the attention folders and axis_operations) stopped at its walltime and runs
    another pass on debug-g (`board19-gh200-debug-again-r6.toml`, PBS 4432255). Board 18's `n7` second pass fails
    only L1_016_matmul_with_transposed_a at 10,000 cubed on Grace, in every type (the vendor BLAS cells). The share
    at 18:20 JST: 77.8% (1,758 of 2,259), the GPU 88.1% (1,433 of 1,626), Grace 51.3% (325 of 633), 16 cells with
    no correct krn row. Grace by the leader's time: 0 of 102 where it takes under 1 us and 9 of 132 under 10 us (the
    launch floor: an empty launch reads 4.2 us on Grace), 69 to 86% above.
  - A scan declared in a kernel ran on one Grace core: L1_089_cumsum at 1,000 rows of 1,000 read 910 us on the
    whole node against numba's 25.8 (990, 988 and 1,002 us in the three other types), its worst cell past the
    floor. Measured before the cause was named (`tests/hardware/launch_shapes.py`, which wraps the CPU plan and the
    fan-out and lists each launch's plan, its chunks on a warm call and its time; PBS 4432035 on 18 Grace cores,
    twice): the kernel `out[:, :] = x[:, :].to(acc).cumsum(1)` plans a grid of (1, 1, 1) and a warm call has no
    fan-out at any size up to 1,000 rows (932 and 925 us), while the method `x.cumsum(1)` launches a block a row
    in 72 chunks (158 and 157 us); at 100 rows of 100 the one block is the faster form (15.9 us against 26.2 and
    25.0), and at 10,000 squared the kernel is cut into two phases of 72 chunks (9.5 ms against the method's 16.4).
    `explain()` names it: the rows pass makes a loop over the rows, and the chunks pass keeps it in one block ("a
    thread class row on neon"), since on a place without groups a row that is not cut is THREAD class, which
    `tiles` shares out over a block's threads, and a CPU block has one. `rows-take-blocks.diff` (not listed): such
    rows take a block each once they hold the work of two cores together (`2 * PER_CORE` elements, the bound a
    single row is cut by, and the bound a launch's fan-out already uses), through the branch BLOCK class rows take;
    an `items` loop, which a launch spreads itself, and every GPU decision are left as they are. On the M4 Pro, 300
    calls a size, before and after: 100 rows of 100 10.1 us and 10.0 (one block either way), 300 of 1,000 222 to
    166, 1,000 of 300 184 to 159, 1,000 of 1,000 720 to 253, 4,000 squared 13.8 ms to 3.4, and 100 of 1,000 76 us
    to 83 and 93 (the one size read slower, just past the bound: the M4 Pro's fan-out of 34 chunks costs more than
    Grace's). The Grace A/B over every size and type of the folder, the card's rows beside it, four folders that
    must hold and the integration folder on six quarter nodes are dispatched
    (`checks-1208-rows-take-blocks-gh200-mig.toml`, PBS 4432210 and 4432214;
    `checks-1208-rows-take-blocks-integration-gh200-mig.toml`, PBS 4432218 to 4432245), and the M4 Pro's
    integration folder runs in the diff's tree. Not listed until they are read.
  - On 18 Grace cores with the diff (PBS 4432210, `launch_shapes.py` in its tree): 1,000 rows of 1,000 read 152 us
    in 72 chunks (925 before), 100 rows of 1,000 25.9 us in 50 chunks, and 10,000 squared 9.4 ms as before.
  - Open, read beside it: a grid with no `items` loop is spread over the workers whatever its blocks do
    (`_cpu._step`: only an `items` loop counts a block's work, since a 512 square matmul once ran on one core), so
    the library's row scans fan out 50 chunks for 100 rows of 100 and read 40.1 to 42.3 us on the whole node
    against numpy's 22.5 to 24.8 (L1_090, L1_091, L1_092; L1_093 80.5 against 26.4), where one block takes 15.9 us
    (the declared kernel at that size). Counting such a block's work needs a fact the launch does not have (that
    its body walks its tile once); a loop nest of depth one with no product would be that fact. Not written: it
    reaches every kernel launched as blocks on a CPU and needs a board-wide reading.
  - `rows-take-blocks` read on a quarter GH200, base and diff in turn twice (PBS 4432210): L1_089 at 1,000 rows of
    1,000 goes from 916 and 917 us to 152 and 152 in float32, 999 and 997 to 168 and 168 in float16, 999 to 169 in
    bfloat16 and 1,093 and 1,086 to 295 and 295 in mxfp8; its other four sizes in the four types and its 20 cells on
    the card are level. The 53 cells of four folders that must hold (GM_02, R1_scan, L1_047 and L1_scan on neon in
    float32 and float16, PBS 4432214) stay within 0.94 to 1.04. The integration folder on six quarter nodes: five
    exit 0, and the sixth and the M4 Pro's whole folder fail only
    `test_the_kept_receipts_of_every_machine_replay_here_in_another_process`, the known failure of a stack whose
    receipts are not re-recorded. Left before it is listed: the whole node, where a board measures
    (`checks-1208-rows-take-blocks-gh200-held.toml`).
  - krn's own product computes a tile of 16 by 16 by 8 whatever the output's shape. Read on the M4 Pro for
    L1_006 at m=1, n=1 (k = 524,288; 7,664 us on Grace against numpy's 12.8): `tests/hardware/launch_cuts.py` (a
    pytest plugin that lists a cell's CPU plans and the chunks of its launches) shows `matmul_epilogue` on a grid
    of (1, 1, 1) with no fan-out, and `profile_cell.py` 5.95 ms a call of which 99.7% is the kernel's own code. On
    a CPU `Ours._schedule` returns no tile, so the kernel's own stands, and a product of one row by one column
    computes 256 of them. `tests/hardware/products/epilogue_tiles.py` (new) times the kernel over tiles; on the M4
    Pro while its integration suite ran (so noisy): 1 by 524,288 by 1 takes 5,944 us with the kernel's own tile,
    531 at 1, 1, 8 and 433 at 1, 1, 32; 1,000 by 1,000 by 1 194 us against 108 at 16, 1, 8 and 89 at 4, 1, 8;
    10,000 by 10,000 by 1 13.6 ms against 4.3 at 16, 1, 8; 10 by 524,288 by 10 7.3 ms against 1.29 at 4, 4, 8 (a
    smaller tile is also more blocks, so more cores); 100 cubed is fastest with its own (61.6 us against 67.6 and
    83.8). On 18 Grace cores (`checks-1208-product-tiles-gh200-mig.toml`, PBS 4432668, float32, the kernel's own
    tile against one no larger than the output): 1 by 524,288 by 1 7,741 us against 331; 1,000 by 1,000 by 1 79.5
    against 31.1; 10,000 by 10,000 by 1 6,187 against 1,865; 1 by 8,192 by 4,096 2,292 against 1,025; 1 by 2,949
    by 5,921 1,220 against 462; 100 cubed and 1,000 cubed keep their own (17.2 us against 19.2 to 27.3 for smaller
    tiles). The probe now prints each launch's chunks: on the M4 Pro 10 by 524,288 by 10 is one chunk with the
    kernel's own tile (7,608 us), one chunk at 10 by 10 (3,627) and 9 chunks at 4 by 4 (1,386).
  - `fitted-product-tile.diff` (the stack's line 123 since the evening): on a CPU a product whose output has fewer than 16 rows or columns
    takes a tile of the output's own extent in that dimension, at the kernel's K step of 8; an output of 16 by 16
    or more keeps the kernel's own tile, so no other launch changes, and neither does a GPU's. Through the
    leaderboard's sessions, base and diff in turn twice. On a quarter GH200 (PBS 4432804): L1_006 at m=1, n=1
    7,675 us to 332 in float32 and 11,161 to 330 in float16 (bfloat16 the same), at m=10, n=10 9,858 to 4,755 and
    12,230 to 8,139; L1_004 at 1,000 squared 79.6 to 32.3 (107.6 to 37.6 in the half types), at 10,000 squared
    6,180 to 1,860 (8,754 to 2,394), at 100 squared 11.7 to 10.7; L1_002 at m=1 2,363 to 1,048 (3,122 to 828) and
    at m=10 2,971 to 2,365; L1_008 at m=1 1,237 to 468 and at m=10 1,333 to 958; every row correct. On the M4 Pro:
    L1_006 at m=1, n=1 5,993 us to 532, L1_004 at 10,000 squared 10.3 ms to 3.8, L1_002 at m=1 7,301 to 4,017.
    The first form made the fitted tile's launch on every call, and L1_004 at one element read 5.9 and 6.0 us
    before against 6.3 and 6.4 on Grace; the second form leaves the launch to the kernel and reads the same
    (`checks-1208-fitted-product-tile-floor-gh200-mig.toml`, PBS 4432913, three times in turn: 5.85 to 6.03 us
    before, 6.19 to 6.54 with it, the one cell read slower and not explained, since the launch is made once either
    way). The first form's integration folder on
    six quarter nodes (PBS 4432809 to 4432821) found a bug of the fix: four exit 0, one fails only the kept-receipts
    replay test, and one fails `test_zero_extent_product_matches_its_leaderboard_oracle` for L1_002 at m=0 and at
    n=0, where the fitted tile had an extent of 0. An empty output now keeps the kernel's tile; the products'
    integration file passes on the M4 Pro in the fixed tree, ruff, pyrefly and ty are clean, and the rules gate
    adds no entry (the Apple branches moved into `Ours._apple` to keep `_schedule` at 4 branches; the module's
    constant-order entry counts one more constant). The current form's whole integration folder exits 0 on six
    quarter nodes (PBS 4433117, 4433120 to 4433122, 4433129, 4433130) and on the M4 Pro but for the kept-receipts
    replay test, which the stack failed before it, so the diff is listed. Not done by this diff: a tile narrower than the output to make more blocks for more cores (10 by
    524,288 by 10 at 4 by 4 took 1,244 us on Grace against 8,920), and a dot product whose K is cut over the
    cores, which is what numpy's threaded BLAS does in the 1 by 1 cell (12.8 us).
  - `checks-1208-launch-cuts-gh200-mig.toml` lists the plans and chunks of 22 small Grace cells where the leader
    takes 8 to 40 us and krn 1.5 to 600 times that (E2_j0 at 1,000 values 194 us against 18.5, L1_088 at 100 by
    100 144 against 18.4, H2_crc32_blocks at 10 keys 135 against 13, the losses at batch 1, GM_03 and GM_06 at
    10,000 values). Read (PBS 4432670, 18 Grace cores): no fan-out for E2_j0 at 1,000 values (195 us), E1_erf at
    1,000 (15.4), E1_cos at 10,000 (46.2), L1_088 at 100 by 100 (141.4), GM_06 at 10,000 (47, a grid of (3, 1, 1)),
    GM_02 at 10,000 (39.5), H2_crc32_blocks (135.6 at 10 keys and 1,278 at 100: a CRC a byte at a time against
    zlib's instruction) and the losses at batch 1 (three launches each, 39.8 and 43.2 us); fan-outs for E2_erfinv
    (8 chunks, 37.6 us), E2_gamma (7, 21.6), GM_03 (18, 28.4), L1_023 (13, 26), the row scans (50 chunks, 26.1 and
    64.2) and L1_047 (37, 35.4); the products at 100 read 18.1 us (L1_001), 15.1 (L1_009) and 37.2 (L1_014, a
    product and a `keep`).
  - The one-core cells are an item's weight. `Program.weight` (`backends/_cpu.py`) counts a `Math` node as 8
    operations and arithmetic as 1, over 11 an element; on a CPU cos, erf, tan, sinh, expm1, log1p and erfc are
    `Intrinsic` calls into libm and counted 0, and a `for` of literal bounds counted its body once (j0 has loops of
    24, 79 and 10 passes, i0e 29 and 25, erfinv 4 passes of 67 statements). So 10,000 cosines weighed 10,000 items,
    under Grace's bound of 32,768, and 1,000 Bessel values 32,000. On the whole node (board 18) j0, j1 and i0e at
    1,000 values read 194.3, 195.4 and 181.9 us against numpy's 18.5, 19.4 and 45.5, and at 10,000 values cos 50.4
    (numpy 18.0), erf 126.3, sinh 131.3, erfc 133.8, tan 100.7, ndtr 173.5, expm1 92 and log1p 88.5, while 100,000
    values fan out in 58 to 125 us. `counted-item-work.diff` (not listed): a libm call is worth 16 elements (a
    value took 4.5 ns of cos, 8.6 of expm1 and 12.1 of erf on a Grace core against 0.3 of a square root) and a loop
    of literal bounds counts its passes. Weights before and with it: cos, erf and tan 1 to 16, gamma 56 to 140,
    erfinv 65 to 312, i0e 26 to 67, j0 32 to 272, exp 10 to 10.
  - `counted-item-work` on a quarter GH200, base and diff in turn twice (PBS 4432807, float32): at 10,000 values
    cos 45.3 us to 12.5, erf 122.6 to 16.8, expm1 90.1 to 15.9, sinh 128.5 to 18.1, tan 96.5 to 16.0; L1_088 at
    100 by 100 139.8 to 17.6; at 100,000 values cos 57.1 to 41.8 and erf 120.2 to 85.3; exp, sqrt, every function
    at 1,000 values and L1_088 at 1,000 squared level (0.97 to 1.01). On the M4 Pro, three passes a tree of eight
    functions at four sizes, the same diff reads slower in every pass where libdispatch fans out small work: erfinv
    at 1,000 values 49.8 to 55.3 us before and 90.6 to 97.4 with it, j0 51.4 to 53.6 against 78.1 to 106.2, gamma
    28.1 to 30.5 against 36.6 to 37.8, j0 at 100 values 16.6 against 19.8, erfinv at 100 17.2 against 19.0, erf at
    10,000 24.3 against 25.7; faster in every pass at tan 10,000 (30.6 to 24.5), erf 100,000 (118.9 to 147 against
    83.6 to 110) and erfinv 10,000; the other 22 cells overlap, j0 at 100,000 among them (slower in two passes of
    three). So the count is right and the Mac's fan-out bound is too low for it: not listed, since one rule would have to
    hold on both runtimes and the owner settled the same evening that a CPU's fan-out is no longer calibrated
    ([#board-aim](#board-aim), CONTRIBUTING rule 56). The diff and its readings stay as the record. The functions with loops on the same quarter GH200 (PBS
    4432805, twice): at 1,000 values j0 194.4 us to 23.3, j1 195.5 to 23.1, i0e 181.3 to 31.7, i0 52.1 to 29.7,
    erfinv 37.4 to 24.7 and gamma 21.8 to 15.9; ndtr at 10,000 172.0 to 19.7; i0e at 10,000 154.5 to 129.0; the
    other 13 cells within 0.98 to 1.01. No Grace cell reads slower. What else the count moves
    (`tests/hardware/weighed.py`, a plugin that lists the launches whose chunk differs under the old and the new
    weight, run over every bench folder's CPU cells for 150 s a folder by the specs `tests/hardware/reach.py`
    writes; PBS 4432822 to 4432846): L1_088's `elements` (1 to 17), N5_libm_accuracy's `apply_fp32` at 10,000
    values (12 to 28), F3's `signs` (1 to 33) and P1's `philox_words` (2 to 11), and no launch of the other 61
    folders in that time. E_functions' own list is empty, which its A/B above contradicts, so 150 s a folder is
    a lower bound on the reach and not the reach.
  - What a chunk costs on the M4 Pro (`tests/hardware/chunk_costs.py`, which runs a staged launch in a forced
    number of chunks; its first form replaced the rule that stages a launch and forced nothing, since the library
    keeps the staged launch). Time by chunks, 300 calls: j0 at 1,000 values 151 us in one chunk, 89 in 2, 56 in 4,
    48 in 8, 71 in 16 and 83 in 32; i0e at 1,000 88, 99, 36, 47, 63 and 72; gamma at 1,000 37, 53, 25, 32, 57 and
    61; gamma at 10,000 323, 289, 158, 92, 140 and 168; cos at 10,000 27 in one chunk, 18.5 in 4 and 27 in 8 to 32;
    exp at 10,000 12.2 in one chunk and 13.1 to 13.6 in 8 to 32 (the rule's 13 chunks gain nothing); at 100 values
    every function is slower in 2 chunks (j0 19.1 to 24.1). So on libdispatch the best count is 4 to 8 chunks up
    to a few hundred us of work, a chunk is worth cutting at about 10 us of work and not at the 1.2 us that 8,192
    items are there, and counting an item's work truthfully gives it 17 to 38 chunks. The candidate, not written:
    the items of a chunk are a fact of the fan-out (`FanOut`, as `least` is), larger on libdispatch than on a
    spinning team; it reaches every `items` launch on the Mac's CPU and needs that place's board read before and
    after. The same probe on a quarter GH200 (PBS 4433059, 18 cores, the spinning team): a fan-out costs 2.5 us
    for 2 chunks and 7 for 32 (a square root of 1,000 values 7.3 us in one chunk, 9.8 in 2, 10.3 in 4, 11.3 in 8,
    13.6 in 16 and 14.2 in 32), pays from about 20 us of work (erf at 1,000 values 11.4 us in one chunk and 11.0
    to 14.2 cut) and divides the work up to the cores: j0 at 1,000 values 208, 115, 62.5, 37.3, 25.6 and 26.1 us
    in 1 to 32 chunks, cos at 10,000 48.3, 23.5, 15.5, 13.3, 13.0 and 14.1, j0 at 100,000 19.5 ms in one chunk and
    1.38 in 16. 32 chunks read slower than 16 or 64 at every size past a millisecond (gamma at 100,000 567 us at
    16, 659 at 32 and 551 at 64): two rounds on 18 cores for the work of 1.8.
  - The chunk variants on the whole node (`checks-1208-fine-chunks-gh200-held.toml`, base, 16 and 32 chunks a
    worker in turn twice, 40 cells): the geometric mean is 0.876 at 16 and 0.869 at 32. The reductions at 1,000
    cubed read 0.79 to 0.93 at 16 and 0.75 to 0.84 at 32, the hash rows at 1,000,000 keys 0.72 to 0.94, the losses
    at a batch of 1,000 0.70 to 0.89 and level at 100. Slower in both: GM_01_vector_add at 1,000,000 values (31.7
    us to 33.3 and 34.2 in float16, 33.6 to 34.9 and 35.6 in float32) and the triplet loss in mxfp8 (1,219 us to
    1,280 and 1,304); krn leads both cells by more than 5 times (numpy 196.8 us and 8,425). The rule was no cell
    slower than the base, so neither is listed. A finer plan is also 4 times the blocks for a body that gains
    nothing from them (vector add's chunks are bound by 8,192 items either way); the block's cost is not measured.
  - The row norms on the card lost 2.6 times to a line of the stack (L1_038 at 10,000 rows of 65,535 went from
    5,021 to 13,454 us between boards on the whole card). Bisected over the stack on a quarter GH200
    (`checks-1208-gpu-norms-bisect-gh200-mig.toml`, PBS 4433246, 4433251, 4433257): L1_038 in float32 reads 18.4
    ms through `tail-block` and 48.4 from `bounded-unroll` on, L1_039 in float16 13.2 and 23.6. The kernel's kept
    IL is the same on both sides, the LLVM IR differs only in the unroll metadata of the outer fold loop, and the
    SASS holds the same instructions an element (`checks-1208-gpu-norms-sass-gh200-mig.toml`, PBS 4433322). What
    changed is the link: unrolled, the kernel took 61 registers with spills and held 8 blocks of 128 threads a
    multiprocessor; with the loop kept it takes 203 without a spill and holds 2, and `CoreCompiler._fullest`
    refuses the first relink that spills. `tests/hardware/forced_blocks.py <blocks> <script> <arguments>` links a
    run's kernels for a given count whatever they spill and logs each one's threads, registers, local bytes and
    blocks (`checks-1208-gpu-norms-blocks-gh200-mig.toml`, PBS 4433517, `profile_cell.py` at 10,000 rows):

    | blocks | L1_038 float32, ms | registers, spilled bytes | L1_039 float16, ms | registers, spilled bytes |
    |---|---|---|---|---|
    | 2, the build's own | 48.1 | 203, 0 | 23.5 | 211, 0 |
    | 3 | 34.5 | 168, 8 | 22.4 | 168, 40 |
    | 4 | 25.0 | 128, 88 | 21.0 | 128, 24 |
    | 5 | 23.9 | 96, 200 | 20.7 | 96, 56 |
    | 6 | 23.2 | 80, 280 | 18.3 | 80, 80 |
    | 8, half the threads | 19.5 | 64, 248 | 14.2 | 64, 88 |
    | 12 | 15.5 | 40, 112 | 9.7 | 40, 56 |
    | 16, every thread | 13.5 | 32, 16 | 8.2 | 32, 40 |

    At 2 blocks a multiprocessor holds 8 warps of this kernel, and every block more pays whatever it spills, past
    the half that the sweep of December 6 set as the ceiling for its five kernels.
  - Pooling on the card (L1_041 to L1_046, 2.5 to 4.9 times torch on the boards) has two measured costs, read with
    `tests/hardware/pool_forms.py <cpu|gpu> <channels> <calls>`: the folder's 2-D kernel beside nine rewrites of
    it (the window as literals, in parts, the index divided by hand in 64 and in 32 bits, the interior without
    index tests, a separable pair), each checked against the folder's output; `KEEP=<folder>` keeps each form's
    IL, IR and PTX. First, an `items` loop over several counts whose body holds a loop divides each item's names
    out of its index in 64 bits, two `div.s64` and a `rem.s64` an output in the kept PTX, which a GPU does in
    software: with the window as literals the kernel reads 947 us a call on a quarter GH200 and 495 with the index
    divided by hand in `T.u32` (PBS 4433289). Second, the window is run-time values, since the folder annotates
    `size, stride, padding, dilation: T.i64`: the folder's kernel 2,058 us, the size a literal 1,576, the strides
    literals 1,481, every one a literal 998 (PBS 4433412).
  - `narrow-item-parts.diff` fixes the first: `Builder.item_parts` sets a flag before the loop, whether the count of
    items is at most 2**32 - 1, and divides the index and the counts in u32 under it and in 64 bits past it. On
    the slice, base against diff twice in turn (PBS 4433412): the literal window 998 us to 692 and 672, the
    interior 865 to 611 and 595, the size a literal 1,576 to 1,194 and 1,148, the separable pair 1,427 to 841 and
    815, and the folder's own kernel 2,058 to 2,093 and 2,024, unchanged. Through kbench in float32 (PBS 4433413)
    L1_041 reads 0.89 of its time, L1_042 0.96, L1_043 0.87, L1_044 0.90 to 0.94, L1_046 0.87 and L1_045 at one
    image 1.16 (1,444 us to 1,674). That loss is the link again (PBS 4433530): the stack's kernel of 256 threads
    takes 124 registers and its relink for 3 blocks 80 without a spill; the diff's takes 126 and its relink for 3
    spills 80 bytes, so it stays at 2 blocks, and forced to 3 it reads 1,403 us, to 4 (112 bytes) 1,395 and to 6
    (248 bytes) 1,909. Its integration folder ends with the one kept-receipts replay failure the stack has, on six
    quarter GH200s (PBS 4433417, 4433418, 4433428, 4433430, 4433431, 4433436) and on the M4 Pro.
  - So the two regressions are one defect of the occupancy search: it refuses every spill, and a spill has no one
    price. `starved-blocks.diff` (the first form, not listed) took a kernel the search leaves with at most a
    quarter of a multiprocessor's threads to the relink at half whatever it spills. Through kbench on quarter
    GH200s, the stack and the diff in turn with a build cache each (`checks-1208-starved-blocks-gh200-mig.toml`,
    PBS 4433650 to 4433688): the row norms at 10,000 rows read 0.41 and 0.40 of their time in float32 and 0.48 to
    0.61 in the half types, L1_047 at 1,000 cubed 0.64 in the half types and the KL divergence at 10,000 0.79, but
    L1_036's norm over features reads 1.42 to 1.47 in every type, L1_047 at 1,000 cubed in float32 2.03 (5,821 us
    to 11,820) and L1_048 there 2.16; the softmax, log softmax and layer norm (39 cells) and the activations stay
    within 5%. The sweep of L1_036's kernel on the held whole card says why
    (`checks-1208-rms-blocks-gh200-held.toml`, 128 threads): 2 blocks 118.6 us (211 registers), 3 99.6 (168, no
    spill, the build's own), 4 95.3 (128, 168 spilled bytes), 5 116.0 (96, 328), 6 137.2 (80, 448), 8 139.7 (64,
    488), 12 178.3 (40, 744), 16 191.9 (32, 824). Its spill grows with every tighter bound, where the row norms
    fit 32 registers with 16 and 40 spilled bytes: their 203 registers were ptxas filling its budget, not the
    kernel's need.
  - `slight-spills.diff` (the second form): a starved kernel tries the relink for every thread and then for half,
    two relinks at most, and takes the first that spills at most 128 bytes more and holds more blocks
    (`SLIGHT`, between the 112 bytes that gained the pooling kernel 16% and the 328 that cost L1_036 16%). ruff,
    pyrefly and ty are clean and the rules gate adds no entry. Its float32 norms on a quarter GH200
    (`checks-1208-slight-spills-gh200-mig.toml`, PBS 4433797): L1_038 at 10,000 rows 48.5 ms to 13.5 and L1_039
    38.0 to 13.5, faster than before `bounded-unroll` (18.4), and the other 18 cells of the folder within 1%, L1_036
    among them (327.2 us to 328.4). Pooling with `narrow-item-parts` is faster in 12 cells of 12 (0.66 to 0.94 of
    the stack, L1_045 0.915) and the KL divergence at 10,000 reads 0.87. Not listed: L1_048's mean over 100 cubed
    went from 6.8 to 22.9 us and L1_047's sum there 1.10 to 1.13 in three types. The links of the cells that moved
    (`checks-1208-slight-spills-links-gh200-mig.toml`, PBS 4434023, and on the held whole card
    `checks-1208-slight-spills-floor-gh200-held.toml`): L1_048's kernel went from 127 registers to 32 with 128
    spilled bytes and L1_047's from 126 to 64 with 8, and both launch fewer blocks than the card holds at once, so
    no block waits and more resident blocks hide nothing. Every other cell that read slower (the argmin at a batch
    of 1, GELU, the softmaxes and the norms at their floor) has the same link in both trees: over 18 floor cells
    in turn twice on the held card the diff reads 1.005 of the stack, the stack 1.019 of itself, and each has
    cells 7 to 8% off. Its integration parts exit 0 but the third (PBS 4433853), as the first form's did (PBS
    4433669): `test_airy_zeros_match_scipy_on_every_device` ran out its 300 s, a test the stack passes in 284 s
    and that takes 365 s with two more relinks made at every build (PBS 4434292).
  - `waiting-blocks.diff` (the third form, the stack's 125th line): a kernel has no one best link, since the gain of
    more resident blocks exists only when blocks wait for a multiprocessor. The build's own link stays
    `_fullest`'s, and the build says where that link is starved (at most a quarter of a multiprocessor's threads
    resident), which the disk cache keeps. A launch of more blocks than the device's multiprocessors hold of a
    starved link at once asks for the kernel's crowded link, which the compiler makes on the first such launch
    (the relink for every thread, then for half, taking the first that spills at most 128 bytes more and holds
    more blocks) and the backend keeps under a key and a cache identity of its own. A cooperative launch and a
    debug build keep the build's own. ruff, pyrefly and ty are clean and the rules gate adds no entry. On a
    quarter GH200 with `tests/hardware/crowded_links.py` logging the relinks and the link each launch took
    (`checks-1208-waiting-blocks-links-gh200-mig.toml`, PBS 4434592, the stack and the diff in turn twice): the
    two reductions at 100 cubed launch 40 blocks where the slice holds 128, keep the build's own link and make
    no relink (L1_048 6.62 and 6.84 us in the stack, 6.81 and 6.63 with the diff; L1_047 6.51 and 6.44, 6.41 and
    6.44); L1_038 at 10,000 rows takes its crowded link (203 registers to 32, 16 spilled bytes) and reads 48.7 ms
    to 13.5; the KL divergence at 10,000 takes its (108 to 32, 80 bytes) and reads 3,741 us to 3,265; L1_048 at
    1,000 cubed asks once, finds no relink that pays and stays at 5,224 us; the pooling kernel without
    `narrow-item-parts` and the norm at a batch of 1 are not starved and are untouched. The first build of this
    form made the crowded link with every build and showed the cost above (365 s against 284), which is why the
    link is made on demand: the airy test alone takes 294.4 s with it against the stack's 284.0 (PBS 4434596).
    The wide A/B through kbench, the stack and the diff in turn in each of 11 jobs
    (`checks-1208-waiting-blocks-gh200-mig.toml`, PBS 4434625 to 4434705), 691 cells: the row norms 60 cells none
    slower (float32 geomean 0.887, half types 0.26 to 0.34), pooling with `narrow-item-parts` 12 of 12 none slower
    (0.815), the matmuls 305 cells at 0.960 (97 faster), and the reductions, softmax, losses, maps, attention and
    convolutions level (0.99 to 1.01). 20 cells read 5 to 29% slower, all at 6 to 35 us but two 3D convolutions at
    a batch of 1; eight of them, both convolutions and one of each other kind, read level in turn again with the
    same link in both trees and no relink made (`checks-1209-waiting-blocks-confirm-gh200-mig.toml`, PBS 4440347
    and 4440349: L1_060 2,463 us on both sides twice, where the batch had read 2,095 and 2,700), so they are the
    floor's and the run's spread. The integration folder in six parts fails only the kept receipts' replay, as the
    stack does, and `test_resume_keeps_distinct_cpu_allocations_even_at_the_same_core_count` once in the fifth
    part, which passes on both trees in turn (PBS 4440350; the test's subprocesses have 70 s each on one core).
    Listed on December 9. `narrow-item-parts` follows with its own wide A/B and integration parts on the stack
    through this line (`checks-1209-narrow-item-parts-gh200-mig.toml`, PBS 4440512 to 4440597).
  - The airy test's host time (`test_airy_zeros_match_scipy_on_every_device[ai_zeros]`, 284 s of its 300 on a
    quarter GH200, 133 to 135 s on the M4 Pro): under cProfile on the Mac its seven sizes make 14 builds of the
    kernel, about 10 s each, with no single hot spot: the IL passes take 54% (the IR to IL bridge 18%, tiles 9%,
    constants 8%), capture 23%, LLVM 2%. The recursive expression walk (`space.nested`, a generator per level)
    led the profile by own time, but a stack-based walk measured level (134.5 and 133.1 s against 135.6 and 135.8
    in turn), since cProfile charges each generator resumption. So the cost is a build per size class times a slow
    build, an open item for the compiler's own speed and for which sizes a math kernel needs apart.
  - `cudnn-runs` on the held whole card (h6b17e3c03f0683, through kbench, the five cells of L1_convolution with no
    correct krn row, whose tensors pass 2**31 elements): a correct row in each, in float32 L1_070 at a batch of 100
    105.7 ms (torch 311.6), L1_072 at 1,000 284.6 (283.5), L1_073 at 100 252.6 (252.3), L1_076 at 100 37.6 (Triton
    27.0, torch 43.1) and L1_077 at 1,000 312.0 (312.0), where krn's own kernel took 1.8 to 19.7 s. The first
    dispatch of that job named an invalid `--bench-session` (two fields where kbench takes four) and ran nothing;
    the spec is fixed. Open in the half types, where no other language has a row: L1_073 in float16 reads 1,266
    ms against its float32's 253, and L1_072 in bfloat16 ran out its 180 s from a warm call of 4.4 s; the
    session's 30 minutes ended before L1_073's bfloat16 and mxfp8. On a quarter GH200 (PBS 4433763)
    `cudnn_runs.py` reads the same values from runs of 3 images as from one run and the convolution file of the
    integration folder exits 0. The whole folder in six parts (PBS 4433904 to 4433929) exits 0 in five, and the
    third fails only the replay of the kept receipts, as the stack does: `cudnn-runs` is the stack's 124th line.
  - Board 18's `g4` on the held line ended at its 26 minutes again (exit 124, past 40% of its session), and is
    queued again on the next allocation.
- [x] **Failing launches on Metal, December 7** {#metal-failing-launches}: `tests/hardware/held-readbacks.diff`, the
  stack's 103rd line. A launch of a kernel that can fail cost 27.75 us on the M4 Pro's GPU against 3.70 without its
  `raise` (`tests/hardware/failing_cost.py`): such a kernel was never pinned, and a stream's own markers settled no
  launch, so a loop that does not sync through krn made a new error buffer a launch (the gap `unwaited-settle`
  closed on CUDA). Pinned with buffers it holds, and settled by the stream's completed markers: 6.55 us a launch,
  and L1_024_log_softmax at one element under kbench's barrier 44.72 to 24.85 us. Fifteen integration files exit 0
  on the Mac. The Mac's board has not been measured with it.
- [x] **Small Philox after native multiply-high, December 2.** Four fresh processes per implementation on the M4 Pro CPU and GPU, Grace and Hopper MIG produced 32 correct observations. BEST classified krn as faster than NumPy on both CPUs and faster than eager PyTorch's explicit ten-round tensor implementation on both GPUs. The M4 GPU interval is wide. This campaign covers a single uint32 size and is independent of Board 8. [Measurements and intervals](../../evidence/bench/philox-native-1202/report/philox.md) · [Validated cells and replicate IDs](../../evidence/bench/philox-native-1202/report/observations.txt)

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

- [~] **board-7** (2026-11-30, from the tree of that evening, uncommitted) {#board-7}: every folder, two recorded
  rounds, the first with a compile bound of 600 s; records under `krn/krn.py/evidence/bench/board7/<host>-<env>/`,
  fetched into the lake.
  - silo (`krn-board7-silo-krn` 538, `-bench` 539) and pedro-cvlab (1922, 1923): krn's rows, then every other
    language of `bench` (Numba-CUDA-MLIR's `_cuda.py` and `nvmath` among them).
  - GH200: krn's rows in 8 `debug-g` jobs of about 8 folders, one round each (PBS 4342662 to 4342679); the other
    languages follow in 8 more.
  - M4 Pro: one session a folder and environment (`krn`, `bench-metal`, `julia`) from a frozen copy at
    `/private/tmp/krn-board7`, the convolutions at `small` and `mid`.
  - Not run: crimson (21 GiB free, below the 30 GiB an environment build keeps), gold (held by another user).
  - The count: each device's cells at the largest size class another language ran correctly, krn's best correct
    row against the fastest other, or against `nvmath` alone where the problem requires it (#board-aim,
    #board-product-oracle).
  - **Read 2026-12-01.** krn the fastest in 135 of 307 cells on the RTX 4090 (44%), 110 of 275 on the RTX 5080 (40%)
    and 119 of 311 on the M4 Pro (38%, its first round); the GH200's other languages had not run. Two faults found on
    the way, neither in krn's kernels:
    - `mb data lake materialize` wrote the earliest of a growing record file's fetched copies into the tree and the
      later ones into `.conflicts/`, so the card folders first read as 10 to 30% of their rows; the analysis takes the
      largest copy of each file (`packages/mainboard/ISSUES.md`, 2026-12-01).
    - silo's kernel killed every board session at about 46 GB (krn at 23:58 and 00:34, the others at 02:35 and 04:35):
      memory grows item by item over a session (2.9 to 8.5 GB in ten minutes of a rerun) while `E_functions` alone
      stays near 4 GB. kbench's check also held 46 GB of float64 copies for one 805-million-element output; it now
      compares in chunks of 16 M elements with the same verdict, largest error and ULP distance (checked against the
      whole-array formulas). A replay of krn's session on 2026-12-01 found the rest: Python allocations stayed under
      50 MB and the session sat at 3 to 6.6 GB between items, until `L1_normalization`, where the float64 reference
      held every temporary of a 4.3 GB batch-norm input whole and the session passed 37.7 GB in two minutes. The
      reference now works one index of a kept axis at a time (2.1 GB less at mid), and silo's RAM-backed `/tmp` gave
      back 13 GB of stale tree copies and compile caches.
  - **What loses, by family** (the cards): the special functions (68 cells a card) and the activations (31 to 34),
    1 to 9% behind torch and CuPy, all through `krn.lib.maps.each`. Nsight Compute on the RTX 4090: an element a
    thread was level at float32 and 4 to 13% behind at 16 bits; tiles of 1024 over 256 threads match or beat torch at
    float32, float16 and bfloat16 for light functions, and stay 1 to 11% behind at bfloat16 for heavy ones (sin,
    digamma, erfinv, gammaln). `each` now runs those tiles on NVIDIA cards and runs of 4096 on the Apple GPU
    (`lib/maps.py`), checked against NumPy on both. On the M4 Pro the same sweep (runs of 2048 to 16384, 0 to 1024
    threads) moves nothing past 2%: sin and sigmoid at 1137 to 1173 us against torch's 1129 to 1157 at 16 bits, and
    2297 to 2365 against 2297 to 2304 at float32, so the Mac's 2 to 10% at `kb` is not the schedule; measured next
    with the Metal counters. A wall-clock wait on a krn event costs about 0.7 ms (the device
    waiter thread), which kbench's own clock does not pay; a runtime task of its own, not a board one.
  - **The library's tiles of a line**: a line padded to 4096 staged its tile three times, 98 KB, past the M4 Pro's
    32 KB; a disk-cached build from an older planner had hidden the refusal until the cache evicted it. Each vendor's
    tile shape now names its longest line (1024 on Apple, 4096 on NVIDIA), past which a line takes the chunked path.

- [x] **Train 18:00, December 10** {#train-1210-1800}: Lane C's C1 to C4 (the MX block-scaled products on the
  RTX 5080's matrix unit, NVFP4's `mma.sync` called from a kernel, B1's matrix-vector product through it) plus the
  refusal of codes under 8 bits off the instruction, merged into `main` as `c8fa6051` after its gate
  ([lanes-1210.md](../lanes-1210.md#together-trains): six devices, 873 tests each, no failure of the train's own,
  device code identical, no cell slower in the five-card fit). **Cells closed: none**, since a train runs no
  BEST campaign; rows that now exist and read `correct` in one session on the RTX 5080: B1's nine krn rows on the
  instruction and the 36 native MX rows of the matmul family. **Cells left, by cause:** the NVFP4 rows of the
  matmul family wait for the library path and the scaled tile (C5, C6: the unit's NVFP4 row runs 1.36 to 1.59
  times its MXFP4 row); a sub-8-bit row exists only under a native list, and a kbench session on the RTX 4090
  refuses all 45 before setup; the GH200's 193 lost cells are unchanged by this train and stay with their owners
  in the cause table above ("The board as a tree").
- [x] **Train 23:00, December 10** {#train-1210-2300}: Lane A's fair board (one seed a session and a campaign
  replicate, input sets checked after the timed series and rotated between batches, plan rows marked, each GPU
  row's share of its device's speed of light, the `impossible` status) and Lane B's held calls (a held launch and
  library call and their replays, the CCCL scan and cuDNN convolution held, a contest's round bounded by the bytes
  it keeps queued), merged into `main` as `5f006013` at 00:45 on December 11 after its gate
  ([lanes-1210.md](../lanes-1210.md#together-trains): five devices, 0 failed of the train's own, no outcome
  differing from the trunk, device code identical in 13,860 texts, one BEST fit of the A/B panel over the RTX
  5080, RTX 4090, RTX 3090, Thor and the M4 Pro with no cell slower, every call-time row 0.20 to 0.75 of the
  trunk's). **Cells closed: none**, since a train runs no BEST campaign; what the board gains is its own
  honesty: every row now records its input sets, whether its call is a prepared plan and its share of the
  device's speed of light. **Cells left, by cause:** two `GM_02_prefix_sum` mid rows (float32, mxfp8) read
  `loose` on every CPU place because their bound of 32 float32 spacings was fitted on one input set and four are
  checked now (39.23 and 41.32); one float16 convolution row a card sits 0.0315 over the example's `rtol 0.001,
  atol 0.0001` on some input sets (`L1_056` mid on the RTX 3090 and Thor, `L1_068` mid on the RTX 5080); both go
  to Lane A as bounds that have to come from the algorithm and the type's spacing. Thor's trunk computed 12 loss
  rows wrongly (`L1_095`, `L1_098`, `L1_099`; errors 0.046 to 1.02) that the train computes right, by a commit
  nobody has named yet (a bisect is asked). The GH200's lost cells are unchanged and this gate ran no GH200 part
  (the Miyabi login has been down since about 18:37); the two-card defect of the base and the NVFP4 unit ride the
  last train.
- [x] **Train 05:00, December 11** {#train-1210-0500}: nothing merged, and `main` is still the 23:00 train
  ([lanes-1210.md](../lanes-1210.md#together-trains)). The gate's A/B on Thor (sm_110a) refused four candidates,
  each on a row of the panel that no lane's board had put beside the trunk there. Two refusals stand: the tile
  lanes (G1's tile runs and blocked prefill, the clip) for `matmul 256 @ 256x1` at 15.25 to 18.69 us, and the
  last candidate, `train/0500b` at `36c5e916` (the block-scaled product and NVFP4 in the library, the AMD
  backend, the Intel backend), for a plain f32 `matmul 4 @ 4x1` at 9.83 to 10.06 us (+2.3% [+1.5%, +3.2%] by
  BEST over 12 rounds), one wrapper frame of `lib.matmul`, measured. Two were the gate's own, found after the
  verdict: `matmul plan 256` at 15.4 to 70.7 us was a stale entry of Thor's persisted tuning store (a winner one
  candidate stored under a key the next shared; from an empty store every candidate runs cuBLASLt in 14.9 us),
  and `softmax 6x2500` at 8.15 to 9.31 us was the call probe timing one side at 512 calls a batch and the other
  at 256 (at equal batch Lane B's call is 6% faster). On those two the manager took Lane B's commits past the
  23:00 train off the candidate; the candidate that holds them (`train/0500` at `0449ba11`) then read clean on
  Thor and the RTX 3090 from an empty store at 06:04 (no row slower, the floor row and nine call rows faster),
  past the last train's time, and reads about 6% slower on the RTX 4090's `cumsum 1048576` (11 of 12 rounds,
  BEST undecided), so it is the next train's first candidate once that cell is read. `train/0500b` failed no test of
  its own on the five timing devices and shows no other slower cell. **Cells closed: none**, since a train runs
  no BEST campaign, and none can move: the board's code is the 23:00 train's. What the board would gain from
  `train/0500b`: the 12 nvfp4 cells a size of the encoded
  matmul rows on the RTX 5080 (13.6 to 28.2 us at small; `L1_003_batched_matmul` at kb 6.47 ms), NVFP4 at 4,096
  cubed in 1,371.9 us (0.85 of cuBLAS's bf16 time), and rows on an AMD and an Intel card for the first time.
  **Cells left, by cause:** on that branch, on the RTX 5080, 32 of the 39 small MX cells of the encoded matmul
  rows sit at 1.07 to 1.31 of the trunk's (+1.7 to +3.6 us a call; the trunk's rows ran a bench-local kernel
  called directly, and a plan's call restarts its bound launch by the generic start, 36 Python calls against 22:
  the launcher's), and `L1_008_matmul_irregular_shapes` at kb in mxfp6 and mxfp8 at 1.05 and 1.06 (96
  instructions a tile against the trunk's 93 at k = 2,976, read and computed; the rest not accounted for); an
  NVFP4 `@` call whose tensor scale changes a call costs 1,895 Python calls against 446, because a runtime float
  is matched bit for bit as a key of the kept launch (measured; a plan does not pay it); `L1_007` at small k is
  bound by its stores, not by the unit; Thor has no block-scaled instruction, so `.scaled` of NVFP4 raises there.
  On main: the two `GM_02_prefix_sum` rows and the float16 convolution rows of the 23:00 train are unchanged, and
  so is the two-card defect of the base (its fix is on Lane B's branch). The GH200's lost cells and its 31
  attention cells are unmeasured and the work aimed at them (G1) is not on main: the Miyabi login has been down
  since about 18:37 on December 10, so no GH200 job ran after it.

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
- [ ] Rebuild the board with `mb run python -m kbench.report best` as each replicated part lands, and update the state above.
- [ ] The General's contest past the cut (December 7). A first call stops at the first body that holds the device
  past `CONTEST_MILLISECONDS` (20 ms), because a later body cannot be stopped once it starts and L1_097's portable
  attention is a hundred times slower than the vendor's. So above the cut the vendor body is never challenged: the
  M4 Pro's linear cross entropy at 100 tokens keeps MPS or MPSGraph at 19.9 to 23.9 ms where krn's body takes 13.9 to
  15.1 (three cells, 1.75 to 1.91 times MLX against 1.20 to 1.23). Raising the constant only moves the line. Bounding
  the cost needs a time for the later body before it runs, and three ways give one: (a) a body states a bound for
  its arguments (`on(..., seconds=...)`, for a product its flops over the device's measured rate, which the device
  tags now hold), and the contest runs it past the cut when the bound is within `FAR` of the fastest; (b) the
  contest of a smaller class of the same problem is kept as the ratio of the bodies, and a larger class tries the
  body that won below it first; (c) the later bodies are tried one a call on the calls after the first, which bounds
  the first call but not the sum. (a) is the one that bounds every call and reads no history, at the price of one
  argument a body; it waits on the owner's word, since it adds to the General's surface.
- [ ] A confirmation round on the contested cells after the screening.
- [ ] The warm launch floor beside torch's (December 5, `evidence/bench/checks-1205/floor-gb10`): E_functions'
  `each(held, y, fn=math.cos, acc=T.f32)` at 1,000 values takes 15.1 us a call on gold's GB10 in board 9's tree and
  6.0 with `held-form.diff` and `hot-views.diff`, against 2.4 for torch's `cos` into a kept result. On GH200 board 9 had
  krn at 31 us against torch's 16 and CuPy's 15 at every size, so this floor decides E_functions, N4 and N5 (97 cells)
  and most of the collectives. What is left on gold is about 20 Python steps around the driver call (the hot launch's
  context checks, its match, the stream's admit and keep), the driver call an eighth of the profile. A launch is cheap
  on the GH200 too: the fastest row at a folder's smallest size was torch's 4.4 us (a transpose, a view), Mojo's 6.8,
  krn's 9.5 (GM_04), Triton's 10.5 and CuPy's 11.9 (`b9_floor.sql`), so torch's 16 us cos is torch's own path, krn's 31
  is the path `held-form.diff` shortens, and the gold ratio projects it to about 12. The GH200 check
  (`krn-check-gh200-held-form`, the tree against the four diffs in turn on one node) measured it: E1_asin, E1_cos, N4
  and N5 went from 26 to 30 us a call to 11 to 15 at every decade, 2.0 to 2.5 times faster, every row correct, and
  E1_exp, whose function was already held, stayed at 12.5. That puts krn under torch's 16 and CuPy's 15 in these cells,
  so the next redesign of the hot launch (one closure a held call, one token for its context) is for the gap to the
  4.4 us floor. ([rows](../../evidence/bench/checks-1205/held-form/), `heldform.sql` beside them) By layer on gold (`hot_layers_probe.py`, best of five batches, about 0.5 us of noise): the
  whole `each` 5.5 to 5.9 us, the held launch's `take` 4.9 to 5.7, the pinned launch with its stream bookkeeping 2.6 to
  3.2, the bare `cuLaunchKernel` 2.0 to 3.0 through cuda-python and 2.1 to 3.2 through ctypes, over three runs. The
  driver call is about torch's whole call (2.4), so no binding buys time; what is krn's own is the 2 to 3 us of `take`
  above it. Its steps timed alone (`take_steps_probe.py`, each with about 0.1 to 0.4 us of its own loop, so they sum
  past the whole): the context check `_current` 1.46 us (three context variables, the settings, the recorder, the
  generation and the operation stamp), `_match` 1.26, `_shaped` 0.89, the held launch's lock 0.64, the replay's operands
  0.41, then the stream's `admit`, `produced` and `keep_launch` at 0.30 to 0.33 each, two more takes of the keeper's
  lock and two more walks over the arguments. The redesign these name: one token that stands for the whole context, set
  wherever a stream, device, settings, recorder or generation changes, so `_current` is one comparison; the match
  compiled into the held launch from the kept call's shape; and one keeper call that admits and keeps under one lock.
- [ ] MLX at float16 and bfloat16: its versions are generic over the type but not listed in `[types]`. Ready in
  `between-replicates.diff` (December 5): MLX reads NumPy through the buffer protocol, which has no bfloat16, so the
  new `kbench.mlx` moves bfloat16 as `uint16`, and 30 more folders list MLX at the half types (33 in all). All 233 declared cells pass
  on the M4 Pro at small size. MLX computes in the half type, so pairs that miss their bound stay out with the cause
  in `common.toml`: GM_02, N3, L1_023, L1_086, L1_089 and L1_097 whole; sigmoid and swish at bfloat16; selu, elu,
  KL divergence, batch, instance and group norm, the three average poolings, the mean and cumprod at both; the L1
  norm, the reverse and the masked cumsum at float16; expit at bfloat16.
- [ ] `krn_library` matmul at bfloat16: krn's library kernel takes f16, f32 or f64 and MPS f16 or f32 (`NoCandidate`).
- [ ] The CPU lines: krn's CPU backend against NumPy and numba, once the versions run there.
- [ ] A competitor's resume key holds krn's whole package: a row's place is a krn device whose revision hashes
  `src/krn`, so any krn edit measures every language again (board 9's second part could resume nothing from its first).
  Key the place by the harness, the device, the driver and the settings, and add krn's package only to the keys of
  krn's own versions (`krn`, `krn_library`). A harness change, so it lands between replicates, never inside one.
  - Ready in a copy on December 5: `Place.revision` takes the cell's language, and the bench's `_runtime_revision`
    hashes `src/krn` only for `languages.is_ours`. A line added to a krn source file moved the krn cell's revision and
    left the torch cell's as it was.
- [ ] Grace CPU throughput: krn's matmul takes 24 s a call at 10000³ (about 0.08 TFLOP/s on 72 cores), softmax
  5.6 s over 10⁸ values and the depthwise-separable convolution 5.5 s at batch 100, in every type, so these CPU cells
  of `L1_001`, `L1_016`, `L1_023` and `L1_086` end `timeout` on the GH200 (board 9, jobs 4391592 and 4393191).
  Profile one softmax call on the Grace (threads used, vector width, the half types' conversions) before any change.
  - The shared cause, December 6 (the rows from GM_03's histogram on in `docs/leaderboard-bugs.md`): a CPU runs a
    block's threads one after another, and a kernel that joins a barrier or a collective keeps each thread a frame
    the barrier suspends, so blocks of 128 to 1,024 threads cost the CPU 10 to 200 times their work.
    `histogram-grid`, `cpu-line-tiles` and `cpu-lanes` give the CPU blocks of one thread where the planners wrote a
    GPU's count, the last from one target fact, `Target.block_lanes(most)`, read by the chunked lines, the tensor
    softmax rows and the tensor scans; `cpu-tile-loops`, `cpu-flat-pointers`, `cpu-chunk-spread` and
    `cpu-compute-units` fix the CPU loops beneath them. On Grace the whole stack takes GM_03 at one code from 557 to
    11.2 us, softmax at 1,000 squared from 48 to 0.57 ms, the cumprod of 1,000 squared from 7.76 to 0.31 ms, and the
    log softmax of 10,000 squared and the layer norm of 100⁴ from timeouts to 72 and 14.6 ms, with no verdict worse
    and the card's rows and PTX unchanged. One lane's long float32 chain moved a layer norm past its tolerance, so a
    block of one lane sums runs of 64 (`partials.RUN`), which the GPU's lanes skip since runs cost its half types 1.4
    times; writing that helper exposed `helper-literals`, a capture bug. `tests/hardware/cpu_census.py` lists every
    launch of the leaderboard that still runs several threads a block on the CPU, tagged by whether it joins.
  - The CPU's products, December 6: with the frames gone, the CPU's matrix products are bound by the code of the tile
    product itself, about 125 GFLOP/s on Grace (1.7 a core) against NumPy's BLAS at 2.2 TFLOP/s, which keeps L1_097
    at 100, the prefill from 1,000 tokens and L1_010 and L1_011 at their largest sizes timing out. The kept assembly
    shows three causes, each general to the CPU's tile code: llvmlite leaves the SLP vectorizer off, so a tile's
    unrolled columns stayed scalar (`cpu-slp.diff` doubles the product, 100 to 200 GFLOP/s on the M4 Pro CPU, while
    `krn-check-1206-cpu-slp` times every CPU folder on both sides); a loop-carried tile is copied into a fresh local
    before its loop and back after, with its mask, where the initial value dies at the loop and could lend its
    storage (`carry-homes.diff` lends it: 287 to 354 GFLOP/s in float32 on gold's CPU, and the mask, now written
    once and read once, leaves the hot loop); and a mask that only `true` was ever stored into is still kept. A tile that
    fits the 32 vector registers (8 by 12 at 250 GFLOP/s against 203 for 16 by 16) is the last of them. Even all of
    them leave krn's own code several times short of a BLAS, so the CPU's product cells wait on a vendor route: rule
    22 names Accelerate for the Apple CPU, whose `lib_accelerate.py` and `lib_blas.py` the commit of November 17 deleted
    without a stated reason, and NVIDIA's NVPL BLAS (`nvpl-blas` on PyPI, LP64 and ILP64, OpenMP, strided batched
    GEMM, tuned for Neoverse V2) would serve Grace as `krn.lang.nv.nvpl`, with half types widened to float32. Both
    are the owner's call.
- [ ] krn's launch path is the floor of every small cell, the first lever of 777 mode, where sizes 1 to 1,000 are four
  of the seven and are all call cost. On gold's Arm cores (December 5, `GM_01`'s float32 vector add on the CPU) a call
  of one element takes 77 us against NumPy's 0.2, and cProfile finds no kernel time in it: 1,085 Python calls a launch,
  `launcher._base` twice, `_sizes` and `il_path.size_classes` over every argument, the plan and the key built again
  on each call although nothing changed since the last. Board 9's Grace rows show the same floor at 265 us (NumPy
  3.7 us), and on the Hopper krn's problems through a library or several launches sit at 30 to 70 us at size 1 where
  krn's plain launch takes 10 us and Torch 14 to 24. Proposed: a launch keeps its plan and key under the arguments'
  shapes, types and layouts, so a repeat call checks that key and goes straight to the native launch; measure the
  floor on the CPU and the Hopper before and after.
  ([probe and log](../../evidence/bench/checks-1205/cpu-floor/))
  - On gold's GPU (December 5, one element, 2,000 warm calls closed by one synchronize) the GPU path already keeps
    its launch: a plain kernel takes 3.8 us a call, which goes through a hot or replayed launch. `each` (all of
    E_functions) took 14.9 us because `Recent.held_of` held no `krn.math` function, so its calls placed the device
    and went through the launcher every time; holding a `Form` by identity, as a kernel is held, brings it to 5.4 us
    (in the scratch copy, for the patch after board 9). The softmax library call takes 18.9 us: `per_line`
    allocates its result each call (a quarter of the time), and a new result tensor makes the call only similar to
    the kept one, so it matches twice, replays the prepared launch (a fifth) and never becomes hot. A hot launch now
    takes tensors of the held views at other addresses, writing their addresses into its pinned launch's slots
    (`Pinned.hold`), and `_warm` matches no more (in the scratch copy, `tests/hardware/hot-views.diff`): 13.7 us a
    call against 19.3, results checked against NumPy, gold's launch integration tests passing. What is left is the
    result's allocation, 5.4 us of `krn.empty`: the driver's allocate and free take 1.3, and the rest is Python, a new
    `Allocation` record (0.36), its storage and permission (0.31), the finalizer (0.42), the shape checked twice
    (0.48 and 0.19) and the tensor's constructor (0.45). Sharing one `Allocation` would cut a step but breaks the
    aliasing checks, which read a storage's identity from `id(tensor.allocation)`; they should read the storage
    record's own identity first.
    ([probe and logs](../../evidence/bench/checks-1205/gpu-floor/))
  - Not every small cell is call cost. L1_089's cumsum took 57 us at 100 by 100 on the Hopper against 11 and 18 at
    10 and 1,000: the rows pass kept a matrix that one block's shared memory holds as one block, a 1 by 1 by 1 grid
    (25.5 us on gold's device). Rows that never meet now always go on the grid (in the scratch copy): 1.4 us there.
    The line functions were worse at size 1: board 9's log softmax took 170 us and layer norm 304 at one value,
    against about 37 and 80 at ten, all of it on the device, because `_tile` gave a line of one value a tile of 256
    lines and one thread. A tile now holds no more lines than the line count needs and takes more than one thread a
    column: 1.4 to 1.8 us on gold's device for one value, 2.4 to 6.1 for 1,000 lines of one, results unchanged. What
    is left in those cells is the library call itself, 21 to 35 us on gold. The GH200 check `held-form-gh200.toml`
    times the four fixes (the held `Form`, rows on the grid, the line tiles, hot launches by views) against the tree
    in turn on one node (two jobs: the maps, and the line functions with the cumsum).
    ([probe and logs](../../evidence/bench/checks-1205/gpu-floor/)) The line functions' job, read on December 6 (PBS
    4398697, `evidence/bench/checks-1205/lines/`, `lines_cmp.sql`'s query), takes every float32 and float16 cell at
    sizes 1 to 1,000 to 0.20 to 0.88 of the tree's time: softmax from 55.5 to 26.1 us at one value, log softmax from
    173.8 to 53.0, layer norm from 297.8 to 62.9 at 1⁴ and the cumsum from 57.1 to 12.4 at 100 by 100. At 10⁴ and
    10,000 squared every cell stays within 3%. No cell turns: Mojo takes 7.3 us at softmax's one value, 9.6 at layer
    norm's and 8.6 to 8.9 at the cumsum's, which leaves the call itself, 26 to 63 us for the line functions, as the
    floor to cut.
- [ ] krn's CPU loop runs ten times under NumPy's single-threaded add at 10⁶ elements: on gold 1,758 us against 174
  (7 GB/s against 71), and on Grace 4,805 us against 350 (board 9). Read the kept IR of `vector_add` for the CPU
  (`debug.keep`) for its vector width and what each item does, before any change.
- [ ] CPU product accuracy over a long inner axis: krn's CPU matrix-vector product of 16 rows of length 2²⁰ misses
  float64 by 0.009 to 0.022 at float16, bfloat16 and float32 alike on the M4 Pro, where NumPy's float32 product of the
  same inputs misses by 0.0004, 24 to 55 times less (`evidence/bench/checks-1205/cpu-matvec-accuracy/`). The type
  makes no difference, so the cause is the order of the float32 sum: `matmul_epilogue` adds each 8-deep partial
  product into one accumulator, a chain of k / 8 additions per output, where BLAS keeps several partial sums. It
  fails `L1_004` at mid size (k = 2²⁰) on gold's CPU at float16, the rows whose result is small enough that rtol 10⁻³
  falls under the error; board 9 measured the CPU only up to k = 10⁴, where it passes. The tree before the patch fails
  the same cell by the same 0.026 on gold and passes float32 and bfloat16 there, so the patch did not cause it. The
  fix belongs to how krn sums a long reduction on the CPU (several accumulators, or a chunked sum), for every kernel
  that accumulates over an axis, not to this product alone; measure its cost before choosing.
- [ ] Half convolutions on the matrix unit pull their sums toward zero: board 9 failed krn's `L1_056` at float16 and
  `L1_058` at bfloat16 on the GH200 at batch 100, where their largest errors (0.0315 and 0.25) are the output's own
  rounding and the failing element is a near-zero one. On the GB10 at `L1_056`'s shape, krn's own kernel (the
  matrix-unit tile for every type but float32) and cuDNN's tensor-op plan, which the dispatcher takes, err alike: where
  |y| < 0.01 the mean error is 1.6e-5 against 5.7e-6 for both float32 paths (FMA) and 3.8e-6 for NumPy's float32
  product of the same inputs; where |y| > 1 the results lean toward zero by 3.1e-5 on average (FMA paths 1e-9); and
  every image's worst near-zero element reaches 0.85 to 0.95 of the tolerance (atol 10⁻⁴), so a draw at batch 100
  crosses it. The cause is the tensor cores' truncating accumulation, the same as cuBLASLt's in the `L1_004` item
  (upstream row N8) (`evidence/bench/checks-1205/conv-half-accuracy/`). krn's own kernel can add each step's tile
  into a float32 accumulator outside the unit, at a cost to measure; cuDNN's plan has no such setting short of FMA
  math. Torch's GH200 rows of the same cells (queued) say whether every tensor-core body misses there, which decides
  between a half tolerance these problems state for the accumulation (`[tolerance.float16]`) and a change in krn alone.
  - December 8, the GH200's answer. Torch, torch_compile and Triton declare no float16 or bfloat16 version in the
    convolution folder there (`unsupported`), so no other body's rows decide it and the cells are outside the share.
    `tests/hardware/conv_half_ulps.py` ran each plan under every algorithm and math type cuDNN accepts on a quarter
    GH200 (PBS 4425404, 4425406, 4425466, 4425467): the failing outputs are 6 of 1.6e9 (`L1_056`, float16) and 4 of
    7.3e7 (`L1_058`, bfloat16), all sums that cancel to nearly zero, only tensor-op math leaves any outside (and the
    transposed ALGO_0 under any math), and an algorithm that sums in float32 and rounds once has a largest error of
    1.5e-5 among outputs under 1/16 against 1.3e-4 and 2.6e-4.
  - The change in krn alone is built and not listed: `tests/hardware/float32-conv-sums.diff` makes every cuDNN plan
    under FMA math and has `cudnn_plan` decline a half plan that cuDNN measured past the contest's cut of 20 ms and
    twice float32's, so `widened_plan` (float32 operands, one rounding) takes it where the device has the memory; the
    cut alone took the slow half plan untried (507 ms a call against the widened plan's 31,
    [#board-open](#board-open)'s contest item). Its six cases have 0 outputs outside (PBS 4425710). Its price, a
    kbench session of the folder in bfloat16 with it and without it on a quarter GH200 (PBS 4425691 against
    4425607): 48 cells correct on both sides, 46 of them more than 1.3 times slower, a median of 3.43 times (1.21 to
    49.8; `L1_055` at batch=10 10.8 to 104.8 ms, `L1_057` at batch=10 14.7 to 166.2 ms), `L1_058` at batch=100 from
    failed to correct at 31.5 ms, and `L1_058` at batch=1000 from correct at 172 ms to a timeout (a warm call of
    5.3 s, with no room on the slice for the float32 copies). The matrix unit is the whole of a half convolution's
    speed, and no setting keeps it with float32 sums. The same at batch=10, alternating in one job on one slice
    (`checks-1208-conv-abab-gh200-mig.toml`, PBS 4425833): bfloat16 a median 2.92 times slower over 9 problems (1.19
    to 11.1), and float16, not read before, a median 1.33 (0.98 to 7.14), five problems slower (`L1_055` 10.8 to
    77.0 ms, `L1_056` 8.7 to 24.5, `L1_062` 6.8 to 17.2, `L1_060` 9.2 to 18.8) and `L1_057`, `L1_058` and `L1_061`
    unchanged.
  - Waiting on the owner: a half tolerance these problems state (two cells pass, nothing slows), or the diff (every
    half convolution is right to the float32 tolerance and takes a median 3.4 times longer in bfloat16). The
    manager's recommendation is the stated tolerance, since performance comes first and the error is the vendor's
    own arithmetic for the type.
- [ ] A derived language takes its base's type declarations: kbench's `Common.types_for` reads only the derived
  name's, so torch.compile refused float16 and bfloat16 in `M1_async_copy_pipeline` and `S3_matmul_2_4` (board 9),
  and the other folders list `torch_compile` beside `torch` by hand. Lands with the resume-key change, between
  replicates; then drop the hand-listed entries.
  - Ready in a copy on December 5: a variant with a `derive` reads its base's declarations too, and the 11 folders'
    hand-listed entries are gone. Over every problem of the bench, torch.compile's types differ from eager torch's in
    4 (M1, S3 and `attention_block`'s two projected prefills) before and in none after.
- [ ] CuPy's `H2_hash` skips MD5 and SHA-256 ("not written for this language yet"). Move the torch version's
  constants and padding into `H2_hash/arrays.py`, array-agnostic as `XXH64` is, and write CuPy's on its wrapping
  uint32 arrays. Every H2 version's key holds `arrays.py`, so it lands between replicates.
  - Ready in a copy on December 5: a new `H2_hash/digests.py` holds the constants, the padding and the rounds as a
    `Digests` class built from three array calls (a full column, a stack, the padded message), every sum masked to 32
    bits so that wrapping uint32 and torch's int64 give the same bits. torch, CuPy and MLX build one each, so MLX gains
    the two digests too; `arrays.py` is unchanged, so NumPy's, Triton's and krn's keys stay. The small MD5, SHA-256,
    XXH64-rows and CRC rows pass for CuPy and torch on the GB10 and for MLX and torch on the M4 Pro.
- [ ] Pallas's provenance in its 8 folders names `jax-v0.12.0.1` (and L1_026's refusal "JAX 0.12.0.1") while the
  bench environment runs 0.12.1; JAX also marks Pallas's Triton backend deprecated, so Hopper's Pallas versions
  belong on Mosaic GPU next. The manifests are in every version's key, so the text changes between replicates.
  - Checked on December 5: the pin stays. At jax-v0.12.1 (commit f89b64d) upstream deleted
    `jax/experimental/pallas/ops/gpu/layer_norm.py`, `softmax.py` and `tests/pallas/triton_pallas_test.py`, the
    sources the Pallas versions of L1_001, L1_016, L1_023, L1_040, L1_047 and L1_088 adapted or follow, so
    jax-v0.12.0.1 (dc4af68) is the last tag that holds them, and its
    "deprecated at jax 0.12.0.1" lines are facts about that tag. Only L1_026's refusal names the runtime: it reads
    "JAX 0.12.1's Pallas Triton lowering has no rule for erf" in the copy, as T6 found on 0.12.1. The move to Mosaic
    GPU stays open.
- [ ] Rows whose device reads `unknown` (board 9: 42 NumPy rows in the F, G2, H1, N3 to N5 and R1 folders, and 12
  torch, torch.compile, Triton or Helion rows in F1 and F7): `kbench.placement.NumpyProbe` reads only `ndarray`
  outputs, so a version returning a NumPy scalar is unplaced, and `TorchProbe` reads only a lone tensor, so F1's and
  F7's tuples of two tensors are unplaced. Accept `np.generic`, and let every framework probe read a tuple of its
  arrays as `NumpyProbe` does; a harness change, between replicates.
  - Ready in a copy on December 5: an `OutputProbe` reads each part of a tuple or list output and answers where all
    parts agree; the framework, CUDA array and NumPy probes derive from it, and `NumpyProbe` takes `np.generic`. On
    the M4 Pro a NumPy scalar and a tuple of NumPy arrays read `cpu`, a tuple of two MPS tensors `gpu`, and an empty
    tuple and a tuple split across the CPU and the GPU `unknown`. krn's own probe is unchanged.
- [ ] krn's `L1_004` half matrix-vector product fails on the GH200 at 10⁴ (board 9, krn-121): on `sm_90a` the
  dispatcher puts cuBLASLt first, and its heuristic picks a tensor-core algorithm whose accumulation rounds toward
  zero over K / 16 steps, 4.63e-2 at K = 100,000 against the GB10's FMA pick at 3.74e-4 (upstream row N8). A product
  with a vector side should ask the heuristic for algorithms without tensor cores (`CUBLASLT_MATMUL_PREF_IMPL_MASK`),
  after a GH200 timing of both picks. krn's own kernel grows its error linearly with K (4.37e-3 at 100,000, 1.47
  tolerances, on the GH200 and the GB10), so it needs a pairwise or split accumulation before it can be the answer.
  `L1_056`'s float16 and `L1_058`'s bfloat16 failures at batch 100 share the mechanism (the half convolution item).
  krn's source is in every resume key, so the change lands between replicates.
  - Ready in a copy on December 5: `cublaslt.Units.allowed` sets `IMPL_MASK` to every unit but the tensor cores for a half
    product with a vector side, under every contract. On the GB10 the plan's error at K = 100,000 fell from 3.74e-4 to
    1.78e-4, and the four matmul integration files pass. The repeatable contract there moved from 3.74e-4 to 4.37e-3:
    with no split reduction and no tensor core, cuBLASLt offers only algorithm 16, an unsplit FMA sum whose error
    equals krn's own kernel's. On the GH200 the same contract gave 4.63e-2 before. With the patch, krn's `L1_004`
    passes on the GB10's GPU at float16 and bfloat16, small and mid size (k = 2²⁰); its CPU cell fails at float16
    there, the CPU accuracy item's cause (`evidence/bench/checks-1205/l1004-gb10/`).
  - The GH200 agrees (jobs 4395545 and 4395553): on a quarter and on a whole GH200 the heuristic's first pick is
    tensor-core algorithm 66 (9.25e-4 to 1.89e-3 at K = 10,000, 1.11e-2 to 4.63e-2 at 100,000), and its first FMA pick
    algorithm 13 gives 1.85e-5 to 2.31e-5 and 7.20e-5 to 3.74e-4. Timed on a whole GH200 (job 4395603, 4096 rows, 50
    calls), the FMA pick is faster at K = 10,000 (56.6 against 64.2 µs in float16, 63.3 against 75.1 in bfloat16) and
    1.3 times slower at 100,000 (290 against 224 µs, 2.8 against 3.7 TB/s), where the tensor-core result is 150 times
    further off. L1_004 times K = 2²⁰, where only the FMA route can pass, so the change is ready to land; the 10⁵ gap
    is the next item.
- [ ] krn's cuBLASLt plan takes the heuristic's first algorithm (`matmul_algo_get_heuristic` with a limit of 1). For
  the half matrix-vector product under the FMA mask on the GH200 that pick moves 2.8 TB/s at K = 100,000 where the
  tensor-core kernel moves 3.7, and the heuristic offers FMA algorithm 13 with splits of 7, 16, 32 and 33 there. Time
  the first few candidates once per plan key and keep the fastest, as `@`'s contract says routes are chosen
  (measured and cached), after a GH200 timing of those candidates at K = 10⁵ and 2²⁰ shows one closes the gap.
  - Timed on December 5 (job 4395692, `roadmap/upstream/nv-cublaslt-half-matvec-hopper/units.py`, four candidates a
    mask, 20 calls, 4096 rows, 2048 at 2²⁰): timing does not close the gap. At K = 100,000 the four FMA splits run within 1% of each
    other (292 to 296 µs, 2.8 TB/s) against 226 µs for the tensor-core pick; at 2²⁰ the heuristic offers one FMA
    candidate worth timing (algorithm 13, split 132, 1.53 ms, 2.8 TB/s, against 1.15 ms) and a second, algorithm 16
    without a split, that takes 92 ms. Only at K = 10,000 does the choice matter: 70.4 µs for the fourth FMA candidate
    against 79.6 for the first, 13%. The ceiling is algorithm 13 itself, so the 1.3 times at K ≥ 10⁵ needs a body
    that streams the matrix at the tensor-core rate with FMA accuracy: krn's own matrix-vector kernel with a split
    accumulation (the "ours" item above), measured against both picks. Timing the first candidates stays worth its
    13% at small K, kept to candidates the heuristic ranks without a 60-times outlier (time each once, drop any
    slower than twice the first).
- [ ] The rules gate's findings in the files December 5 changed: `il/passes/grid.py` (member order, one-use
  helper, a name of one letter, `FOLDED` to a constants module, an absolute import, branches), `runtime/launcher.py`
  (`_admit`'s docstring) and kbench's `protocol.py`, `data.py` and `plugin.py` (docstrings, a long comment, nullable
  flags, a module helper used by one method). krn's source and the harness are in every resume key, so they are fixed
  between replicates, with `MB_REFACTOR_SESSION=<id> mb code rules gate <files> --root krn/krn.py --new`.
  - Ready in a copy on December 5: `grid.py` keeps only the module's two classes (a pass and its rewriter), and the
    names of the two decisions the launch path reads (`GRID_FOLDED`, `ROWS_ON_GRID`) moved to
    `krn/_internals/constants.py`, so `il_path.py` no longer repeats the chunks pass's text. `_admit`, the protocol's
    and `data.py`'s docstrings open with one short sentence, the two long comments are one line each, and `_drawn`
    is a method of `Case`. The `bool | None` of `pytest_timeout_set_timer` is pytest-timeout's hook signature and
    stays. The grid, reduction, row reproducibility and explain tests pass on the GB10, and a small `L1_023` session
    on the M4 Pro measures krn, NumPy and torch as before.
  - The gate's findings on the patch's own lines are fixed in the copy: the unit mask is `Units.allowed`, a
    classmethod of the flag rather than a module function read once, and `NativeDevice.page_locked`'s docstring
    opens with one sentence. What it still reports in those files was there before the patch: `Plan.__init__`'s
    41-statement `try`, the member order of `CoreDevice`, `CUDADevice` and `CUDAStream`, `_upload`'s two Boolean
    flags, `factories.py`'s private backend calls and nullable flags, `effective_arithmetic` read once, and kbench's
    constants used across modules. The competitor files keep their upstream names (`t`, `v`) and carry no
    docstrings, since a version's tokens are what the leaderboard counts.
  - The patch lands in this order, which reproduces the copy byte for byte: `held-form`, `rows-grid`, `line-tiles`,
    `hot-views`, `serial-scan`, `between-replicates`, `default-replay`, `planned-contest`, then `rules-cleanup`
    (December 5), which none of the queued GH200 checks applies. It fixes the gate's findings on the later diffs' own
    lines: summaries of one sentence, a plan's contest as the `calls` a choice stands for rather than a second Boolean
    of `choose`, `Pinned` in a module of its own whose `hold` and `takes` take sequences, the hot match in two parts
    under the branch ceiling, a scan chunk's carried totals keyed by value rather than `id()`, and the driver stub's
    missing `cuPointerGetAttribute`, which `between-replicates.diff` calls. That diff's matmul reference divided by
    zero for an empty b (three zero-extent product cells on gold) and is fixed in place. Left as they were before the
    diffs: `ChunkPass`'s and `Dispatcher`'s member order, the `Match` enum outside an `enums.py`, and `kernel.py`'s
    import of `Form` from `_internals`, which krn's rules allow.
  - `tile-cells` (December 5, after `rules-cleanup`; it touches only `il/passes/tiles.py`, which no other diff
    touches) builds a tile load's address and checks with the squeezed axes first, so every element shares their part.
    On gold it takes 15% off L1_047's cached shape and leaves the large ones unchanged
    ([anatomy, cause 10](anatomy.md#anatomy-causes)), and on GH200 8 to 10% off the cached shape, again with no change
    at the large ones (`krn-check-gh200-l1047-variants`). Its own GH200 A/B over the tile folders,
    `krn-check-gh200-tile-cells`, moves no cell beyond noise (0.93 to 1.03; L1_047 float32 at sides 1 and 100 reads
    0.82 and 0.86 in its single round). It stays in the chain as a cleanup that costs nothing.
  - A register cap for streaming kernels (not a diff yet). NVVM's `minctasm` at 4 and 8 blocks a multiprocessor
    (`tests/hardware/minctasm-4.diff`, `minctasm-8.diff`) caps L1_047's kernel at 128 and 64 registers and takes
    GH200's 1,000 cubed from 3,707 to 1,739 and 1,651 us in float32 and from 4,966 to 3,420 and 2,352 in bfloat16,
    while gold's float32 loses 2 to 6% at its bandwidth. It lands after replicate 1 as a plan decision per device,
    named by `explain()`, once a rule picks the count; one round ranks the two caps both ways in bfloat16
    ([anatomy, the cap on GH200](anatomy.md#anatomy-causes)).
  - `max-nan` (December 5; it touches four files no other diff touches) spells every float32 maximum and minimum,
    elementwise and in folds, as one `max.NaN`. On gold it takes 4 to 10% off softmax, orders -0 below +0 and returns
    NVIDIA's canonical NaN ([anatomy, cause 7](anatomy.md#anatomy-causes)). It is an A/B; the form to land after it is
    `max-extremum.diff`, one `math<maximum>` from the IL's `combine` that each dialect spells (14 of 14 reduction and
    softmax integration tests on gold, Metal and the Mac's CPU). `krn-check-gh200-softmax-variants` timed it against
    the tree: 4.4 to 4.5% off the library's softmax in float32 and bfloat16, and it ranked the long-line forms, the tile
    sized to the row first, 2.13 times the library at 10,000 squared ([anatomy, softmax](anatomy.md#anatomy-softmax)).
  - `tensor-rank` (December 5, last; one line of `frontend/kernel.py`'s `extents`) stops reading `Tensor[E, L[r]]`'s
    rank as an extent, which refused every rank-1 `Tensor` parameter ("must have extent 1 on axis 0"). The Mac's
    Metal and CPU run rank-1 and rank-2 `Tensor` kernels with it, and `Matrix[E, 4, 8]` still refuses a (1, 12).
    The chain through `tile-cells`, then `max-extremum` and `tensor-rank`, applies to the tree and reproduces the
    scratch copy's `src` byte for byte.
  - `softmax-exact` and `fold-in-place` (December 5, after `tensor-rank`). The first divides softmax's exponentials,
    in `math.softmax`'s core and in the long-line write, as the sum's reciprocal corrected by two fused multiply-adds:
    bit-identical to the divide, and as fast as the plain reciprocal ([anatomy, cause 11](anatomy.md#anatomy-causes)).
    The second is one line of `il/passes/tiles.py`: a tile that a reduction folds in place may stay in registers, so
    tile softmax reads its input once, with no shared tile and one exp an element
    ([anatomy, cause 12](anatomy.md#anatomy-causes)). Gold's GB10 and the Mac pass 30 tile, reduction, softmax,
    normalization and scan integration files with the whole chain, which reproduces the scratch copy's `src` byte for
    byte. `krn-check-gh200-softmax-tiles` timed the tree, `softmax-exact` and both at the decade shapes: bit-identical
    everywhere, 12% off 10,000 squared and 38% off 1,000 squared in float32
    ([anatomy, softmax](anatomy.md#anatomy-softmax)).
  - After `fold-in-place`, in this order (December 5): `wide-lines` (a line of up to 10,240 values in one tile padded
    to a multiple of 2,048, which GH200 ranks first: 2.13 times the library at 10,000 squared), `line-offset` (a tile
    line's center taken twice, and the maximum subtracted before the log of the sum, so lines far from zero keep their
    digits; `wide-lines` alone fails `test_layer_normalization_preserves_small_deviations_on_long_rows` at 4 by
    10,000), `gb10-clusters` (the GB10 launches clusters, so C4 runs on gold), then the versions `c2-scan`,
    `c3-columns`, `m3-host-words` and `c4-flip` (C4 as a flip of host words in 16-byte tiles, as every other language
    does). The whole chain with these applies to the tree and reproduces the scratch copy byte for byte, `src` and
    versions. Gold passes 75 line, reduction and tile-method integration tests with it, hardware cases included.
    Queued on GH200: `krn-check-gh200-versions`, `krn-check-gh200-wide-lines` (the chain, `wide-lines`, and
    `line-offset` on top, layer norm timed too) and `krn-check-gh200-c4`. `aligned-cluster` is dropped: the `.aligned`
    barriers compile to the same SASS ([anatomy, C4](anatomy.md#anatomy-gh200-second)). Whether C4's version may leave
    distributed shared memory for the flip, as the competitors' versions already do, is the owner's call before it
    lands. `krn-check-gh200-versions`, read on December 6 (PBS 4402002, `evidence/bench/checks-1205/versions/`, the
    tree against the chain, least of two rounds a side): `m3-host-words` takes M3 from 32 to 37 us down to 10 to 16 at
    every size in both types, under torch's 16 to 18, so all 7 float32 cells turn. `c2-scan` takes C2 5 to 14% lower
    (1,484 to 1,292 us at 10⁶), which turns the float32 cell at 100 by 0.2 us; torch.compile still takes C2's large
    sizes at half krn's time. `c3-columns` is the trade-off: C3 goes from 316 to 77 us at 10⁶ and 65 to 57 at 10⁵,
    but from 40 to 56 at the sizes up to 10⁴, where the tree's version is already slower than torch.compile's 33 to
    40. No C3 cell turns either way. A size-keyed variant (the tree's body up to 10⁴) would take the better of the two,
    and torch.compile's 42 us at 10⁶ is the bar for the columns.
  - `staged-valid`, then `broadcast-view` (December 6, last; both touch only `il/passes/tiles.py`). The first keeps no
    mask byte beside a tile kept in shared memory or a table when one load's bounds alone decide its lanes (a load, or
    a scan of one), and has the reader compare its coordinates with those bounds. GM_07's `transpose` loses its 8
    `STS.U8` and 8 `LDS.U8` a trip and 4,096 shared bytes, and the 10,000-wide `cumsum_rows` its 9 of each, on gold.
    The second reads a broadcast of a reduction, an online pair or a scan from the source's home instead of staging
    it; no board kernel the probe read changes. A sweep of 32 tile, scan, transpose, softmax, reduction and
    normalization integration files found one bug in the first diff, a verdict looked up for a tile carried through
    a loop, which has none; the home now names the load that bounds it. Gold then passes all 32 with both (233 pass, 12
    skip, 2 expected IL failures) ([anatomy, staged masks](anatomy.md#anatomy-staged-masks)). Read on GH200 on
    December 6 (PBS 4402480, `evidence/bench/checks-1206/staged-valid/`, the chain against the chain with both, least
    device time through the anatomy plugin at 10,000 squared): GM_07's `transpose` goes from 650.1 to 435.0 us in
    float32 and 642.9 to 432.7 in bfloat16, with 4,096 fewer shared bytes and 100 registers against 56 (ptxas now
    unrolls the trip: 904 instructions against 418). The float32 `cumsum_rows` goes from 316.7 to 307.6 with 1,152
    fewer shared bytes, the bfloat16 one and every `L1_scan` kernel stay within 1%. The transpose still trails
    torch.compile's 258.6 us by 1.68 times (board 9), on 64-bit index arithmetic and 4-byte accesses
    ([anatomy, index width](anatomy.md#anatomy-index-width)).
  - `register-run` (December 6, on top of both; `il/passes/tiles.py` only), abstraction 2: a one-row tile the block's
    lanes times 4 divide is held in runs of 4 consecutive elements a lane, filled, stored and folded 16 bytes an
    access. On gold softmax's `tile_softmax` at 10,000 squared goes from 49.0 to 31.1 instructions an element and from
    128 registers with a spill to 68 without, and at 1,000 squared from 41.8 to 28.7 and 116 to 60 registers. Layer
    norm's chunked write is unchanged. The 32 integration files pass with it. Queued on GH200:
    `krn-check-gh200-register-run` (`tests/hardware/register-run-gh200.toml`), the four line folders at every decade
    in float32 and bfloat16, both sides in turn twice, then Nsight Compute's counters on each side. Read on December
    6 (PBS 4402483, `evidence/bench/checks-1206/register-run/`): at 10,000 squared softmax goes from 414.2 to 336.5 us
    in float32 and 434.5 to 263.5 in bfloat16, the log softmax from 431.9 to 384.6 and 436.8 to 351.0, every smaller
    decade within 7% either way and the normalizations L1_033 to L1_039 within 2% (1 to 8% at their smallest size).
    Each session reached its 300-second bound halfway, before L1_040. Nsight Compute reads counters on a Miyabi-G
    compute node: `tile_softmax` at 10,000 squared runs 380.3 us with 117 registers at 24.5% occupancy before and
    300.5 with 64 at 48.0% after.
  - `affine-markstein` (December 6, on top of the chain, `staged-valid` and `broadcast-view`; `la/lines/chunks.py`
    only), abstraction 3 in the library: the long-line affine write multiplies by the divisor's reciprocal and
    corrects each quotient with two fused multiply-adds where that reciprocal is normal. An exhaustive check first
    found the uncorrected bound: the correction is exact only for dividends of at least 2⁻¹⁰² (and short of
    overflow), which `softmax-exact.diff`'s docstring now says in place of "every normal weight"; with bounds a row
    computes once it equals the divide in all 1.6·10¹³ cases tried ([anatomy, cause 11](anatomy.md)). On gold the
    nine normalizations are bit for bit the divide's, and layer norm's `chunk_write` runs 8.6 instructions an element
    on its unmasked path instead of 15.3, with no `MUFU`, `FCHK` or call. On GH200
    (`krn-check-gh200-affine-markstein`, PBS 4402628) layer norm's `chunk_write` at 10,000 squared executes 44.9
    million warp instructions instead of 66.2 and runs 252.0 us instead of 260.8, and its long scoreboard stall rises
    from 21.9 to 35.0 cycles an instruction: the write waits on memory either way. Every row of L1_033 to L1_040 at
    the decades it reached (batch up to 100 for the 4-dimensional norms, 10,000 for the line norms, 100 for L1_040,
    the sessions bounded at 300 s) is within 4% of the chain's, both sides correct. The diff saves issue slots for
    when the write shares its warp with arithmetic, and no cell moves.
  - `lib-call` and `product-plans` (December 6, after `fallback-warning`; `lib-call` touches `lib/general.py`,
    `lib/lib.py`, `compiler/resolve.py` and `_internals/layout/view.py`, `product-plans` the L1_016 and M1 versions and
    their provenance). Board 9's GH200 rows give krn 60 of 313 float cells (19%, about the same at every decade), and
    the losses group by cause: 97 are the E1, N4 and N5 floor that `held-form` brings from 26 to 30 us to 11 to 15,
    under torch's 16 and CuPy's 15, and of the L1 folders' 100, 52 are products (nearly all the call at the sizes up
    to 1,000, which `default-replay` and `planned-contest` shorten), 37 the line kernels the chain's diffs time, 9 the
    GELU maps and 2 the convolutions. L1_016
    took 139 to 198 us at sizes 1 to 1,000 against Mojo's 9 to 86, an unplanned `lib.matmul(a.T, b)` each call. Timed
    step by step on gold, that call took 45.5 us against its plan's 4.85: the transpose rebuilt and validated its view,
    the General placed the call a second time through the problem's fields, the problem was resolved twice and its
    contract built from settings on every choice. `lib-call` keeps each of those once and takes the call to 27.1 us
    ([anatomy, the library's products](anatomy.md#anatomy-products)); `product-plans` gives the two folders the plan
    L1_001's version times. Gold passes 19 product, dispatch, view, numerics and graph integration files with it, the
    Mac 126 tests of them, and both versions are correct at every decade up to 1,000 cubed. Queued on GH200:
    `krn-check-gh200-lib-call`. A hot record for unplanned library calls, which would skip the remaining 22 us, needs
    each route's prepared run to take another call's tensors, as a kernel's pinned launch does. Read on December 6
    (PBS 4403098, `evidence/bench/checks-1206/lib-call/`, the chain against the chain with both, least of two rounds a
    side): L1_016 goes from 85 to 99 us to 12 to 22 at sizes 1 to 100 in every type, and from 137 to 202 to 27 to 79
    at 1,000. M1 goes from 227 to 347 to 94 to 209. The float32 L1_016 at 1,000 (78.5 against Mojo's 85.6) is the one
    cell that turns. At sizes 1 to 100 Mojo still takes 8.8 to 13.9 against 12.3 to 21.9, and torch's float64 product
    27 to 69 against M1's 94 to 209.
  - `trip-runs` (December 6, after `product-plans`; `_internals/il/passes/tiles.py` only). L1_026's tile GELU loses
    its three 10⁴ cells on GH200 by 1.07 times (7 of 15 held). Its kept SASS shows why: the loop over a whole tile
    moves one 16-byte run a lane a trip, so a lane has one load in flight, where Triton and torch issue two before
    the arithmetic. The diff takes two runs a trip in that loop wherever a lane holds an even number of runs, and the
    SASS then opens each trip with two `LDG.E.128` in both types. Gold passes the 32 tile, scan and reduction
    integration files with it (the Mac's GPU 35, with the profiler's), and the GELU's results are byte for byte the same
    ([anatomy, bandwidth cells](anatomy.md#anatomy-gh200)). Read on GH200 on December 6 (PBS 4403156,
    `evidence/bench/checks-1206/trip-runs/`, each side twice in turn, the lesser median): at 10⁴ the GELU goes from
    151.2 to 146.5 us in bfloat16, 150.6 to 146.7 in float16 and 244.6 to 241.7 in float32, every smaller size and
    float8 within 3% either way, and the control L1_088 within 1%. Board 9's torch took 139.7, 140.6 and 234.5, so
    krn still trails by 1.03 to 1.05 times and no cell moves. The other GELU and E_functions losses are not this:
    E1's 84 cells are the call floor at every size, 1.6 to 2.0 times torch even at 10⁶ elements.
  - `line-totals` and `line-grid` (December 6, after `trip-runs` and `waves`; `la/lines/` only). L1_040 at 100⁴ loses
    by 1.37 to 1.59 times, on the device (221 against Triton's 160 us in bfloat16) and on the host, since the board's
    median is the isolated calls (322.7 us isolated against 221.3 on the device). The write kernel's prologue folded
    four totals one after another (one of them twice), and both chunk kernels divided by the plan's piece count, so
    each launch carried a division check and an error buffer. `line-totals` gathers the totals in one pass (8 barriers,
    80 global loads and 6,891 instructions in `chunk_write`'s gold listing become 6, 41 and 4,804); `line-grid`
    launches lines by pieces by rows, which drops the division and the buffer and takes `normalize`'s host time on
    gold from 70.6 to 44.4 us (launches of 17.0 and 20.1 us become 9.1 and 11.2). Outputs are byte for byte the base's
    for every center and scale on long lines in both types, and the line tests pass on gold and the Mac
    ([anatomy, layer norm](anatomy.md#anatomy-gh200)). Read on GH200 on December 6 (PBS 4403211,
    `evidence/bench/checks-1206/line-prologue/`, each side twice in turn, the lesser median): L1_040 at 100⁴ goes from
    304.1 to 284.9 us in bfloat16, 300.6 to 283.8 in float16, 455.7 to 427.5 in float32 and 250.2 to 228.9 in float8,
    and L1_033 at batch 1 from 162.6 to 108.4 in both half types and 173.8 to 131.1 in float32 (batch 10 by 4 to 5%,
    batch 100 within 2%). At 100⁴ a call returns after 120.2 us where it took 180.4 (bfloat16). `chunk_write` drops
    from 142.0 to 135.5 us, but `chunk_sums` rises from 71.9 to 79.9: it holds 43 registers where it held 31, so two
    blocks of 512 threads share a multiprocessor where four did. Triton's 204.2 us is still 1.40 times ahead.
  - `row-opening` (December 6, after `line-totals` and `line-grid`; `compiler/validity.py`, `checks.py`, `capture.py`
    and `la/lines/tile.py`). L1_040's short lines (1⁴ and 10⁴) are host-bound: the tile kernel's means each kept an
    empty-row check, so its launch was never held and built an error buffer every call (25.6 us of host time on gold
    against softmax's 12.2). A row read from index 0 to its tensor's end can be empty only where the host's
    `check_empty_means` already refused the launch, so the capture drops the device check there, and the library's
    short-line kernels read their columns from each line's first value: no raise site, a held launch, 18.0 us a call,
    the 48 short-line outputs byte-identical. Its device tests on gold exposed a bug in `register-run`, whose vector store
    from a kept tile ignored the kept lanes' validity (a mean over an `x` with fewer rows than `out` wrote NaN), now
    fixed in that diff with all 72 line outputs unchanged ([leaderboard bugs](../../docs/leaderboard-bugs.md)). Queued on
    GH200: `krn-check-gh200-row-opening`, L1_040 and L1_023 at every decade with host and isolated times of the small
    calls. Read on December 6 (PBS 4403267, `evidence/bench/checks-1206/row-opening/`): L1_040 goes from 57 to 75 us
    to 33 to 37 at 1⁴ and 10⁴ in every type, and stays within 0.3% at 100⁴. L1_023 is 0 to 4% slower at the small
    sizes in every type (26.3 to 27.3 us at one element), a constant of about 0.8 us that the next A/B should confirm
    or rule out. The 48 outputs compared are byte-identical. No cell turns. Triton takes 24 us and Mojo 9 at L1_040's
    small sizes, and torch 16 to 18 and Mojo 7.3 at L1_023's. On GH200's Grace a held softmax call costs 21 us of host
    time, where gold's GB10 takes 12.2 for the same call. The small cells there are the launch path's
    ([launch floor](#board-open)).
  - `held-failures` and `fresh-output` (December 6, after `row-opening`; `_internals/cuda/failure.py`,
    `backends/_cuda_python.py`, `runtime/launcher.py`; `runtime/cuda_backend.py`, `constants.py`, `la/lines/tile.py`).
    A launch census over the board's krn rows (a kbench plugin that counts held, replayed and cold calls per kernel)
    found 17 of the first 57 kernels never held, all but C3's phases for an error buffer: attention, the convolutions,
    the packed matmul, log softmax, the hashes, C2, C4 and every packed-type map. Such a call cost 11.3 us of host time
    on gold against 4.0 for its twin without raise sites. A pinned launch now keeps its own quiet failure buffers and
    names each call's line: 5.4 us. A device keeps up to four buffers of a size from dead tensors of its default
    stream, so a library call's output allocation falls from 4.0 to 2.8 us ([anatomy](anatomy.md#anatomy-gh200)).
    Queued on GH200: `krn-check-gh200-held-failures-errors` (C2, C4, H2, L1_024) and `-library` (L1_040, L1_023, GM_04,
    the host probes and the failure tests).
  - `tile-reads`, `nvdisasm-silent` and `factory-refusal` (December 6, after `held-failures`; `il/passes/tiles.py`,
    `il/passes/pairs.py`, `compiler/capture.py`; `_internals/cuda/disassembler.py`; `frontend/memory.py`).
    `krn-check-gh200-wide-lines` found the wide tile route losing the log softmax and layer norm at 10,000 squared
    (371.7 to 582.3 us, 442.7 to 671.4) while softmax ran at 387 against the hand-written `narrow_exact`'s 222. A SASS
    mix of the three kernels by class and Python line
    (`tests/hardware/sass-mix/`) named the tiles pass: each element of a one-row tile found its row by a division by
    10,240, and a load that two folds read was read in each. The diff gives a one-row tile's position as its column,
    holds such a load in registers, and holds a normalizing method's receiver once, which the log softmax's capture
    read three times. The library's softmax then compiles to `narrow_exact`'s SASS (712 instructions against 710, 56
    registers against 68) and the layer norm reads its row once ([anatomy, softmax](anatomy.md#anatomy-softmax)). A
    mean's count is read from its load's bounds (the layer norm's three counts were 6 of its 12 barriers). The held
    line gave the log softmax's two folds one operand, which the pair pass made an online fold that raised on a padded
    row: the pair pass keeps two passes for a line a thread's registers hold, an online fold keeps its rows' validity,
    and `row_valid` reads through a home. The f32 log softmax then matches the chain bit for bit and takes 3,637 us
    against 5,854 at 10,000 squared on gold. `nvdisasm-silent` names the exit status and stderr of an nvdisasm that
    does not answer, as the env's did on a GH200 compute node. `factory-refusal` restores the host refusal of a
    dtype-first factory call, which a parametrized `T.f32` had broken. Queued on GH200:
    `krn-check-gh200-nvdisasm-probe` and `krn-check-gh200-tile-reads` (both sides at the decade shapes, bit
    comparison, the SASS mix, L1_023, L1_024 and L1_040 at decades).
  - `replay-keys` (December 6, after `factory-refusal`; `il/regions.py` and the six M4 Pro receipts) keys a recorded
    tree's line from its kernel's own line, so an edit above a kernel no longer breaks its receipts.
  - `gold-regressions` (December 6, after `replay-keys`; `il/print/access.py`, `_internals/cuda/core_device.py`,
    `la/lines/constants.py`, the driver stub). The gold device suite from a copy with every diff, beside the tree's own
    run and bisected one prefix of the chain at a time, found three regressions of the chain. `register-run` moved
    bool and sub-byte runs as vectors that the access printer converted one lane at a time, so LLVM's verifier refused
    a u1 tile copy. `line-offset` staged 40 KiB for example 298's line of 4,096 float32 values on a CPU, whose block
    memory is a 32 KiB stack tile, so the default tile's `widest` is now 2,048. `between-replicates` asked the driver
    for one pointer attribute, which fails for pageable memory and made compute-sanitizer report an API error on every
    copy in examples 405, 445 and 920; it now asks for several. Each reproduces on the chain and passes with the diff
    on the M4, its CPU and gold. The tree's own five gold failures (the factory refusal, the sm_121a subnormal entry
    three times, the stale receipts) are listed in `docs/leaderboard-bugs.md`.
  - `narrow-index`, then `index-affine` (December 6, after `gold-regressions`; `il/passes/tiles.py`, `il/builder.py`,
    `il/ops.py`, the printer and `nvvm/scalars.py`). The first indexes a tensor a 32-bit offset reaches in 32 bits, as
    Inductor does, and changes the specialization key, so it keeps the receipts again. The second marks address sums
    as never wrapping (`nsw`) and splits a cyclic tile's row and column from its position. On gold the transpose's
    SASS goes from 608 instructions a thread to about 694 with the first and about 962 with both, as the loop ptxas
    unrolls moves with each build ([anatomy, index width](anatomy.md#anatomy-index-width)). Whether either lands
    waits on `krn-check-gh200-narrow-index`, queued after `tile-reads`, which times the chain and both builds in turn
    on one node. `index-affine` also reads a run's alignment through a `select` on its bounds, since a wrapped `nsw`
    sum in a lane outside the tensor is poison and a branch on it was undefined. On GH200 both leave every cell within
    noise and halve the transpose's registers (100 to 56) and instructions (904 to 453 and 499): they stay.
  - `stage-pad`, `elements-unroll` and `banks` (December 6, after `index-affine`; `il/passes/tiles.py`, the printer,
    `il/banks.py`, `facts/targets.py`, `launch/il_path.py`). The transpose's stage was read 64 words apart a lane, all
    in bank 0, so every load of its store loop took 32 turns. `stage-pad` lengthens each row of a stage a reader
    crosses by one bank word. `elements-unroll` has LLVM unroll an element loop of up to 64 constant trips
    (`llvm.loop.unroll.full`), so the unrolling no longer turns on ptxas. `banks` is the tool that would have caught
    the first: it evaluates each block-shared index for the lanes of the first warp and adds an `il banks` decision
    to `explain()` for an access that takes more than one turn (32 for the transpose without the pad, none with it,
    float32 and float16, on gold). `krn-check-gh200-stage-pad` (queued after the narrow-index check) times the chain,
    the pad and the pad with the unroll on one node ([anatomy, index width](anatomy.md#anatomy-index-width)).
  - `hot-match`, `raises` and `filled` (December 6, after `banks`; `runtime/launcher.py`, `il/raises.py`,
    `launch/il_path.py`, `compiler/guarded.py`, `compiler/capture.py`, `compiler/composition.py` and
    `launch/capture.py`). `hot-match` matches a held call that repeats the same objects by identity over its kept
    tuples, in C, and reads its launch's currency from one counter of the operation tables. On the M4 `_current`
    goes from 0.35 to 0.23 us a call and `_match` from 0.62 to 0.35 to 0.42, and on gold a held `each` call takes
    5.82 and 6.26 us against 6.52 and 7.63 (two shapes, in turn). `raises` is tool 10: `explain()` names each raise
    site the capture registered, kept or cut by the passes, and flags a kernel whose launches bind an error buffer
    with no raise left. Its census of eight library calls on gold found raises in one kernel only, the log softmax's
    three contract checks. `filled` is abstraction 1's first fact: a launch keys a plain int's sign and an array's
    emptiness, and the capture reads an entry keyed so as at least 1, along with the least values of sums, products,
    quotients by a constant and counts rounded up to whole steps, so a division by such a count needs no check. On
    the M4 and gold the packed map's scaled read loses its 2 sites, `batched_matmul` its 6 and the convolutions their
    14, 9 and 11, every one, so their launches are held and bind no error buffer. A pointwise convolution of
    1 x 4 x 4 x 4 goes from 78.9 and 78.3 us a call to 51.4 and 52.4, and a batched product of 2 x 8 x 8 from 68.6
    and 69.0 to 41.3 and 41.6 (the M4, best of five batches of 2,000 calls, two rounds in turn). A width of 0 still
    raises ZeroDivisionError, and the attention prefill keeps only the empty-row check of its online maximum, which
    needs a fact of the loop's range ([anatomy, raise sites](anatomy.md#anatomy-raises)). Both keys enter the
    specialization key, so the receipts are kept again with the patch. `krn-check-gh200-hot-match` and
    `krn-check-gh200-facts` time them on GH200. Next on the host: one keeper call for a stream's admit and keep
    (about 0.3 us of the held call on gold). Read on December 6 (PBS 4404456, `evidence/bench/checks-1206/hot-match/`,
    `side_cmp.sql`): over the 38 float32 cells of the maps, N4, N5 and both GELUs, `hot-match` takes the median cell to
    0.973 of its time, 17 cells faster by more than 3% and none slower, so it stays. With the chain the maps sit at
    11.0 to 12.0 us at one value, where board 9 had Torch at 14.4 to 16.2 and CuPy at 14.0, and E1_cos falls from 29.5
    to 11.8: those small cells turn. Mojo's GELU still takes 8.9 at one value against krn's 13.1. `facts` read on
    December 6 (PBS 4404723, `evidence/bench/checks-1206/facts/`, float32 and mxfp8, two rounds in turn): the large
    calls keep their time within 3%, and the small mxfp8 ones gain, L1_097 at a sequence of 1 from 206.6 to 118.7 us
    and L1_086 at a batch of 1 from 680.6 to 539.4. Every session ran out its 380 s before attention_block and the
    vector add, on L1_086 at a batch of 100 and L1_097 at 100 and 1,000, which end `timeout` on both sides: that is
    the prefill `attention-products` replaces, timed by `krn-check-gh200-attention2`.
  - `softmax-masked` and `attention-products` (December 6, after `filled`; `lib/tensor_scan.py`, `lib/attention.py`
    and their integration files). L1_097 took 478 ms a call on GH200 at float32 and a sequence of 100 because the
    prefill computes Q K^T again for each 16 columns of V, 64 times at its width of 1,024. `lib.attention` is now a
    `General` whose portable body is the fused kernels and whose `products` body (NV and Apple) is two stacked
    products around a row softmax: the float32 scores are stored, and a half type's weights enter the second
    product as two half values, as in the prefill. It declines a causal call (a future NaN value would enter the
    second product with zero weight), operands that are not dense row-major, and scores whose working set passes an
    eighth of the device's memory. On gold the contest keeps it at every shape tried: L1_097 at a sequence of 10
    goes from 52.9 to 3.3 ms at float32 and from 38.1 to 3.7 at bfloat16, at 100 from 2,216 to 35, attention_block's
    heads (16 x 1,024 x 128) from 37.1 to 7.8 and flash_attention's (2 x 1,024 x 64) from 4.0 to 2.5, with errors
    equal to the fused route's ([anatomy, attention](anatomy.md#anatomy-attention)). Writing it found that the row
    softmax gave NaN for every row holding -inf (`softmax-masked`), and that a body whose capture fails leaves the
    contest as a refusal, so the device tests passed while `products` never ran; an integration test now runs each
    body of `attended` directly. `krn-check-gh200-attention` times both sides on GH200. Read on December 6 (PBS
    4404774, `evidence/bench/checks-1206/attention/`): the two integration files pass on the card (69, 3 skipped for
    Torch), and attention_block's prefill at 1,000 tokens goes from 7,362 to 913 us at bfloat16, 7,334 to 911 at
    float16 and 10,824 to 1,429 at float32, while its sizes 1 to 100 take 3 to 11% longer (8 to 13 us more). Every
    session then stuck in native code at 100,000 tokens and ended there, on both sides, so L1_097 and
    flash_attention were never reached; `krn-check-gh200-attention2` (`launch-floor-gh200.toml`) times those two
    alone. Read on December 6 (PBS 4405782, `evidence/bench/checks-1206/attention2/`, krn alone, a b a b): L1_097 at
    a sequence of 10 goes from 6,459 to 596 us at bfloat16, 6,461 to 583 at float16 and 7,867 to 320 at float32, and
    at 100, which timed out on side a, it now takes 3,340 us in the half types and 2,400 in float32. A sequence of 1
    takes 10 to 16% longer (65 to 76 us) and flash_attention's prefill at 1 to 100 queries 1 to 21% longer (56 to 67
    us at one), not yet explained. At 1,000 the first call overran kbench's 10 s on side b: a `General`'s first call
    ran the fused body too, and the abandoned call's memory failed every later row of the session (the prefill from
    1,000 queries and every decode row), so the decode is unmeasured on both sides (side a stuck in the prefill at
    1,000,000 queries and ended there). `general-contest` follows.
  - `launch-floor` (December 6, after `filled`; `runtime/cuda_backend.py`, `runtime/constants.py`,
    `runtime/launcher.py`, `_internals/launch/repeat.py`). Timing the four line calls at one value on gold with the
    whole chain (`evidence/bench/checks-1206/line-floor/`, best of five batches of 2,000 calls) split a library
    softmax call's 14.8 us into a held launch into a kept result (4.4), the result's allocation (3.0) and 6.2 us for
    a held launch whose result tensor is new at each call, the rest being `per_line` itself (1.0). Three causes:
    `fresh-output`'s four buffers a size cover four of the 256 launches a keep window frees at once, so 252 of them
    went back to the driver's pool (1,976 driver allocations in 2,000 calls); a scale written `partial(math.rms,
    eps=1e-5)` at each call never matched the held one (`matches_kept` compared partials by identity), so every layer
    norm call fell to a replay at 48.8 us; and each new result rebuilt its view's key to compare it. A small size now
    keeps as many buffers as a window frees while they hold no more than 16 MiB (511 driver allocations, all in the
    first windows), a partial matches by its function and bound values, and a new tensor that holds the held one's
    very view object (each tensor a device allocates of one shape and type does) matches at once. Softmax goes from
    14.4 to 12.5 us, the log softmax from 20.5 to 17.4 and the layer norm from 48.8 to 19.2 with a new partial at
    each call (19.8 to 18.6 with one partial); the launch and memory integration files pass on gold (90, 2 skipped).
    What is left of a new result's call is its allocation (3.0 us: the allocation record, the finalizer, the capture
    query and the element type looked up again) and the view, storage and alignment checks of the new tensor (about
    3.5). `krn-check-gh200-launch-floor` times both sides on GH200. Read on December 6 (PBS 4405780,
    `evidence/bench/checks-1206/launch-floor/`, two rounds in turn): the launch and memory integration files pass on
    the card, and the three library line calls take 12 to 17% less at their small sizes (1 to 100, the layer norm's 1
    and 10), softmax from 27.5 to 23.3 us at one value, the log softmax from 50.4 to 42.1 and the layer norm from 34.8
    to 30.7, while the vector add, the cumulative sum and every larger size keep their time within 3%.
  - `conv-widened` (December 6, after `filled`; `lang/nv/cudnn.py`, `lib/convolution/` and its integration file). On
    GH200 krn's float16 transposed convolutions took 3 to 8 times bfloat16's time and L1_072 4 to 30 times another
    type's, because cuDNN's float16 backward-data pass is held to FFT (its zero-workspace variants round partial
    sums to float16) and L1_072's half-type algorithms are slow. `convolved` gains a `widened` body: both operands
    widened once to float32, cuDNN's float32 plan with TF32 matrix units (a half type's value is exact in TF32, which
    the plan reads from the new `Problem.values`), and the result rounded once. On gold at the mid sizes it is the
    fastest body in 9 of 66 half-type cells, L1_065 float16 at 5.3 ms against 60 by FFT and L1_072 at 8.0 and 4.8 against
    24 and 23, each result within one ulp of the peak of krn's own ([anatomy, convolution in half
    types](anatomy.md#anatomy-conv-half)). An integration test runs every body of `convolved` directly.
    `krn-check-gh200-conv-widened` times both sides on GH200.
  - `cpu-launch` (December 6, after `launch-floor`; `backends/_cpu.py`, the new `runtime/fan_out.py`,
    `_internals/nvvm/module.py`, `compiler/plan.py`). NumPy took Grace's and the M4's CPU cells by 20 to 500 times on
    board 9, and the code was not the cause: the kernels' loops inline and vectorize ([anatomy, the CPU
    device](anatomy.md#anatomy-cpu)). The host was. A CPU launch planned and encoded its arguments again at every
    call (84 us for a vector add whose loop runs 3.5), since the CPU backend had no staged launch, allocated a new
    error buffer each time, and ran its blocks through Python futures, which take turns on the GIL (five blocks at
    100,000 values: 275 us against 46 on one thread). A launch is now encoded once into a frame of 8-byte words that
    a new chunk entry (`<kernel>.chunk(frame, i)`, printed beside the grid entry) reads, a quiet launch keeps its
    frame and error buffer for the next, and the chunks run natively: libdispatch's `dispatch_apply_f` on macOS,
    libgomp's `GOMP_parallel` on Linux around a claim loop of LLVM IR (`TEAM`), with a team no larger than the chunks,
    and Python threads elsewhere. A chunk walks at least 8,192 values. A kernel whose threads walk alone (an `items`
    loop, nothing shared, no barrier or collective, and no way to fail) takes one-thread blocks. On the M4 Pro (least
    of 200 warm calls, `evidence/bench/checks-1206/cpu-launch/`) the floor falls to 2.7 us; the vector add takes 50
    us at a million values against NumPy's 90 and 522 at ten million against 953; exp takes 31 us at 100,000 against
    116, 131 at a million against 1,160, and 1,018 at ten million against 12,263. On gold's 20 Arm cores (least of
    300) the team takes the add at 10,000 values from 36 to 7.5 us, at 100,000 from 336 to 13 and at a million from
    802 to 126 (NumPy 137), and exp at a million to 187 against NumPy's 1,503. A team of all 20 cores cost 94 us at
    10,000 values, since one fork waits on every core it wakes. The CPU and launch integration files pass on the Mac
    and gold (about 150 each) apart from `test_record_replay`'s kept receipts, whose keys the stack changed (they fail
    on `launch-floor` alone and are recorded again with the patch). Left: below 10,000 values NumPy's 0.2 us call
    beats krn's 2.7 of Python dispatch; the index checks the compiler inserts make nearly every element kernel one
    that can fail, which keeps it in blocks of threads (an equal-extents fact would drop them, about 2 times at
    10,000 and 100,000 values when removed by hand); and a raise ends its thread's whole run on every target that
    gives threads runs, so per-item lanes on the host come before one-thread blocks for kernels that can fail.
    `tests/hardware/cpu-launch.diff` applies on top of `launch-floor`.
  - `item-bounds` (December 6, after `register-bound`; `compiler/capture.py`). The index checks that kept element
    kernels able to fail on the CPU never fired: the host refuses a launch whose parameter axis an `items` loop's item
    indexes bare is shorter than the loop's count, so the capture now skips the check of an open loop's item on a
    parameter tensor, and the vector add and exp take one-thread blocks. On the M4 Pro the add goes from 8.6 to 3.9 us
    at 10,000 values and from 21.3 to about 10 at 100,000 (NumPy 8.2 to 8.7), and exp from 15.4 to 10.7 at 10,000
    against NumPy's 12.5 ([anatomy, the CPU device](anatomy.md#anatomy-cpu)). It replaced `equal-extents`, which
    keyed equal array extents into the launch signature to prove the same indices and timed the same. Its type checks
    pass and its rules add nothing. The Mac device suite on the whole landing set with it fails only
    `test_record_replay`'s kept receipts and `test_cpu_opt_level`, which counted instructions: with its checks gone the
    kernel's level-0 listing is shorter than the vectorized level 3 (269 against 390 lines), so the test now counts
    stack references, where level 0 keeps every local (127 against 31).
    `krn-check-gh200-grace-cpu` (`grace-cpu-gh200.toml`, PBS 4407687, 4407698 and 4407705) times Grace's CPU cells of the seven
    folders krn lost most on board 9 with three builds (`launch-floor`, then `cpu-launch`, then the check removal),
    shipped with `equal-extents`, which removes the same checks in those kernels.
  - `general-contest` (December 6, after `attention-products`; `lib/general.py`, `lib/lib.py`, a new
    `lib/constants.py`). A `General`'s first call of a problem ran every body that takes it at least four times
    whatever the first one's time, so L1_097's first call at a sequence of 1,000 on GH200 ran the fused body beside
    `products` and overran kbench's 10 s, and its memory failed the rest of the session. A body whose faster of two
    timed runs after its plans passes `CONTEST_MILLISECONDS` (5 ms, now shared with `lib`'s contest, which already
    stopped there) is kept without running the bodies after it, in a call and in a plan. On gold at L1_097's mid shape
    the first call at 1,000 takes 0.69 s and keeps `products`; the sequences of 1 to 100 still time both bodies
    ([anatomy, attention](anatomy.md#anatomy-attention)). A new case of `test_general_dispatch.py` fails without it
    and passes with it on the M4 Pro; ruff, pyrefly, ty and the rules add nothing (the comment of the constant moves
    with it), and the attention and library files pass. `krn-check-gh200-general-contest` and `-2`
    (`general-contest-gh200.toml`) run the two files on the card and time L1_097 and flash_attention with it, beside
    attention2's side b.
  - `general-device` (December 6, after `general-contest`; `lib/general.py`, `lib/attention.py`). Every library call
    through a `General` placed its arguments again (`place`, which walks each argument with `isinstance` and
    `is_dataclass`), though the library function that calls it placed them already, and attention placed them a third
    time in its body: 2.7 us of the General's cost on gold's GB10 and 4.0 on its CPU, 1.5 of it the placement
    ([anatomy, the General's call](anatomy.md#anatomy-general-call)). A call now runs on the device scope's device,
    else on its first tensor's, and falls back to `place` only for a call whose tensors are a struct's (matmul keeps
    its `device` hook); attention's bodies read `out.device`. Timed in turn on gold (best of five batches of 2,000
    warm calls): `_site` from 2.4 to 1.0 us, the 4 x 8 sum `x.sum(axis=1)` from 20.5 to 21.2 to 16.7 to 17.0 us on the
    GB10 and from 28.8 to 29.6 to 24.8 on the CPU, and `lib.attention` at L1_097's smallest cell from 32.7 to 33.8
    to 29.3 to 30.5. A first version with a `device` hook on each General measured the same and cost five hooks with
    copied signatures. The General, attention, reduction, scan, stacked product, graph and convolution files pass on
    gold's GB10 and CPU and on the M4 Pro; ruff, pyrefly and ty pass, and the rules gate finds one fewer finding
    than the base. The krn versions of the scans, reductions, attention and convolution folders reach these Generals.
    `krn-check-gh200-general-device` (`general-device-gh200.toml`) runs the files on the card and
    `tests/hardware/lib-call/general_probe.py` on the GPU and the Grace CPU, with and without, in turn. On the shared
    GB10 the contests themselves picked a body three times slower in some runs (`products` at 93.9 us a call after
    timing 18.6, the scan of 100 values at 29.5 against 20.7): a contest reads one noisy run of each body and keeps
    its pick for the problem's life.
  - `profile-tools` (December 6, after `general-device`; `profile/call.py`, `launched.py` and `spend.py` new,
    `profile/benchmark.py`, `_constants.py`, `__init__.py`, `debug.py`, `_internals/il/raises.py`). `krn.profile.steady`
    and `profile_call`, which reads a call's kernels on its device and its host time by module in passes of their own
    ([one call, host and device together](profiling.md#profile-call)), and `Explanation.raises` with each site's file
    and kernel ([anatomy, tools 13 and 14](anatomy.md#anatomy-tools)).
    ruff, pyrefly and ty pass on the whole stack with it; on the M4 Pro, gold's GB10 and gold's CPU its probe reads
    every call of the floor table ([anatomy, the host floor by module](anatomy.md#anatomy-host-floor)). The whole
    landing order with it builds with `tests/hardware/stack.sh <dest> all`.
  - `reduce-bits` (December 6, after `profile-tools`; `math/core/_reduce.py`). cos's large-argument reduction on
    Apple reads the mantissa of `y` in [1, 2) from its bits instead of a checked `.to(u32)`, so a kernel over
    `math.cos` keeps no raise site and binds no error buffer: one launch on the M4 Pro from 32.36 to 3.69 us, results
    bit-identical over 2**20 arguments past 2**13. A census of 24 unary functions in f32 and f16 found no other site
    (`evidence/bench/checks-1206/cos-raise/`).
  - `trace-cost` (December 6, after `reduce-bits`; `profile/profiler.py`, `profile/providers/nv/tracer.py` and
    `backends/_cuda_python.py`). A launch under a profiling session reads its function's facts once per card and
    geometry, its stream's CUPTI id once a session and the session's flags from its start, where each launch asked
    the driver and the context again: on the GB10 a traced call costs about 10 µs more than a steady one, not 13 to
    15 ([one call, host and device together](profiling.md#profile-call), `evidence/bench/checks-1206/call-profile/`).
  - `cut-call` (December 6, after `trace-cost`; the harness's `plugin.py`). An item whose call an overrun cut short in
    its first call or its body ends the session once its row is kept, with the stuck phase's status 75, and says why
    on the terminal: the cut call may still run on the device and hold its memory, and on GH200 every row after
    L1_058's and L1_097's cut first calls failed to allocate. A resumed session runs the rest and retries the cut row
    last. An overrun of the timed series cuts nothing and the session goes on. On the M4 Pro a session with a first
    call bounded at 1 ms ends after its first item, its row kept as `timeout`, and the resumed one measures all three
    (`evidence/bench/checks-1206/cut-call/`). A board part needs a bounded loop that reruns its session while it
    exits 75 to measure every row in one job.
  - Read on December 6 from the third GH200 checks of December 6 (`evidence/bench/checks-1206/`, sides compared by
    `tests/hardware/sides.py`, which replaces `side_ab.py`). `register-bound` (PBS 4406844 and 4406850, sides a b a b
    on one node) passes the integration files its build reaches and takes the log softmax at 10,000 squared from 324
    to 234 us in float32
    and from 394 to 253 in bfloat16 at the cap check (the rows 339 to 244, 401 to 264 and float8's 379 to 258), the
    float8 layer norm at 100 to the fourth from 196 to 155 and the bfloat16 GELU from 136 to 132; softmax and the
    layer norm's other types do not move. It relinks the float32 transpose from 56 registers to 32 and costs it 233
    to 255 us, and the board job (PBS 4406857) agrees, 235.7 to 258.7 and mxfp8's 817 to 842, while the bfloat16 GELU
    goes from 136.2 to 132.6: the rule needs a measured guard there. Its floor cells came out 2 to 3% slower in the
    first board job (each run's geometric mean against each cell's best: 1.043 and 1.046 against 1.024 and 1.012) and
    2 to 3% faster in the second (1.019 and 1.023 against 1.056 and 1.036), the same order in both, and on gold
    `profile_call` finds no change at those cells in host or device time, one kernel a call either way
    (`register-bound-floor/ab-floor-gold.log`): the floor does not move, and processes on one node spread by about 3%.
    `conv-widened` with direct products
    only (PBS 4406347) fails as before: L1_058 at float16 and batch 1 is again 0.0316 off, one float16 step near 32,
    so the transform algorithms were not the cause, and after L1_058's batch of 1,000 was cut in its first call
    every later row ran out of memory or failed cuDNN's algorithm choice (27 failed rows against side a's none). It
    leaves the stack; its good side stays on record (L1_057 at batch 1 from 3,687 to 1,222 us, its batch of 10 from a
    timeout to 10.5 ms). The Grace CPU board (PBS 4407705, one round, sides c b a) finds `cpu-launch` 10 to 40 times
    faster than `launch-floor` in all seven folders below a million values (the vector add at one value from 117.5
    to 7.2 us and at 100,000 from 722 to 17.7, the reduction at 100 from 113 to 5.4), and 11 rows that overran the
    check's 1 s series now finish, the histogram at every size among them. `equal-extents` on top takes another 15%
    by the geometric mean over 45 cells and up to 45% at small sizes (the vector add at one value 7.2 to 4.0), but the
    histogram at 10 goes from 309 to 424 us and cos at 10,000 from 39.8 to 46.9 in round 2, while round 1 has the
    opposite (324 against 333 and 33.7 against 35.7), the spread between processes on a shared node; `item-bounds`,
    which replaced it, waits for PBS 4407698 (sides a b c). krn's histogram costs 300 to 570 us on Grace at every
    size, one value included. GELU's two largest rows overran the 1 s series on every side.
  - Read on December 6 from the GH200 checks of December 6 (`evidence/bench/checks-1206/`). `stage-pad` takes GM_07's
    kernel at 10,000 squared from 435 to 232 us in float32 and from 430 to 156 in bfloat16 (the rows 447 to 245 and
    443 to 169), softmax and cumsum unchanged: it lands. `elements-unroll` on top costs the transpose 15 and 23%,
    since LLVM's whole unroll leaves each element's bounds check a branch with a reconvergence barrier and ptxas gives
    the kernel 126 registers for a live peak of 86 ([anatomy, index width](anatomy.md#anatomy-index-width)).
    `tile-reads` takes the layer norm from 600 to 245 us in float32 and from 490 to 269 in bfloat16 and softmax from
    305 to 291 and 231 to 211, but the log softmax from 276 to 322 and from 250 to 393: its held line takes the kernel
    from 32 registers to 72, one block of 512 a multiprocessor ([anatomy, softmax](anatomy.md#anatomy-softmax)).
    `floor-steps` times each step of a warm held call on Grace: 5.2 to 5.8 us a call, of which the driver's launch is
    1.9 to 2.2, the pinned launch's own bookkeeping 0.8 to 1.0, `_match` 0.73 to 0.84, `_current` 0.44,
    `replay.operands` 0.41 to 0.53 and `keep_launch` 0.42, the same at one element and at 1,000.
  - `held-registers`, tool 12 and two A/B checks (December 6, after `filled`; `il/passes/tiles.py`, `il/size.py`;
    `anatomy/sass_pressure.py`; `tests/hardware/occupancy/register_cap.py`). `held-registers` holds at most 16 values a
    thread of a tile several loops read, which brings the log softmax to 47 and 63 registers on gold but has the
    log softmax read its row three times and the layer norm four, as before `tile-reads`. Tool 12 runs a liveness pass
    over any kept SASS and names the writes that hold the registers at the peak: the log softmax's 74 are its line's
    20 loads plus what ptxas keeps beside them (15 exponent arguments, 10 masked copies, 9 positions, 5 saved masks).
    Its census of the GH200 anatomy folders finds 38 kernels in every language whose registers cost blocks their live
    peak would not, and ptxas, compiling krn's PTX again, fills any `minctasm` ceiling it is given, so the rule for
    cause 10's register cap is the blocks the live peak allows ([anatomy, registers past the live
    peak](anatomy.md#anatomy-registers)). `krn-check-gh200-held-registers`, `krn-check-gh200-unroll-ab` (the stack
    with and without `elements-unroll` over ten folders) and `krn-check-gh200-register-cap` (a fixed cap from none to
    40 over the transpose, GELU and the three line functions) decide what lands.
  - Read on December 6 from the second GH200 checks of December 6 (`evidence/bench/checks-1206/`). The register cap
    (PBS 4405533) suits no kernel at one count: 40 registers, three blocks of 512 a multiprocessor, take softmax from
    288 to 248 us in float32 and from 213 to 169 in bfloat16, the log softmax from 326 to 234 and from 395 to 220 and
    the bfloat16 layer norm from 266 to 234, but cost the float32 layer norm 241 to 260 (it spills) and the float32
    transpose 232 to 258; 64 already takes the log softmax to 233 and 253, and a cap gains GELU at most 2% in float32
    and 5% in bfloat16
    ([anatomy, registers](anatomy.md#anatomy-registers)). `held-registers` (PBS 4405130) loses to the cap: the log
    softmax goes from 393 to 255 us in bfloat16 and 391 to 249 in float16 but from 325 to 330 in float32, and the
    layer norm from 242 to 383 in float32 and 264 to 290 in bfloat16, since its rows are read again; it leaves the
    stack. The whole-unroll A/B (PBS 4405370, the stack with and without `elements-unroll` over ten folders, best of
    two a side) reverses `stage-pad`'s reading: with it GM_07 at 10,000 squared goes from 276 to 246 us in float32 and
    from 156 to 142 in bfloat16 and L1_047 at 1,000 cubed from 3,722 to 2,786 and from 4,967 to 3,821, while the
    other 28 rows move by less than 2.5%; it stays. `conv-widened` (PBS 4405001) passes its integration file on the
    card but met two faults in the folders: L1_058 at float16 and batch 1 came back 0.0316 off, since cuDNN chose a
    transform algorithm for the float32 plan whose transformed values TF32 rounds, and once L1_058's batch of 1,000
    timed out in its first call every later row ran out of memory, 70.9 GB held by the abandoned call's float32 copies
    and workspace. The widened plan now keeps cuDNN's direct products and declines when its copies would hold more
    than an eighth of the device's memory; `krn-check-gh200-conv-direct` times the fixed diff.
  - `register-bound` (December 6, after `ptx-terminator`; `_internals/cuda/core_compiler.py`, `native_compiler.py`,
    `native_device.py`, `core_device.py`, `cuda_core_stack.py`, `header_link.py`, the new `multiprocessor.py`,
    `backends/_cuda_python.py`, `lang/nv/__init__.py` and the `cuda.core` stub). Cause 10's register rule as a build
    step: link with nvJitLink's verbose report (each function's registers, stack, static shared and local bytes),
    count the blocks a multiprocessor holds from the driver's limits, and relink with `.minnctapersm` one block higher
    while each relink holds one more without growing its stack or local bytes. ptxas ignores `--maxrregcount` beside
    `.maxntid` and fills whatever budget the bounds leave, which is why a fixed cap could not do this. The first draft
    read spills from local bytes, where nvJitLink's report counts them as stack, and took nearly every kernel on gold
    to 40 registers and the log softmax and layer norm 1.6 to 3 times slower; the build now counts both. On gold the
    final build picks 64 registers for the log softmax, 40 and 48 for GELU (from 80) and 40 for the bfloat16
    transpose, and leaves softmax and the layer norm; gold's times stay inside its noise but for the bfloat16 log
    softmax (6% faster) and GELU (2.5% slower). The integration files the build reaches pass on gold, and pyrefly, ty
    and the rules gate are clean (the gate only loses findings). Offline with GH200's limits it gives softmax three
    blocks and leaves the layer norm, whose third block spills ([anatomy,
    registers](anatomy.md#anatomy-registers)). `krn-check-gh200-register-bound` runs those integration files on the
    card and the cap check uncapped on both sides, and two board jobs time the softmax, log softmax, layer norm, GELU
    and transpose folders at every decade. `tests/hardware/register-bound.diff` applies on top of `ptx-terminator`.
    Its stopping point came from a sweep (`tests/hardware/occupancy/blocks_sweep.py`, PBS 4411270, December 6): each
    of the five kernels was within 2% of its best unspilled time by the blocks of half a multiprocessor's threads,
    and the float32 transpose lost 233 to 254 us past them, where register-bound sent it. `register-half.diff` stops
    the relink there (`Multiprocessor.half`), and `krn-check-1206-register-half` (PBS 4412037) checks it. Small
    spills of 8 to 40 bytes made the bfloat16 kernels 6 to 25% faster, where 72 to 112 cost float32 up to 1.7
    times, so a spill rule by size is the next measured guard.
  - Read on December 6 from the GH200 checks of December 5 (`evidence/bench/checks-1205/`, compared by
    `side_ab.py` there): `serial-scan` takes L1_089's 10,000 squared from 891 to 331 us, where Helion's took 214 in the
    anatomy capture, and leaves the four `L1_scan` examples (708 to 1,002 us) and GM_02 alone, since their versions call
    the library's scans, not the folder's kernel. Those five sit at 47 to 58 us at every size up to 1,000, against L1_089's
    12 to 19: the library contest's second route, which GM_02's profile already showed (order item 1). In
    `L1_matmul`, `default-replay` and `planned-contest` take the sizes up to 100 from 57 to 106 us down to 12 to 47,
    and L1_006 at 1,000 in float32 from a timeout to 20.7 ms. Both sides fail L1_004's half types at 10⁴ (and float16
    at 10⁵), the cuBLASLt item below, and L1_010's float32 at 1,000 overruns the check's 3 s run budget, not the
    board's.
  - `krn-check-gh200-c4`, read on December 6 (`checks-1205/c4/`, two rounds a side in turn on one node, best of
    two): `c4-flip` takes C4 from 26 to 1,716 us down to 10 to 295 in float32, 0.17 to 0.44 of the cluster exchange at
    every decade, and bfloat16 alike. Against board 9's GH200 leaders it holds all seven float32 cells: 0.43 to 0.46 of
    Triton up to 1,000 blocks, 0.59 of Torch at 10,000, and 0.72 and 0.95 of torch.compile at 100,000 and 10⁶ (57.4
    and 308.9 us). The other languages have no bfloat16 C4 row on the board. The exchange stays at 1.4 to 5.6 times
    the leader. The check's two probes (`--keep` SASS) failed: the krn environment on Miyabi has no `nvdisasm`
    ([bugs](../../docs/leaderboard-bugs.md)). Landing the flip is still the owner's call: the folder is named for
    distributed shared memory, and the flip leaves it, as the competitors' versions do.
  - After the chain (December 6), by the SASS census of 240 GH200 kernels
    ([anatomy, census](anatomy.md#anatomy-census)): in 9 of 13 float32 cells krn's hot loops move 4 bytes a thread
    where the leader moves 16, with 22 to 51 address instructions an element against 1 to 12, so pointer facts and a
    tile's distribution (abstractions 1 and 2) come first, then the induction pointer and the unmasked rounds
    (abstraction 5; `staged-valid` already drops the byte masks GM_07 and cumsum stage through shared memory), then
    the uniform reciprocal (abstraction 3, the 8 `FCHK`/`CALL` of softmax's and layer norm's writes). Abstraction 2
    is one field: the vector store and the fold's runs already give a lane `V` consecutive elements, so a register
    tile filled in that order joins them, which `register-run` does for one-row tiles
    ([anatomy, staged masks](anatomy.md#anatomy-staged-masks)). A new GH200
    capture with the fixed anatomy plugin follows the chain, so the census reads the code the chain produces.
- [ ] Competitor versions at float16 and bfloat16: in `L1_023`, `L1_026`, `L1_040`, `L1_047`, `L1_088` and `L1_089`
  the CUDA, CuPy, CuTe, cuTile, JAX, Numba, Pallas, TileLang and Warp versions declare no half type, nor CuPy's, JAX's
  and NumPy's in `E_functions`, nor Torch's, torch.compile's and Triton's in the C, G2, GM, M2, M3 and N folders
  (board 9, "no float16 implementation declared"), so krn's half cells there race Torch alone or nobody. Each is a
  named refusal, not a failure. The languages are listed in the folder's `common.toml` (`[types] languages`), which
  is in every version's key there, so each version written generically (JAX's softmax is) joins the list between
  replicates, after a check at each type.
  - Ready in a copy on December 5 (`between-replicates.diff`; the six folders alone in `tests/hardware/half-types.diff`).
    Its GH200 slice check, `checks-1205-half.toml` (PBS 4396117), ended three minutes in when L1_040's autotuned Helion
    stayed in native code past its bound (kbench's exit 75); `checks-1205-half2.toml` replaces it on whole nodes,
    queued. Checked on gold at each type, small size: the pairs that
    pass join, as `languages` (both types) or `by_language` (one). They are CUDA at float16 in all six; CuPy and JAX
    at both in `L1_026`, `L1_047` and `L1_088`; cuTile at float16 in `L1_088`; and Torch, Triton and Helion with
    their autotuned forms at both in `L1_047` and `L1_088`, which listed only krn before. Those two folders needed
    fixes to the versions: `torch.as_tensor` takes no ml_dtypes bfloat16 (now `kbench.tensors.hold` and
    `to_numpy`), and Triton's `tl.exp` takes no half type (the GELU loads in float32 and stores in its own type).
    Helion's autotuned form passes at float16 and overruns the 10 s first call at bfloat16 on gold, as it does at
    float32 there with the card 96% busy with other users' work; the GH200 check settles it. The rest
    are float32 code with named causes, so they stay out:
    CuTe (`cannot include dtype 'E' in a buffer`), cuTile (`cannot implicitly cast float32 to float16`), Pallas
    (`Invalid dtype for swap`), TileLang (`input dtype mismatch, expected float32`), Warp, Numba (`NotImplementedError:
    float16`, no bfloat16 array type), CUDA at bfloat16 (its kernels take `__half` only), and CuPy and JAX in the
    softmax, layer norm and cumulative sum, which compute in the half type and miss the check (5.3e-7 against an
    absolute tolerance of 6e-8).
  - The other folders, in the same patch (December 5, afternoon): C2, C3, C4, M2 and M3 list Torch, Triton, Helion and
    MLX at both half types, G2, GM_01, GM_04 to GM_07, N4 and N5 add NumPy and MLX, GM_02 and N3 the same but MLX,
    and `E_functions` gives CuPy, JAX, NumPy and MLX both types. The versions needed fixes, each in
    `docs/leaderboard-bugs.md`: bfloat16 through `hold` and `to_numpy` in the GM Torch versions; float32 accumulation
    in GM_02's and GM_06's Torch, Triton and Helion forms; float32 arithmetic for Triton's `tl.rsqrt` and
    `libdevice.sin`, which take no half type; a byte comparison in N3; G2's chain in float32, as krn's; and JAX's
    special functions promoted to float32. Gold passed 408 half cells of the 16 folders (Torch, torch.compile,
    Triton, Helion, NumPy, CuPy, JAX), no failures. GH200 passed the same 408 on December 5 (PBS 4396810,
    `evidence/bench/checks-1205/half-types2/folders/`, no failure or error; JAX's two Bessel functions skip by name),
    so these folders join at the next replicate. Its second job passed 76 of the six L1 folders' 77 half cells (PBS
    4396996, `evidence/bench/checks-1205/half-types2/l1/`): torch.compile's float16 softmax, the session's first
    compiled cell, overran the 10 s first call while Inductor started, which a board part's fill session absorbs, so
    the L1 folders join as well.
- [ ] krn's 3D transposed convolutions on the Grace CPU take 2 s a warm call at batch 1 and 19 to 23 s at batch 10
  (board 9: `L1_068` and `L1_070`, in float32, float16, bfloat16 and MXFP8), so those CPU cells pass their check and
  then end `timeout` past the 180 s run, and an `L1_070` MXFP8 call at batch 100 stuck in native code ended krn-110's
  continuation (exit 75, job 4395073). Each continuation spends 180 s a cell, so the folder's krn part needs several.
  The GPU is not the cause: board 9's GH200 rows of `L1_068` pass at 5.5, 12 and 71 ms a call in float32 at batch 1,
  10 and 100 (0.66, 3.5 and 32 ms in bfloat16), and `tests/hardware/conv_transpose3d_routes.py` (job 4396019) times
  `Conv(transposed=True)` at batch 1 at 6 ms for `L1_068` and 4 ms for `L1_070` once warm, after a first call of 1 to
  3 s. The rows' records name the CPU (`ran_on = "cpu"`, `machine = "neoverse_v2"`), whose error reads "projected
  from a warm call of 19 s". The cost belongs with the Grace CPU throughput item above; profile one CPU call there.
- [ ] A cell that cannot fit the job's memory ends its session: kbench's capacity estimate counts the bytes a run
  moves against 0.4 of the device's or the job's memory, so on a whole GH200 a 40 GB reduction passed and PBS killed
  the session past its 100 GiB cgroup (board 9, krn-121, krn-122, krn-132). The HBM is not charged to the cgroup
  (job 4394942); the host copies are. `krn.tensor` copies a host array before the backend copies it again (a 2 GiB
  array raised the M4 Pro's peak by 1.75 times its size on the CPU and 2.0 times on the GPU), so
  `_from_host` copies only when the type or layout must change, and the CUDA upload keeps its snapshot only where the
  source is pinned memory, which the device reads after the call returns. kbench counts the reference's float64
  working set, and `L1_matmul`'s reference works one panel of k at a time instead of widening all of `b`. krn, harness
  and folder changes, between replicates; replicate 1's continuations lower `MB_JOB_MEMORY_BYTES` instead
  (`tests/hardware/board9-gh200-v2-memory.toml`).
  - The reference's working set differs by folder: a float64 copy of every input would refuse `L1_086`'s 34 GB float32
    cell, which ran within the cgroup, while `L1_004`'s whole widening needs 80 GB beside its 40 GB input. Proposed:
    kbench measures the reference's peak once a folder at a size of about a megabyte of input, where fixed costs
    no longer dominate (`tracemalloc` follows NumPy's allocations), as bytes a byte of input, and admits a cell where the draw times one plus that ratio fits the host
    budget. Not written yet.
  - Ready in a copy on December 5: `_from_host` passes `np.asarray(array, dtype, order="C")`, and the CUDA upload asks
    the driver whether the source is page-locked (`cuPointerGetAttribute`, `CoreDevice.page_locked`) and copies it
    first only then. An upload now adds 1.00 times the input to the host peak, against 1.86 (M4 Pro CPU), 2.00 (M4
    Pro GPU) and 2.00 (GB10) before. On the GB10 pageable NumPy memory reads as not page-locked and krn's pinned memory
    as page-locked; pageable, pinned, strided and converted sources overwritten right after `krn.tensor` returns leave
    all 8 tensors intact; and the upload, copy, DLPack, aliasing and allocation tests pass on the M4 Pro (79) and the
    GB10 (42). The panel reference matches one float64 matmul within 1e-15 for a vector, a matrix, a batched and a
    triangular `b`.
  - Ready in a copy on December 5, found beside it: `NativeStream.download` had no caller, and `CoreStream.download`
    allocated page-locked host memory that nothing freed (its docstring's `free_host` exists nowhere), keeping the
    `_sizes`, `_spare` and `_lock` fields alive for it alone. All four are gone; the GB10's integration set passes.
