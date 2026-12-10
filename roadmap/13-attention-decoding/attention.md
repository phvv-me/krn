## [~] Attention kernels {#attention}
Gate: Forward prefill and decode are inference requirements; backward remains separate training work.

### [x] Initial attention {#done-attention}

### [~] Dense prefill {#perf-attention}
Depends: #num-softmax-nonfinite #reduce-native #serve-version-seal #serve-attention-semantics #serve-numerical-receipts

The [Attention leaderboard](../../evidence/bench/leaderboard/operations/attention.md) has three forward workloads.
KernelBench level 1 task 97 keeps its original dense SDPA contract. Two krn cases exercise FlashAttention
prefill and Flash Decoding. Prefill grows both sequence lengths. Decoding grows a read-only contiguous KV
cache under one query. Both start with batch 1, two heads, width 64, full visibility and zero dropout.

The single-part decoder never writes partition statistics. Its small scratch buffer exposed a
launch-validation regression for multiple heads. With the correction, all four eligible formats
matched the independent oracle at seven cache lengths from one to one million keys.
The M4 Pro CPU and GPU passed 56 cells, the GB10 CPU passed 28 and the RTX A5000 passed 28.
The timing protocol flagged drift in 20, 16 and 6 measurements respectively.
All seven sizes, up to 15,625 partitions for a million keys, also have SM90a launch and binary checks.
The full 120 GB GH200 and a Hopper `2g.24gb` MIG slice each passed all 28 decoding cells.
[Whole Hopper](../../evidence/bench/leaderboard/resident-projection/whole-4386079/31/) ·
[Hopper MIG](../../evidence/bench/leaderboard/gh200/r1/31-of-32/mig/)
[Flash Decoding](../../evidence/bench/leaderboard/examples/flash_attention/flash_decode.md) · [Hardware results and original regression](../../evidence/bench/leaderboard/matrix-item-bounds/checks.log) · [SM90a binaries](../../evidence/bench/leaderboard/matrix-item-bounds/decoder-sm90.log)


`krn.lib.attention(q, k, v)` consumes four-dimensional tensors in batch, head, sequence, width order.
Prefill streams keys and updates the running maximum, softmax mass and weighted value in float32.
It uses independent query rows on Arm CPUs and for up to 128 total query rows on the M4 GPU.
Larger M4 launches and Hopper use 16 × 16 score tiles. Total rows count batch × heads × queries.
Prefill reuses matmul's scheduler to place independent head, query and value tiles on the device's
widest grid axis. Both a 65,536-head input and a 1,048,561-query input matched the single-key
oracle on the M4 GPU. The FP16 and BF16 two-stage builds retained asynchronous operand copies
and tensor-core products on SM90a. [Regression and disassembly](../../evidence/bench/leaderboard/attention-grid/)
Decoding assigns independent work items to 64-key partitions. A partition retains its maximum
score, softmax mass relative to that maximum, and unnormalized weighted values. The merge rescales the
masses and values to a shared maximum before normalizing the final output.
The benchmark admits FP16, BF16 and FP32. MXFP8 includes timed unpacking into FP32. The earlier
MXFP4, NVFP4 and MXFP6 measurements used software decoding and are excluded from current coverage. The independent oracle uses float64 and samples output queries at high work while
retaining every key of each sampled query.

Before the native-precision rule, Flash prefill and single-query decoding passed at sequence lengths 1, 10 and 100 in all
seven formats on M4 CPU, Metal, Grace and whole Hopper. Length 100 exercises the
two-part decoding merge. Additional integration runs cover different Q/K and V widths
and a dominant key in the last singleton partition. The original KernelBench SDPA case uses
the same function with its own shapes and float64 oracle. It passed all seven formats at
the small preset and at sequence length 1 on both M4 targets. The upstream comparisons
still need provider receipts before their timings can be ranked.
[Whole-Hopper and Grace receipts](../../evidence/bench/leaderboard/gh-reductions/) · [Earlier native-format Hopper measurements](../../evidence/bench/leaderboard/hopper-verified/)

The tiled Hopper builds have tensor-core products and an optional second operand stage.
Measure them at larger head counts and longer contexts, compare with independent query rows
and collect first-call and steady-state costs on whole Hopper and MIG.

Guan et al. compare B200 non-causal forward, causal forward and non-causal backward in Figure 9.
Table 6 gives each family five equal Q and KV lengths from 1,024 through 16,384, batch 4, 48 heads
and width 128. The prefill manifest exposes the five non-causal shapes as `tlx_afn1` through
`tlx_afn5`. Each is a size of the same prefill case. For example, from the workspace run
`mb run --env krn pytest krn/krn.py/tests/bench/flash_attention/_krn.py --bench-problem=flash_prefill --bench-size=tlx_afn1 -m float16`.
Use the paper's producer/consumer warp-group schedule as an experiment on Hopper. Measure the overlap
of tile transfers with QK and PV matrix products and check whether online softmax stalls either.
The paper's H100 comparison in Figure 14 measures GEMM. The one-query decode case needs independent
timings as KV length grows. [TLX paper, Figures 9 and 14 and Table 6](https://arxiv.org/pdf/2605.10905)

Meta's engineering account explains how separate warp groups overlap transfers and tensor-core work.
The Hopper tutorial gives us a source-level comparator for the width-128 prefill presets. Qualify it
in an isolated TLX environment and validate mask and tile-tail behavior before measuring it. The
target schedule, example and required compiler checks are in the [device pipeline study](../07-async/device-pipelines.md).
[Meta engineering](https://engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/) · [Hopper tutorial](https://github.com/facebookexperimental/triton/blob/0342f4e7c35b31882daf689048377e2baa855698/third_party/tlx/tutorials/hopper_fa_ws_pipelined_pingpong.py)

Active upstream comparisons start at FA2. The descriptive FA1 study remains a reference for online softmax.
Passing the attention folder to pytest screens the declared candidates for the local target and format.
On the M4 these are eager and compiled PyTorch SDPA plus MLX on the GPU. Explicit version files remain available.
On a host with several NVIDIA GPUs, pytest collects each eligible CUDA reference on each selected
GPU and keeps its ordinal active through timing. FA3 checks the selected card for Hopper capability.
This also applies when the scheduler exposes MIG partitions as CUDA devices.

On Miyabi, the 1,024-key, two-head, width-64 prefill and decoding checks passed in both
FP16 and BF16 for KRN, PyTorch SDPA, FlexAttention and Triton. Each KRN run used the
`krn` environment and each PyTorch-based reference used `bench`. The BF16 SDPA and
FlexAttention adapters include promotion to FP32 and rounding back to BF16 in the
timed operation. The Triton version uses two BF16 value products to retain the
rounded softmax weights' residual. Upstream FA3 on a Hopper `1g.24gb` slice passed both
FP16 cases at the same shape. Its native BF16 prefill and decoding both exceeded the
shared tolerance with the default split counts. The forward-only build kept the upstream
SM90 kernels for width 64, including split-KV and grouped-query packing. On `2g.24gb`,
upstream FA2 passed the same two FP16 cases and missed both native BF16 checks. At
that placement, all six FA3 split-count settings (automatic, 1, 2, 4, 8 and 16)
missed the BF16 tolerance in both cases.
[KRN on Hopper MIG](../../evidence/bench/leaderboard/resident-projection/gh200-krn-reference/) ·
[Reference receipts](../../evidence/bench/leaderboard/resident-projection/gh200-reference-precision/) ·
[FA3 qualification](../../evidence/bench/leaderboard/attention-flash_attn3/nvidia-gh200-120gb-mig-1g-24gb-20261204T053324Z-0dd189fe.json) ·
[FA2 qualification](../../evidence/bench/leaderboard/attention-flash_attn2/nvidia-gh200-120gb-mig-2g-24gb-20261204T055807Z-0e9c57ee.json) ·
[FA3 split counts](../../evidence/bench/leaderboard/resident-projection/fa3-splits-results/checks.json)

On a single Hopper `2g.24gb` allocation, all 56 FP16 observations passed across
KRN, upstream FA2 and FA3, eager and compiled PyTorch SDPA, FlexAttention and Triton.
Each case had two screening rounds and two independent confirmation rounds, with
reversed process order in the second round of each phase. Both cases used 1,024 keys,
two heads and head width 64.

| Case | Selected reference | Reference time | KRN time | Reference speedup over KRN (95% interval) |
|---|---|---:|---:|---:|
| Prefill | Eager PyTorch SDPA | 24.2 µs | 1.694 ms | 70.1× (59.5–83.7) |
| Decoding | Upstream FA2 | 19.3 µs | 86.9 µs | 4.50× (4.20–4.85) |

Screening selected these references in 96.3% and 98.6% of model draws, respectively.
One FA2 and two compiled PyTorch confirmation measurements showed drift. All remained
in the fit. The current KRN prefill computes the same query/key scores once per
16 output columns, four times at this width. Profile score reuse across output
columns on Hopper, then repeat the same held-out comparison. Decoding has a
separate split-KV and merge path. The ranking applies to this shape and partition.
[Matched receipts and run order](../../evidence/bench/leaderboard/resident-projection/hopper-fp16-matched/) ·
[Confirmation fit](../../evidence/bench/leaderboard/resident-projection/hopper-fp16-matched/fit/confirmed.md)

A separate activity trace on `2g.24gb` measured 1.680 ms inside the single
`_prefill` launch. Its 512 blocks each used one warp, 207 registers per thread
and 5,792 bytes of static shared memory. Decoding spent 53.4 µs in `_attend`
and 14.6 µs in `_merge`. The merge launched one block with 254 registers per
thread. These measurements locate the costs on this input. Profiled wall time
includes instrumentation and the leaderboard uses separate unprofiled timings.
[Activity traces](../../evidence/bench/leaderboard/resident-projection/hopper-profile-fp16/)

The shortlist selects a reference for one exact prefill or decoding shape, target and dtype. A separate
campaign measures KRN against that reference. Both phases require at least two independent rounds with matching
input seeds for each participating implementation. The case page names a reference only while every screened
implementation still matches its source fingerprint. Query packing, format conversion, cache reads and any
partition merge that a candidate needs belong to its timed call.

To repeat a selection, give each pytest process a `--bench-session=campaign:environment:replicate:order`
and save its receipt with `--bench-json=directory/`. Use two screening and two fresh confirmation
processes, alternating candidate order. From the workspace, fit those receipts with
`mb run --env default python -m kbench.report best --folders directory --select screen --campaigns holdout --out directory/confirmed.md`,
where `screen` and `holdout` are the two campaign names.

Four fresh M4 Pro processes tested prefill and decode at 10 and 100 keys, batch 1, two heads
and width 64. All 336 measurements passed the independent oracle. The screening runs selected
eager PyTorch SDPA in all twelve CPU cells and eleven GPU cells. MLX won the BF16 GPU prefill
selection at 100 keys with 71% of the screening draws. In confirmation that prefill took
30.2 µs for MLX and 321.8 µs for KRN. FP16 GPU decoding at 100 keys took 7.3 µs for PyTorch
and 180.4 µs for KRN. KRN was slower in all 24 held-out comparisons. The timing protocol flagged
drift in 206 of the 336 measurements. The earlier campaign selected MLX for both FP16 and BF16
GPU prefill at 100 keys. FP16 changed winners on the rerun, so it deserves additional
replication before pinning a provider in the runtime. [Current confirmation](../../evidence/bench/leaderboard/attention-grid/confirmed.md) ·
[Earlier confirmation](../../evidence/bench/leaderboard/attention-selection/confirmed.md)

KernelBench 97 also passed at sequence length one on both M4 placements with FP16, BF16,
FP32 and MXFP8. The MXFP8 adapter includes conversion to FP32 in the timed call. These
eight measurements verify the original case with its own batch, head and width settings.
[KernelBench 97 receipts](../../evidence/bench/leaderboard/attention-grid/kb97.json)

**M4 GPU and Neural Engine.** The FP16 experiment partitions one attention call between the two engines.
During prefill, the GPU runs fused SDPA on the remaining queries while the Neural Engine computes
the leading integer dot for the assigned queries. During single-token decode, the split is over
cache positions. The GPU joins both sets of scores before one softmax and value product. It also
computes the two residual terms in FP32. Both paths read the same live buffers. CPU packing,
reassembly and synchronization are included in the time. This experimental adaptation is opt-in.

The placement of the split matters at model-sized widths. In a batch of 1,024 tokens, a shared
QKV projection followed by fused GPU attention and a GPU output projection took 5.52 and 5.40 ms
at hidden width 2,048, against 7.79 and 7.84 ms for the all-MLX block. At hidden width 4,096 the
same block took 18.85 and 18.19 ms against 26.62 and 26.59 ms. The Neural Engine took 640 token
rows of QKV and MPS took 384. The timer included the handoff. Both runs checked the final output
against a sampled FP64 calculation with the FP16 intermediate boundaries.

At 64–128 tokens the split showed no repeatable advantage across both widths. At 256 tokens
it won all three runs at width 4,096. At 512, 1,024 and 2,048 tokens it beat both measured
GPU controls in every run at both widths. Causal prefill at 1,024 tokens also gained 1.46×
and 1.52× at width 2,048, and 1.42× and 1.44× at width 4,096. The causal and unmasked paths
used the same weights and inputs in each replicate. The measurements cover a warmed batch of
one. Cold setup is measured separately below.

The experiment also varied head width from 32 to 512, held total hidden width at 512 while
changing head count, and held head width at 128 while increasing model width to 4,096.
Fused GPU attention won all 20 timed prefill and decode shapes against every tested score split.
With 32 heads of width 128 at 1,024 tokens, syncing and packing the first eighth took 6.54 ms
in the second run. The synchronous Neural Engine request took 0.49 ms. Fused attention on the
entire GPU input took 3.42 ms. Dense projections contract across the full model width. Within
each head the score product contracts over 128 values. Use a projection-inclusive example for
the cooperative path and keep the existing SDPA example scoped to attention on prepared Q/K/V.
[Shape sweep, timings and accuracy](../../evidence/bench/leaderboard/m4-attention-width/results.md)

The Attention section of the leaderboard now includes `projected_prefill` and
`projected_causal_prefill`. Both take activations and resident weights and return the output
projection. The timer includes device completion and the handoff to fused GPU attention.
The causal case sends the entire V projection to the GPU. The first query reads only V at
that position, making its output sensitive to the Neural Engine's FP16 rounding of V.
Both cases run through `mb run --env bench-metal pytest krn/krn.py/tests/bench/attention_block`.
[Case definitions](../../tests/bench/attention_block/common.toml) ·
[Precision replay](../../evidence/bench/leaderboard/projected-prefill/precision/precision.json)

On the M4 Pro, independent confirmation runs at 1,024 tokens and head width 128 gave the
following end-to-end FP16 speedups over GPU-only MLX. Parentheses give 95% highest density
intervals. At 100 tokens and hidden width 256 the GPU-only route won both cases.
[Held-out comparison and process counts](../../evidence/bench/leaderboard/projected-prefill/fit/confirmed.md)

| Hidden width | Unmasked prefill | Causal prefill |
|---:|---:|---:|
| 2,048 | 1.37× (1.27–1.46) | 1.40× (1.33–1.48) |
| 4,096 | 1.48× (1.38–1.59) | 1.48× (1.36–1.59) |

The current M4 FP16 entry applies the token and width crossover from the shape sweep.
At 512 tokens and width 2,048 or larger it shares the projection. Unmasked prefill also
shares at 256 tokens and width 4,096 or larger. Smaller projections use MPS on the GPU.
The cutoffs between sampled shapes are an inference from the M4 Pro measurements.
Two screening and two independent confirmation processes compared KRN, MLX and PyTorch
at head width 128. All 72 correctness checks passed. The table gives the confirmed
end-to-end speedup at 1,024 tokens over the reference selected for each cell.
[Current held-out fit and drift counts](../../evidence/bench/leaderboard/resident-projection/fit/confirmed.md) ·
[Preceding confirmation](../../evidence/bench/leaderboard/causal-projection/bf16-fit/confirmed.md)

| Hidden width | Unmasked prefill, 95% interval | Causal prefill, 95% interval |
|---:|---|---|
| 2,048 | 1.437× (1.373–1.499), PyTorch | 1.522× (1.491–1.556), MLX |
| 4,096 | 1.486× (1.309–1.687), PyTorch | 1.499× (1.353–1.632), PyTorch |

At the 512-token cutoff and hidden width 2,048, a separate four-process campaign passed
all 24 FP16 checks. The held-out end-to-end speedup was 1.31× over PyTorch for unmasked
prefill (95% interval 1.28–1.35) and 1.17× over MLX for causal prefill (1.01–1.34).
Two of four KRN confirmation timings showed steady-state drift. The fit retains them.
[Cutoff comparison](../../evidence/bench/leaderboard/causal-projection/floor-fit/confirmed.md)

To isolate placement, two further processes ran the same KRN block on the same FP16 inputs
with the entire projection on MPS and with selected rows on the Neural Engine. Each process
checked both outputs and timed 20 pairs in balanced random order, including the handoff,
GPU attention and output projection. At 512 tokens and width 2,048, sharing was 1.26× and
1.34× faster for unmasked prefill, and 1.34× and 1.37× faster for causal prefill. At
256 tokens and width 4,096, unmasked prefill gained 1.17× in both processes. Sharing also
won in both processes for all four tested 1,024-token cases.
[Placement experiment](../../evidence/bench/leaderboard/causal-projection/test_startup.py) ·
[First process](../../evidence/bench/leaderboard/causal-projection/placement-1.json) ·
[Second process](../../evidence/bench/leaderboard/causal-projection/placement-2.json)

The first unmasked block at 1,024 tokens and width 2,048 took 294 and 315 ms from
resident host inputs through a completed result in fresh KRN processes. MLX took 72
and 65 ms. Setup includes weight placement, plan preparation and synchronization.
Process imports and input generation are excluded. On a separate checked replay,
both KRN processes issued one native Neural Engine request per selected split and
zero on the four GPU-only shapes.
[Startup and placement probe](../../evidence/bench/leaderboard/causal-projection/test_startup.py) ·
[KRN process one](../../evidence/bench/leaderboard/causal-projection/startup-krn-1.json) ·
[KRN process two](../../evidence/bench/leaderboard/causal-projection/startup-krn-2.json) ·
[MLX process one](../../evidence/bench/leaderboard/causal-projection/startup-mlx-1.json) ·
[MLX process two](../../evidence/bench/leaderboard/causal-projection/startup-mlx-2.json)

Two further process pairs measured the cumulative cost of preparing the same unmasked block
and running it up to 512 times on the same activations and weights, synchronizing after each
call. At 64 calls GPU-only MLX still finished first in both pairs. At 128 calls the split
finished first in both pairs. At 512 calls KRN took 3.03 and 3.13 seconds against 3.98
and 4.13 seconds for MLX. This brackets the observed crossover between the 64- and 128-call
checkpoints for this shape.
[First KRN run](../../evidence/bench/leaderboard/causal-projection/reuse-krn-1.json) ·
[First MLX run](../../evidence/bench/leaderboard/causal-projection/reuse-mlx-1.json) ·
[Second KRN run](../../evidence/bench/leaderboard/causal-projection/reuse-krn-2.json) ·
[Second MLX run](../../evidence/bench/leaderboard/causal-projection/reuse-mlx-2.json)

A prepared FP16 projection also read changed activations and weights from the same resident
buffers. The M4 test checked the whole result against FP64, including a single tail row on
the GPU, then repeated the check after loading 100 other Neural Engine program shapes.
[Physical replay](../../evidence/bench/leaderboard/resident-projection/m4-integration.log)

With hidden width 2,048 and head width 128, two fresh M4 processes each ran four
causal FP16 requests alternating between 512 and 1,024 tokens with new activations.
Preparing the cooperative projection anew took a total of 337 and 282 ms across
the four requests, including first use. Total request times were 461 and 365 ms.
GPU-only MLX retained its weights and took 121 and 68 ms in total. This comparison
measures the cost a caller pays when it rebuilds the projection for every request.

A second sequence replaced the weights at a fixed 512 tokens. The faster route
changed between processes. All 32 outputs across both experiments agreed on
the four sampled queries with the FP64 reference over every key.
[Experiment](../../evidence/bench/leaderboard/resident-projection/m4-alternating/probe.py) ·
[First process](../../evidence/bench/leaderboard/resident-projection/m4-alternating/run-4101.json) ·
[Second process](../../evidence/bench/leaderboard/resident-projection/m4-alternating/run-4102.json)

The cooperative block now accepts a resident activation tensor via `krn.asarray`.
A caller can prepare one block per sequence length, keep the activation buffer and
load the next request into it after the previous result completes. Two M4 processes
compared that path, rebuilding the cooperative block, and GPU-only MLX with the
same FP16 weights and eight fresh inputs. All 48 outputs passed the sampled FP64
check, including both sides of the causal mask. Across six requests reusing the two
shapes, staging took 7.1 and 2.8 ms with the resident buffers, versus 65.5 and
63.9 ms rebuilding. End-to-end totals were 82 and 50 ms with reuse, 135 and 124 ms
rebuilding, and 79 and 73 ms with MLX. First use depended on which route ran first.
The repeated-request experiment establishes a staging saving. It does not establish
a consistent winner over MLX. It retains two sets of prepared resources, one per length.
[Request sequence](../../evidence/bench/leaderboard/resident-projection/m4-resident-input/probe.py) ·
[First process](../../evidence/bench/leaderboard/resident-projection/m4-resident-input/run-4201.json) ·
[Second process](../../evidence/bench/leaderboard/resident-projection/m4-resident-input/run-4202.json)

The separate warmed-block replay passed 72 output checks over four processes.
At 1,024 tokens and hidden width 2,048, the held-out fit put causal prefill at
1.42× MLX (95% interval 1.17–1.64) and unmasked prefill at 1.26× MLX (1.12–1.40).
PyTorch led both small cases at 100 tokens and hidden width 256. Timing drift
affected five of 12 confirmation measurements for KRN, one of 12 for MLX and
eight of 12 for PyTorch. The short experiments above include staging and changing
inputs. The steady benchmark repeatedly calls the same prepared block.
[Held-out comparisons and drift](../../evidence/bench/leaderboard/resident-projection/m4-resident-input/fit/confirmed.md)

At hidden width 2,048, both cooperative cases completed the leaderboard protocol at 100,
1,000 and 10,000 tokens. At 100,000 tokens both passed the FP64 check on sampled queries
across all keys. Unmasked prefill required an untimed replay after exceeding the 10-second
first-call limit. Causal prefill exceeded the 180-second timing series limit after its
correctness check. One million tokens exceeded the configured memory budget. One and ten
tokens cannot provide both a 32-row Neural Engine prefix and a GPU suffix. Both
examples now run at one, ten and 100 tokens using the FP16 GPU projection.
[Short M4 grid](../../evidence/bench/leaderboard/causal-projection/ane-short.log)
[Grid run](../../evidence/bench/leaderboard/projected-prefill/verified/m4-grid.log) ·
[Timing limits](../../evidence/bench/leaderboard/projected-prefill/verified/m4pro-20261204T014622Z-4f97275b.json) ·
[Unmasked replay](../../evidence/bench/leaderboard/projected-prefill/check-100000-projected_prefill.json)

Instruments traced the actual causal leaderboard entry at 1,024 tokens and hidden width 4,096.
Each of its 36 marked synchronous Neural Engine requests contained one driver-reported prediction
interval. This process's Metal compute overlapped all 36 prediction intervals, for a combined
232.4 ms out of 377.2 ms. The prediction track is device-wide. Matching each interval to a marked
request and checking the process on the Metal track connects the overlap to this workload.
[Overlap measurements](../../evidence/bench/leaderboard/projected-prefill/trace/overlap.json)

Two independent M4 Pro runs checked three splits (⅛, ¼ and ½) against GPU-only MLX on ten shapes.
All 80 candidate and control checks passed the FP64 oracle on sampled queries across every key.
At 4,096 prefill tokens, the fastest split took 4.40 and 4.09 ms against 1.82 and 1.77 ms on
the GPU. At 16,384 decode keys it took 1.72 and 1.50 ms against 0.286 and 0.276 ms. The GPU won
every tested shape, so dispatch keeps the GPU route. For 2,048-token prefill with 256 queries
assigned to the Neural Engine, Instruments saw this process's Metal compute active during 5 of
36 synchronous Neural Engine requests. It exposed 13 prediction intervals in that window.
Measuring time spent simultaneously on silicon still requires per-request Neural Engine timestamps.
[Instruments intervals](../../evidence/bench/leaderboard/attention-selection/neural-engine/split/overlap.json) ·
[Split implementation](../../tests/bench/flash_attention/neural_engine.py) ·
[First run](../../evidence/bench/leaderboard/attention-selection/neural-engine/split/replicate-1.json) ·
[Second run](../../evidence/bench/leaderboard/attention-selection/neural-engine/split/replicate-2.json) ·
[Hardware regressions](../../evidence/bench/leaderboard/attention-selection/neural-engine/split/hardware.log)

**Earlier all-score control.** The original FP16 experiment uses KRN's native matrix product for attention scores.
A single Neural Engine request handles all heads and three terms of each score product. The CPU
scales each head by a power of two and splits its values into an integer part and a remainder.
The integer dot fits exactly in FP16. Metal adds the three terms in FP32, normalizes over the real
keys and multiplies by V. Three padded score matrices per head limit this method for long prefill.
The hardware checks cover the former 10-key precision failure, independent heads, a zero query
and scores larger than FP16 can hold. Run them with
`mb run --env bench-metal pytest --hardware krn/krn.py/tests/integration/test_attention_npu.py`.
[Implementation](../../tests/bench/flash_attention/neural_engine.py) · [M4 hardware checks](../../evidence/bench/leaderboard/attention-selection/neural-engine/compensated-checks.log)

The corrected route and MLX GPU SDPA both passed FP16 prefill and decoding at 10, 100 and 1,024 keys.
In two independent processes with 15 synchronized samples per implementation and shape, the
cooperative route took 3.2–4.1 times the MLX median for prefill and 3.7–6.0 times for decoding.
Packing, score reconstruction and device handoffs were timed. Across 80 additional inputs with
head widths 32–256, the largest error used 67.3% of the oracle's allowed error for that element.
Keep the cooperative implementation experimental. [First timing process](../../evidence/bench/leaderboard/attention-selection/neural-engine-r5.json) ·
[Second timing process](../../evidence/bench/leaderboard/attention-selection/neural-engine-r6.json) ·
[Independent seeds and shapes](../../evidence/bench/leaderboard/attention-selection/neural-engine/compensated-seeds.log)

Earlier FP16 trials explain the choice of arithmetic. The fused whole-engine program and the
two-product graph each passed only the two one-key cases out of twelve. Sending QKᵀ to the Neural
Engine one head per request passed the three decode cases and took 6.3–6.6 times the MLX GPU time.
Batching both heads lowered that ratio to 4.2–5.4 in two fresh runs. Both approaches missed the
prefill tolerance at 10 and 100 keys. [Whole-engine tests](../../evidence/bench/leaderboard/attention-selection/neural-engine/whole-ane.log) ·
[Per-head runs](../../evidence/bench/leaderboard/attention-selection/neural-engine-r1.json) ·
[Batched run one](../../evidence/bench/leaderboard/attention-selection/neural-engine-r3.json) ·
[Batched run two](../../evidence/bench/leaderboard/attention-selection/neural-engine-r4.json)

Apple's Transformer implementation lays out activations as batch × channels × 1 × sequence.
It splits heads within the compiled model and aligns the final axis to 64 bytes. The remaining
persistent-cache experiment would reuse packed keys across tokens and charge cache updates to the decode sequence.
[Apple's design and layout rationale](https://machinelearning.apple.com/research/neural-engine-transformers) ·
[Apple's attention implementation](https://github.com/apple-aiml-research/ml-ane-transformers/blob/main/ane_transformers/reference/multihead_attention.py)

| Comparison | Scope and evidence required |
|---|---|
| PyTorch SDPA | The default dispatcher may select different kernels across targets or shapes. Record the actual backend when attributing performance to a specific algorithm. [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) |
| PyTorch FlexAttention | The benchmark selects the Triton forward or decoding backend and compiles before measurement. [FlexAttention for inference](https://pytorch.org/blog/flexattention-for-inference/) |
| Triton | The upstream fused tutorial implements the FA2 approach. The benchmark uses online query tiles for prefill and partitioned KV plus a stable merge for decode. [Triton tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) |
| Upstream FA2 | Prefill calls the upstream forward entry point. Decode uses `flash_attn_with_kvcache` with preexisting K/V and no new token to append. [FA2 source](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/flash_attn/flash_attn_interface.py) |
| Upstream FA3 | The original Hopper CUDA extension provides forward and KV-cache calls. The build runner records its revision and compiler, then checks FP16 and BF16 on SM90. [Hopper source](https://github.com/Dao-AILab/flash-attention/tree/a135446e42dc6af8c8e9047d55ec7632dc09dfe9/hopper) |
| Apple MLX | Fast SDPA is the native Apple GPU comparison, with evaluation included in each timed call. [MLX fast SDPA](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fast.scaled_dot_product_attention.html) |
| Mojo / MAX | Modular publishes dense, ragged and GPU attention operations. Qualify the installed MAX version, input layout and KV-buffer setup before adding a measured adapter. [Modular attention operators](https://github.com/modular/modular/blob/0308bd254f4598eadadd99201e450360b870f0bd/max/python/max/nn/kernels/attention.py) |
| Julia | The CUDA.jl FlashAttention project demonstrates FP16 prefill in width, sequence, head, batch order. Verify the installed CUDA.jl compatibility and ragged tile support before timing its kernel. [FlashAttention.jl](https://github.com/YichengDWu/FlashAttention.jl) |

Jagged attention is the next distinct case. Reuse working example 670's offset and empty-sequence checks.
Specify the distribution of sequence lengths and compare against independently evaluated documents.
The PyTorch article implements jagged attention with Triton Low-level Extensions on B200. Its reference
workload can inform Hopper tests. Its published timings belong to Blackwell. [PyTorch jagged FlashAttention](https://pytorch.org/blog/optimizing-jagged-flash-attention-with-tlx-the-road-toward-sota-fa4-on-blackwell/)

#### What the language comparison suggests for attention

Kevin ranks CuTe DSL and ThunderKittens first and second after implementing GEMM and attention on NVIDIA.
His most actionable distinction is who writes each line of a kernel. The person choosing the masking and
online softmax should be able to read those operations in order. The person implementing Hopper staging
needs access to thread ownership, layouts and barrier phases. The article reports author experience on
A100 and H100. Use the two KRN attention cases to test these design choices on Hopper and Metal.
[Author’s comparison](https://medium.com/@dungwoong/ranking-every-gpu-programming-language-ive-worked-with-5fa2a798ac1e) · [Full article in the author’s feed](https://medium.com/feed/@dungwoong)

The author describes extensive CuTe DSL experience and limited experience writing Triton. The ranking
gives us design questions about composing kernels. Cross-system performance needs our own measurements.
For example, 65 cached keys exercise a one-key tail in KRN's 64-key decoding split. Compare it with
prefill over the same keys through the normal pytest entry point:

```sh
mb run --env krn pytest krn/krn.py/tests/bench --bench-operation=Attention \
  --bench-set=keys=65 --bench-languages=krn -m float32
```

This runs two different query shapes. Compare implementations *within* each case. Check the tail's
numerical contribution and include its merge launch in decoding latency. The underlying regression
uses 65 equal scores with all the value in the final key, for which the expected mean is exactly one.
The 65-key FP32 decoding case also passed its dense reference on both the M4 CPU and GPU in ordinary
pytest runs. [M4 measurement](../../evidence/bench/leaderboard/apple-attention-merge/m4pro-20261202T204713Z-340cc641.json) · [Case selection](../../evidence/bench/leaderboard/leaderboard-driver-checks/attention-dimensions.log) · [Numeric regression](../../tests/integration/test_attention.py)

A second layout check uses inputs stored as `(batch, sequence, heads, width)` and exposed as BHSD
views. The former batch-head flattening raised `LayoutError` on both M4 targets when the axes could
not be merged. The prefill and split-KV kernels now index batch and head directly. Contiguous
and transposed inputs passed the same float64 oracle at FP16, BF16 and FP32. Dense and strided
Hopper kernels compiled for both cases. Device timings on Hopper remain open.
[Attention layout checks](../../evidence/bench/leaderboard/attention-layout-checks/)

On the current source, the 65-key FP32 pytest replay passed its oracle on both M4 targets for
prefill and decoding. Only the GPU prefill timing passed the drift check. The other three rows
retain their numerical results and timing flags.
[Four M4 cells](../../evidence/bench/leaderboard/apple-attention-layout/m4pro-20261202T213051Z-3daa6875.json)

* Keep the shared online merge in `lib/attention.py` when adding masks and jagged inputs. Test a causal tail, empty splits
  and an all-masked row against an independent dense oracle. Split count and KV traffic remain specific to decode.
* Keep tile layout and staging defaults in the library. Give a kernel author a way to override one K/V
  pipeline and inspect the resulting copy, wait and matrix instructions. Measure a one-stage and a
  two-stage kernel with identical inputs. Extend the existing `kernel.explain(...)` with the storage
  and issuing group for each stage. Compare that plan with emitted instructions and confirm overlap
  on the device timeline. Test the same vocabulary on a strided tile copy before adding it to the
  public API. That example exposes any matrix-specific layout details a copy author would have to learn.
  The [pipelined tile sums](../../tests/bench/M1_async_copy_pipeline/common.toml) already give a control
  outside matrix multiplication. Triton 3.9 compiled the same three-stage FP16 source for SM90 twice
  with 16-byte-aligned pointers. With an unknown row stride the PTX contained eight `ld.global` and
  zero `cp.async` copy instructions. With the additional guarantee that the row stride was divisible
  by 16 elements, it contained three `cp.async` copies and two wait instructions. BF16 showed the same
  switch. Have `explain()` name the alignment and stride facts that selected a route. Check the actual
  attention binary and use a device timeline to measure overlap.
  [Hopper compiler output for all 18 specializations](../../evidence/bench/leaderboard/tile-sum-checks/hopper-alignment.log)
  The inspector now exposes each physical launch of a split kernel in execution order through
  `krn.debug.inspect_kernel(...).phases`. A Hopper regression checks both sides of a grid barrier.
  The December 2 M4 Pro FP16 and BF16 traces show one `_attend` launch for a 10-query, 10-key prefill.
  One query over 100 keys uses an `_attend` launch and a separate `_merge` in both formats.
  The four captures passed their independent output checks. The case page links each dtype to its own
  timeline. Include every launch in the end-to-end latency. [Measurements and trace paths](../../evidence/bench/leaderboard/apple-attention-merge/m4pro-20261202T173338Z-c3d498f1.json)
  On Hopper, test the same online merge with a one-stage and a two-stage K/V schedule. Inspect tile loads,
  matrix instructions and barrier waits, then measure end-to-end latency at a sequence length held out
  from tuning. Overlap within a single launch still needs a device timeline.
  [Metal prefill trace](../../evidence/bench/leaderboard/attention-m4.profiles/prefill.json) · [Metal decode trace](../../evidence/bench/leaderboard/attention-m4.profiles/decode.json)
* Compare the first call, warm latency and tuning time separately. Record shapes, precision, traffic
  and execution target. Test whether the chosen schedule generalizes to a held-out sequence length.
  A compact kernel that times a software conversion measures different work from native arithmetic.
  The comparison table now reports first call, isolated latency and steady time from each receipt.
  In the December 2 FP16 prefill runs at length 10 on the M4 GPU, KRN recorded 53.59 ms on its first call and 71.97 µs
  per warmed call. MLX recorded 64.61 ms and 29.14 µs respectively. Both runs exceeded the timing
  drift limit, and the KRN process had already used this version. Comparing speed requires stable
  replicates. The first call includes execution and any cache loading. A compiler-only measurement needs
  separate instrumentation. [KRN measurement](../../evidence/bench/leaderboard/apple-sweep/m4pro-20261202T123032Z-ee0b24dd.json) · [MLX measurement](../../evidence/bench/leaderboard/attention-mlx/m4pro-20261202T104301Z-74c4dd54.json)
* Use QuACK row softmax as a CUDA baseline for the reduction. Compare complete prefill and decode
  against their respective attention implementations. [QuACK](https://github.com/Dao-AILab/quack)

For the first Hopper scheduling experiment, run one- and two-stage K/V loads with the same input,
precision, tile shape and oracle. Record the time spent choosing a schedule and the warmed time it saves per call.
Their quotient gives the number of calls needed to recover the tuning cost when the warmed saving is positive.
Repeat the chosen schedule on a sequence just past a tile boundary and on the available MIG profile.
For decoding, vary KV partition count independently and include the merge in every timing.

Use a causal window as the first test of how easy attention is to extend. Its author should supply
the query and key position rule once and reuse the existing online update and split merge.
Compare a dense reference with the last tile partially masked, a whole KV partition masked,
and an all-masked query under the documented empty-row convention. Today's dense loop initializes
each partition from its first key. A masked partition can have zero mass. Merging it with a nonempty
partition must return the other partition's state. Merging two empty partitions must preserve an empty
state before evaluating any exponential, since subtracting two negative infinities gives NaN.
A successful change should
leave the Hopper stage schedule usable as written. Conversely, changing tile staging should leave
the mask and oracle usable as written. Run prefill and decode separately through the same leaderboard.
This gives us a concrete way to decide whether a proposed public abstraction pays for itself.

The first check uses the existing tiled matrix product, which isolates what `pipelined(..., stages=2)`
does to the multiply inside attention. FP16 inputs and FP32 accumulation on the M4 GPU and CPU matched
a float64 reference at one and two stages, both at 128 × 256 × 128 and at the uneven 71 × 51 × 39.
At two stages, Metal reported register preloads and a block barrier. The Arm CPU reported that its
product had no operand stage. In NVIDIA's SM90a binary, switching from one to two stages preserved both
matrix instruction sites and introduced eight asynchronous copy instruction sites plus waits. Both
shapes compiled to the same binary at each depth. These are static instruction counts.
[M4 runs and compiler decisions](../../evidence/bench/leaderboard/attention-scheduling/m4-staged-product.log) · [Hopper disassembly counts](../../evidence/bench/leaderboard/attention-scheduling/hopper-staged-product.log)

Tiled prefill computes 16 × 16 score tiles, masks the final partial key tile before the row maximum,
and carries the peak, softmax mass and weighted values forward in FP32. For FP16 and BF16, the
weighted-value product includes the residual from rounding the weights to the input dtype.
Each block owns one tile of the output. Different tiles of value channels currently recompute
the same scores. The output is the only global tensor allocated by the tiled prefill path.
`krn.lib.explain_attention(q, k, v)` reports the kernels in launch order, their matrix operations
and the storage used to share each row's normalization state. [Implementation](../../src/krn/lib/attention.py)

CPU prefill retains independent query rows. On Gold's GB10 Arm CPU at 100 queries, 100 keys,
two heads and width 64, the row kernel took 2.64 ms in FP16 against 17.84 ms for one-stage tiles.
The same ordering held in BF16 and FP32 and for both smaller shapes tested. These are warmed,
synchronized medians from a two-core CPU allocation. The attention oracle also ran on this CPU.
[CPU comparison and checks](../../evidence/bench/leaderboard/attention-scheduling/tiled-prefill-arm.log)

On the M4 Pro GPU, 1,024 queries and keys at width 64 and two heads took 39.05 ms with
independent rows, 5.53 ms with one-stage tiles, and 7.41 ms with two stages in FP16. At
32 queries and keys, two heads favored rows (300 µs versus 491 µs), while 32 heads favored
tiles (444 µs versus 2,747 µs for rows). Dispatch uses the total independent query rows,
including batch and head count. At 128 total rows or fewer the M4 uses independent rows.
The cutoff is a heuristic from paired M4 runs. Head width and dtype can move the crossover.
These are medians of five warmed and synchronized calls with preallocated outputs. The ordinary
leaderboard times the public call, including its output allocation, and records first calls and timing drift.
[M4 shapes, timings and checks](../../evidence/bench/leaderboard/attention-scheduling/tiled-prefill-m4.log) · [Apple pytest receipts](../../evidence/bench/leaderboard/apple-tiled-prefill/)

At 10,000 queries and keys, the public M4 GPU call passed the sampled float64 oracle and the
timing stability check in FP16 (406.6 ms), BF16 (385.6 ms) and FP32 (423.1 ms). Each checked
query attended over all 10,000 keys. These are single-session medians. [10,000-token receipt](../../evidence/bench/leaderboard/apple-tiled-prefill/m4pro-20261203T040211Z-e5fc470e.json)

For the 1,024-token width-64 and width-128 presets, the original serial FP16 and BF16 prefill
binaries had zero matrix instructions. The tiled score, weighted-value and residual products now
account for six static HMMA instruction sites per Hopper entry. FP32 preserves full-width operands.
One stage uses 221 registers per thread and 6,816 bytes of block-shared memory in the dense
low-precision builds. Two stages of the **head-width loop** add eight LDGSTS sites and use 225
registers and 8,864 shared bytes. The compiler retains the batch and head indices when staging
projected matrix tiles. This experiment preloads Q and K. Overlap across consecutive K/V sequence
tiles and faster execution on whole Hopper or a named MIG profile still require device measurements.
[Original binaries](../../evidence/bench/leaderboard/attention-scheduling/hopper-attention-instructions.log) · [Tiled prefill decisions and disassembly](../../evidence/bench/leaderboard/attention-scheduling/tiled-prefill-sm90a.log)

For the next experiment, vary the number of value channels owned by a block while keeping the
score tile fixed. Wider blocks reuse scores across more output channels. Compare register spills,
shared-memory use and synchronized end-to-end time at the same precision. Also inspect the
softmax mass handoff. If a loop value is first read by other lanes only after the loop, publishing
it at loop exit could save barriers inside the key traversal.

For one-query decoding, measure the merge separately and include it in the end-to-end result.
At batch 1, two heads, width 64 and 16 KV partitions, the current merge assigns one work item to each
head. Its SM90a entry uses 255 registers per thread. Giving each output channel a work item reuses the
same merge equation and lowers the count to 72 in FP16 and BF16. It also repeats the partition weights
across channels. Both implementations matched a dense float64 oracle on the M4 CPU and GPU at 65,
1,024 and 1,025 keys in FP16, BF16 and FP32. The last shape has a single key in its final partition
and 65 value channels. Compare both schedules on whole Hopper and MIG before selecting a default.
[Compiler resources and candidate source](../../evidence/bench/leaderboard/attention-scheduling/hopper-attention-instructions.log) · [M4 numerical comparisons](../../evidence/bench/leaderboard/attention-scheduling/merge-width-m4.log)

A candidate that wins the timings must also produce the first call's returned values. The dispatch
regression exercises this for shared output buffers. [Dispatch regression](../../tests/integration/test_general_dispatch.py)

### [ ] Partial attention merge {#serve-partial-attention-merge}
Depends: #attention-state-contract #perf-attention

The internal split-KV merge preserves the mass of a short final partition even when scores share
a large offset. With 65 equal scores of 2²⁸ and values summing to 65, the former log-mass representation
returned 32.5 on both M4 targets. The corrected kernel returns 1 in FP16, BF16 and FP32. All 48
eligible M4 prefill and decode cells at lengths 1, 10 and 100 passed after the change. All eight
decode cells at 1,000 keys also passed, exercising the merge over 16 partitions. The KRN
partition and merge kernels also compile for SM90a in all three floating formats. The locked Triton
3.9.0 interpreter reproduced the exact mean through 513 keys and matched a float64 oracle on
random inputs at 255, 256, 257 and 513 keys. Its FP16, BF16 and FP32 kernels compiled into Hopper
binaries. The physical Miyabi integration run passed 48 KRN checks, including the
short-partition regression, on both the whole-GPU and MIG allocations. The three Triton
tail checks passed on Hopper MIG in the PyTorch environment.
[Whole allocation](../../evidence/bench/leaderboard/resident-projection/whole-4386079/run.log) ·
[MIG KRN tests](../../evidence/bench/leaderboard/resident-projection/miyabi-attention.log) ·
[MIG Triton tests](../../evidence/bench/leaderboard/resident-projection/miyabi-triton.log)
[Device regression](../../evidence/bench/leaderboard/attention-merge-checks/m4-pytest.log) · [Leaderboard measurements](../../evidence/bench/leaderboard/apple-attention-merge/) · [Hopper code generation](../../evidence/bench/leaderboard/attention-merge-checks/sm90a.log)

### [ ] Attention backward {#serve-attention-backward}
Depends: #perf-attention

### [x] Empty rows {#decision-attention-empty .contract}

### [x] Causal shorthand {#decision-attention-causal .contract}

### [x] Natural logs {#decision-attention-log .contract}

### [ ] Callback effects {#attention-callback-effects}
Depends: #callable-effects #attention-modifier-contract

### [ ] Mask planning {#attention-mask-plan}
Depends: #callable-captures #attention-jagged-contract

### [ ] Callback qualification {#attention-callback-backends}
Depends: #backend-admission #attention-callback-effects

### [ ] Flexible attention cases {#attention-callback-cases}
Depends: #attention-empty-default #attention-mask-plan #attention-callback-backends
