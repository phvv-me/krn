# Benchmark contract

Pin problem, variant, shape, layout, type, encoding, device, source,
deps, math and setup. Match I/O, oracle and timing. Reject cached
answers, partial work and impossible rates. Log error and memory.

## Measures

| Question | Definition |
|---|---|
| First use | First synchronized call per case. Log setup, cache reuse and `first_call_cold` (first in file/session). |
| Cold start | Fresh process, empty private caches. Separate import, prep, compilation and first synchronized result. Reject unknown cache state. |
| Hot latency | warm_ns is the median of the last 25 synchronized calls in ≥250 ms of unflushed warmup. |
| Throughput | Target 20 ms (Apple's clock ramp) with 1–16,384 calls. Time 12 batches, one wait per boundary. Finish long calls. Save counts and ns. |
| Primary speed | Median batch ns/call (steady_median_ns). Project calls/10 ms from counts and elapsed time. |
| Isolated latency | Test cache sensitivity after 20 settling calls. Cool and flush before each of 30 timed, synchronized calls. Report p10/50/90. |
| Variance | Record spread, drift, stability, clocks, seeds, inputs, effective samples and replicate ID. Rank independent processes. Pair by campaign and replicate across run positions. |
| Size | Minimize kernel and implementation separately. Score by geometric mean of pinned DeepSeek and Kimi counts. Also log lexical tokens. Shortest requires both tokenizers and a kernel body. |
| Complexity | Python AST, summed across selected source. One per callable, conditional, loop, exception handler, non-default match arm, short-circuit edge, comprehension iterator and filter. Exclude setup. Foreign code unknown pending comparable parsers. |
| Flexibility | Log per-variant source reuse, overrides, hardware specifics, fallbacks and refusals. Count unchanged correct / eligible. |
| Cost | Report setup, peak bytes, transferred bytes, precision, device time and work where measured. Show total time for 1, 10 and 1,000 calls when observed. Label projections. |

Prioritize sustained and warm speed.
Count joint passes, flag missing stability. Separate cold starts, edits,
helper closure, portability and prepared calls. Charge setup.

## Comparison

Freeze [7777](../tests/bench/leaderboard.toml) and canonical cases before scoring.
Include launch-bound sizes. Separate fixed-format conformance. Predeclare and justify
physical and capacity exclusions. Missing, timed out, failed, uncontested and undecided
cases count without wins. Deduplicate and report by device and family.

Balance order across ≥2 processes/version. Match harness, workload and seed per
replicate. Confirm on held-out draws. Wins require BEST's 95% speedup interval
above 1.01. Report NVIDIA cuBLAS parity separately. Match semantics for tokens
and speed. Ties allow token ratios [0.90, 1.11] or complexity within one.
No composite score. Split kernel and library shares.

## The structure axis

The seventh axis is **structure**, as in structured matrices, since zeros are only one kind of it: a symmetric
matrix repeats its numbers and a triangular one has known zeros (owner, December 26). The seven are CSR, COO, ELL, BSR 4, BSR 16,
N:M (2 of 4) and symmetric. BSR 2 and BSR 8 left: over 91 cells of December's campaigns with a rival, BSR 2 names the same winner as BSR 4 in
97% and BSR 8 in 98%.

A folder's `common.toml` names the `structures` it takes, and only those are its cells:

| Folder | Structures |
|---|---|
| `S4_spmm` | all seven. A 2:4 operand keeps two random entries of every four in a row, and a symmetric one is square. The ragged and irregular problems take the five compressed ones |
| `S6_syrk` | the five compressed ones of X, and symmetric for the result of a dense X, of which one half is enough |
| `S5_attn`, `S1_vector_add`, `S2_softmax` | the five compressed ones |

`[calls]` names the structures a language has a real call for and why it has none for the others, whose rows are `unsupported`.
Rounds up to December 26 stored the column as `sparsity`, and [the store](../tests/bench/store.sql) reads both names.

`la.Symmetric` against `torch.addmm` on the full matrix, RTX 4090: no gain up to n=2048, 1.2 to 2.0× at 4096 and 1.4 to 2.4× at 8192,
with half of the memory. In f32 cuBLAS's own `ssyrk` is as fast or faster. A product with a dense matrix is up to 1.7× slower than the full
one. Right against NumPy on eight devices, faster also on the RTX 5080, Thor, R9700 and M4 Pro.

## Train record

1. Name train and campaign. Pin both source hashes, lockfile, device, driver,
   table hash, variants, order, setup and cache state.
2. Test correctness, refusals and changed inputs. Screen 10, 1,000 and 1,000,000
   where shapes permit on all affected devices. Confirm the full ladder.
3. Optimize sustained throughput and hot latency. Log first use.
   Compare memory, error, tokens, complexity and coverage per GPU. Check
   default vs best eligible body, then that body vs rival.
4. Keep unattempted cases. Archive receipts, review each route
   independently and link results before acceptance.

## Time budgets

180 s per family or case including startup, collection and retries.
Bound compile and timing separately. Resume exit 124 with the same
seed and campaign. Shard by case, device or format. No early bonus.

```sh
mb run --env krn krn-leaderboard --family softmax --bench-problem=exp_identity --bench-size=small --bench-languages=krn --problem-seconds=180
mb run --env krn krn-leaderboard --family softmax --shard=1/4 --bench-session=T1-a:krn:1:0 --bench-json=krn/krn.py/evidence/bench/T1-a/ --bench-resume
```

Example 293, positive inputs. Six callback pairs × 7³ =
2,058 cells. Three floats implemented. Keep legacy softmax controls.
Broaden inputs, stabilize normalization, then time serial.
