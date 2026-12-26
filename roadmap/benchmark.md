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
