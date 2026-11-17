## [~] Examples {#examples-m-language}

### [x] Row statistics {#example-1-2}
Depends: #num-zero #acc-defaults #example-case-contract
Refs: 7, 8, 9, 253

Implement sum and mean with explicit accumulator dtype and Python empty-mean error semantics.

**Cases.** ragged rows, cancellation, overflow bounds, empty extent preflight, dynamic empty-row error attribution where admitted.

- Input: rows=\[\[1,2,3],\[4,5,6]].
- Expected: sum=\[6,15], mean=\[2,5]; an empty mean raises ZeroDivisionError at the specified preflight/completion boundary.

**Guide.** Publish a self-contained planned guide at [guides/contracts/#example-2](https://krn.dev/guides/contracts/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

### [x] Math accuracy {#example-1-3}
Depends: #math-fast #math-oracles #example-case-contract
Refs: 7, 8, 9, 253

Compare krn.math and krn.fast.math for reciprocal, square root and exponential under documented per-operation error contracts.

**Cases.** normal/subnormal values, signed zero, infinities, NaNs and domain errors; report admitted target/type sets.

- Input: sqrt inputs \[0,1,4,9]; exp input 0.
- Expected: sqrt=\[0,1,2,3], exp(0)=1; report fast-path errors separately on non-exact and subnormal inputs.

**Guide.** Publish a self-contained planned guide at [guides/contracts/#example-3](https://krn.dev/guides/contracts/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

### [x] Reproducible sum {#example-1-4}
Depends: #num-config-portable #example-case-contract
Refs: 7, 8, 9, 253

Run one cancellation-heavy reduction under native and repeatable requirements and explain refusals, including the refusal of a portable requirement until the canonical tree exists. The admitted portable run is #example-portable-sum in M4 (split by the manager on 2026-11-06).

**Cases.** repeat fixed target/configuration; change launch geometry and record guarantee scope; shape invariance only if explicitly implemented.

**Guide.** Publish a self-contained planned guide at [guides/contracts/#example-4](https://krn.dev/guides/contracts/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 215_numerics_request_reproducible_sums.py:83-84 (native sum within the (n-1) 2**-24 bound on every row, asserted); 215:92-97 (REPEATABLE: three runs equal bit for bit, asserted at 97); 215:110-132 (tiling invariance and three portable requests refused before launch, the named fragments asserted and the output left zero at 69); 452_threads_portable_sum_is_bitwise_across_widths.py:73-77 (portable sum refused by name on apple_m4) and :78-81 (on neon, the portable sum at 32, 64 and 128 threads has the same bits and equals the canonical tree, asserted). Not shown by an example: Stale text: 215's docstring (lines 8-10) says no target has a canonical order and every portable set is refused. 452 admits portable on neon, so 215's wording is out of date for CPU. The item's "refusal of portable until the canonical tree exists" is superseded by 452. Observation: 215 on apple_m4 prints native sum=0.0 (error 14, bound 178.8); it passes the bound but shows the Apple flush.
