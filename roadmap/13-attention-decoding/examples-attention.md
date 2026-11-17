## [ ] Examples {#examples-attention}

### [ ] Dense attention {#example-attn-dense}
Depends: #perf-attention #example-case-contract #profile-provider-admission
Refs: 280, 283

Implement a tiny online-softmax reference and compare it with the unfused equation.

**Cases.** Zero Q/K over V=\[2,4,8] yields 14/3 for one query; intermediate empty partitions are identities.

**Guide.** Publish a self-contained planned guide at [guides/attention/#example-1](https://krn.dev/guides/attention/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Causal positions {#example-attn-causal}
Depends: #attention-empty-default #attention-causal-default #example-case-contract #profile-provider-admission
Refs: 314, 311, 315, 316

Compare explicit logical positions with the accepted causal shorthand.

**Cases.** For two zero-logit causal queries and V=\[2,6], outputs are \[2,4]; an all-masked final row raises ZeroDivisionError.

**Guide.** Publish a self-contained planned guide at [guides/attention/#example-2](https://krn.dev/guides/attention/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Flexible scores {#example-attn-callback}
Depends: #attention-callback-cases #example-case-contract #profile-provider-admission
Refs: 384, 385

Compose typed score and mask callbacks with automatic code specialization.

**Cases.** The existing bias/document fixture returns \[5,5,100], and changed mask data cannot reuse a stale sparse plan.

**Guide.** Publish a self-contained planned guide at [guides/attention/#example-3](https://krn.dev/guides/attention/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Partition state {#example-attn-state}
Depends: #serve-partial-attention-merge #example-case-contract #profile-provider-admission
Refs: 283, 280

Merge normalized partial outputs with their natural-log normalizers.

**Cases.** States (2,ln(1)) and (6,ln(2)) merge to (14/3,ln(3)); an unweighted mean of 4 is wrong.

**Guide.** Publish a self-contained planned guide at [guides/attention/#example-4](https://krn.dev/guides/attention/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Attention gradients {#example-attn-gradient}
Depends: #serve-attention-backward #example-case-contract #profile-provider-admission
Refs: 280, 311

Qualify one explicitly supported backward configuration against the same forward equation.

**Cases.** Compare a tiny non-tied dense case with an independent derivative reference and reject unsupported captured gradients.

**Guide.** Publish a self-contained planned guide at [guides/attention/#example-5](https://krn.dev/guides/attention/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.

### [ ] Paged attention {#example-11-1}
Depends: #serve-paged-attention #example-case-contract #bench-qualified-envelope
Refs: 183, 180, 186, 57, 241, 56, 9, 253, 35, 191, 190, 194

Run attention over variable sequence lengths and paged KV storage.

**Build.** Run attention over variable sequence lengths and paged KV storage. Define layouts, mask conventions, all-masked row semantics, cache page layout and ownership, KV precision, prefill/decode and numerical reference before tuning.

**Cases.** Compare dense reference outputs and check masks, tails, cache boundaries and numerical policy.

- Input: Two tokens with zero Q/K and V rows \[2,4] and \[6,8], represented in both contiguous and permuted two-page KV storage.
- Expected: Unmasked output rows \[4,6]; causal rows \[2,4] then \[4,6]; page permutation leaves values unchanged. An all-masked row follows the accepted contract explicitly.
- Retain: Tensor values plus layout/page descriptor and numerical receipt; a separate ragged-length fixture exercises page boundaries.

**Guide.** Publish a self-contained planned guide at [guides/cached-decoding/#example-1](https://krn.dev/guides/cached-decoding/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Ragged attention {#example-11-3}
Depends: #serve-ragged-prefill #serve-kv-append #example-case-contract #bench-qualified-envelope
Refs: 183, 180, 186, 57, 241, 56, 9, 253, 35, 191, 190, 194

Run independent ragged attention rows with checked offsets, causal positions and output boundaries.

**Cases.** Compare empty, short and long rows with independent dense calls and reject invalid offsets.

**Guide.** Publish a self-contained planned guide at [guides/cached-decoding/#example-2](https://krn.dev/guides/cached-decoding/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Attention state merge {#example-11-4}
Depends: #attention-state-contract #serve-partial-attention-merge #example-case-contract #bench-qualified-envelope
Refs: 56, 57, 9, 253, 35, 191, 190, 194

Compose partial attention states while preserving the declared reduction order and numerical policy.

**Cases.** Compare split and unsplit attention under the admitted tolerance and refuse unsupported stronger invariance.

**Guide.** Publish a self-contained planned guide at [guides/cached-decoding/#example-3](https://krn.dev/guides/cached-decoding/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Buffer lifetime {#example-11-5}
Depends: #serve-shared-page-ownership #serve-plan-lifecycle #example-case-contract #bench-qualified-envelope
Refs: 56, 57, 183, 180, 186, 241, 9, 253, 35, 191, 190, 194

Exercise shared-page and plan ownership with completion events and controlled cancellation.

**Cases.** Keep buffers live until every device use completes and invalidate plans after incompatible rebinding.

**Guide.** Publish a self-contained planned guide at [guides/cached-decoding/#example-4](https://krn.dev/guides/cached-decoding/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Sampling boundary {#example-decode-sampling}
Depends: #head-sampling-boundary #serve-token-selection #example-case-contract #profile-provider-admission
Refs: 284, 314, 457

Compare full-vocabulary probabilities with explicitly truncated sampling distributions.

**Cases.** For logits \[ln(2),0,0], retained full probabilities are \[0.5,0.25] while top-2 renormalization gives \[2/3,1/3]; preserve stable tie and RNG rules.

**Guide.** Publish a self-contained planned guide at [guides/cached-decoding/#example-5](https://krn.dev/guides/cached-decoding/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness, compare compilation, memory and total execution cost against the same declared reference using a qualified profiler and a bounded optimization budget.
