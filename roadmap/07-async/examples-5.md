## [ ] Examples {#examples-5}

### [ ] Streaming batches {#example-5-1}
Depends: #async-api #example-case-contract #bench-qualified-envelope
Refs: 79, 103, 121, 9, 253, 35, 191, 190, 194

Use a bounded asynchronous window to overlap batch transfer and compute while preserving buffer lifetimes.

**Cases.** depth 1/2/4, ragged final batch, backpressure, no unbounded queued work; overlap measured only on capable targets.

**Guide.** Publish a self-contained planned guide at [guides/async-execution/#example-1](https://krn.dev/guides/async-execution/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Event graph {#example-5-2}
Depends: #execution-model #example-case-contract #bench-qualified-envelope
Refs: 105, 121, 9, 253, 35, 191, 190, 194

Implement a two-stream dependency diamond with explicit events and one terminal result.

**Cases.** cross-stream visibility, event reuse generations, exact completion/failure propagation.

**Guide.** Publish a self-contained planned guide at [guides/async-execution/#example-2](https://krn.dev/guides/async-execution/#example-2) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Cancellation {#example-5-3}
Depends: #async-callbacks #async-cancel #async-threads #async-api #example-case-contract #bench-qualified-envelope
Refs: 79, 103, 121, 9, 253, 35, 191, 190, 194

Cancel an awaiting pipeline without releasing input or output storage while device work still uses it.

**Cases.** failure before submit, after submit and during drain; bounded shielded drain and timeout explanation.

**Guide.** Publish a self-contained planned guide at [guides/async-execution/#example-3](https://krn.dev/guides/async-execution/#example-3) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** Measure cancellation and storage lifetime overhead against a matched positive control after its success and deliberate failure cases pass, recording completion and resource behavior without optimizing away the checks or demanding arithmetic throughput from a failed computation.

### [ ] Staged copies {#example-5-4}
Depends: #memory-pipeline-cases #pipeline-stage-lease #pipeline-await-semantics #example-case-contract #bench-qualified-envelope
Refs: 79, 103, 121, 360, 9, 253, 35, 191, 190, 194

Implement serial, immediate-await, issue/wait and double-buffer versions of the same tiled affine map.

**Cases.** Check zero tiles, one tile, ragged tails, stage wraparound and handler cleanup before comparing overlap.

**Guide.** Publish a self-contained planned guide at [guides/async-execution/#example-4](https://krn.dev/guides/async-execution/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.

### [ ] Async matrix work {#example-5-5}
Depends: #pipeline-matrix-completion #pipeline-cleanup #pipeline-progressive-cases #example-case-contract #bench-qualified-envelope
Refs: 79, 103, 121, 360, 9, 253, 35, 191, 190, 194

Extend a verified GEMM with independent copy and matrix completion, then optionally add producer/consumer roles.

**Cases.** Reject early operand reuse and nonuniform waits; compare identical numerics and include prologue, drain and scheduling costs.

**Guide.** Publish a self-contained planned guide at [guides/async-execution/#example-5](https://krn.dev/guides/async-execution/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

**Benchmark.** After correctness passes, inspect the generated implementation and qualified profile for this example, compare a semantically matched baseline, and retain the best verified candidate within declared algorithm, precision, memory and search limits.
