## [~] Examples {#examples-m-runtime}

### [~] Typed affine output {#example-1-1}
Depends: #return-map #example-case-contract
Refs: 7, 8, 9, 253

Build a returned-array affine kernel with explicit output shape/type hints and new allocation, preserving input data.

**Cases.** Check contiguous elementwise outputs, empty input, literal versus enum spaces, provably unwritten output failure, device mismatch and explicit rejection of unsupported views; positive-strided acceptance belongs to M2.

- Input: x=\[0,1,-2]; y=2\*x+1.
- Expected: Return \[1,3,-3] in new storage; x remains \[0,1,-2].

**Guide.** Publish a self-contained planned guide at [guides/contracts/#example-1](https://krn.dev/guides/contracts/#example-1) with tiny input, expected output, failure cases and exact execution prerequisites.

Triage, 2026-11-12: partly built. Missing: the 2*x+1 affine case; device-mismatch refusal for returned arrays; unsupported-view rejection; literal versus enum space cases; a run assertion for the short-y ShapeError (renaming the heading to 105 changes the contract and needs owner approval).

### [!] Concurrent Python {#example-1-5}
Depends: #runtime-threads #example-case-contract
Refs: 7, 8, 9, 253

Compile and launch independent affine jobs concurrently under regular and free-threaded Python without cross-thread state leakage.

**Cases.** racing cache misses, isolated configuration, result lifetime, deterministic teardown; assert GIL stays disabled after optional binding imports.

**Guide.** Publish a self-contained planned guide at [guides/contracts/#example-5](https://krn.dev/guides/contracts/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.
