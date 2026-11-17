## [~] Examples {#examples-m-compiler}

### [~] Inspectable lowering {#example-2-4}
Depends: #ir-roundtrip #ir-lowering #example-case-contract
Refs: 61, 32, 26, 9, 253

Compile a composed map-plus-reduction kernel to validated IR and show source-to-IR-to-target correspondence.

**Cases.** valid grammar roundtrip, invalid typed IR refusal, lazy backend loading, supported/rejected operation paths.

**Guide.** Publish a self-contained planned guide at [guides/primitives/#example-4](https://krn.dev/guides/primitives/#example-4) with tiny input, expected output, failure cases and exact execution prerequisites.

Triage, 2026-11-12: partly built. Missing: a map-plus-reduction kernel; an IR text round trip; an invalid typed-IR refusal; a lazy backend load; a rejected operation path.

### [~] Actionable failures {#example-2-5}
Depends: #error-raise #cuda-adapters #example-case-contract
Refs: 61, 32, 26, 9, 253

Produce source-mapped reports for a safe invalid launch, compiler failure and deliberate checked kernel exception.

**Cases.** distinguish API status, build log, optional vendor diagnostics and device records; bounded truncated logs and unavailable diagnostic APIs.

**Guide.** Publish a self-contained planned guide at [guides/primitives/#example-5](https://krn.dev/guides/primitives/#example-5) with tiny input, expected output, failure cases and exact execution prerequisites.

State, 2026-11-13: examples 300 (a useful failure), 305 (compile errors) and 315 (Rich rendering) show source-mapped reports. Open: the deliberate checked kernel exception in the same guide.
