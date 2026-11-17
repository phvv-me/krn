## [~] Compiler extensions {#compiler-extensions}
Gate: Private compiler contracts first; no mandatory Triton dependency or public plugin API is implied.

### [x] Pass boundaries {#compiler-hooks}
Depends: #ir-validation #ir-lowering
Refs: 355, 356, 61

Define ordered internal pass boundaries with declared input and output legality and validation before backend code generation.

- Keep registration inside krn.\_internals; callers compile ordinary krn kernels.
- A pass may specialize lowering but may not drop source maps, exception regions, memory effects or requested numerical guarantees.
- A verifier failure names the pass, target and original source location.

### [!] Compilation identity {#compiler-extension-cache}
Depends: #num-config-snapshot #compiler-hooks
Refs: 356, 358

Freeze extension versions, binary digests, pass order and options into each compilation snapshot and cache identity.

- Include the compiler and target identity, layouts, numerical policy and schedule settings already required by specialization caching.
- Compile two kernels concurrently with different pass selections and prove no global hook or environment mutation leaks between them, including free-threaded Python.
- A changed pass implementation or order invalidates its cached artifact.

### [!] uTLX study {#compiler-plugin-admission .research}
Depends: #compiler-hooks #compiler-extension-cache
Refs: 355, 357, 358, 359

Evaluate a separately installed uTLX adapter against direct krn lowering before choosing whether to reuse the extension machinery.

- Recheck the exact Triton/plugin release pair and supported OS, architecture and device at implementation time; a stable native ABI is not assumed.
- The inspected wheel targets Linux x86-64 and contains a native shared library; it is neither a macOS backend nor a pure-Python compiler.
- Keep the experiment isolated from krn import and its normal dependency set; JIT kernels do not eliminate native compiler dependencies.
- Record licensing, installation footprint, startup and compile cost, and maintenance effort before admitting a reusable backend.

### [x] Pass checks {#compiler-extension-checks .verify}
Depends: #ir-async-effects #compiler-extension-cache
Refs: 356, 61, 355

Check a harmless analysis pass and a deliberately invalid transformation against the same small kernel fixtures.

- The analysis pass reports shape and memory effects without changing results.
- The invalid pass removes a required wait or changes a portable reduction order and must be rejected or fail its independent conformance case.
- Capture the resolved pass list and diagnostics in the lake receipt without claiming every optimization is formally proven.
