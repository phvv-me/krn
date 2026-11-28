## [~] Examples {#examples-0}
Files: `examples/working/baseline/installation/01_installed_kernel.py`, `examples/working/baseline/targets/03_target_discovery.py` (new), `examples/working/baseline/failures/04_useful_failure.py` (new), `tests/release/test_reproduce.py` (new), `tests/spec/test_reproduce.py` (new), `tests/examples/test_examples.py` (one dynamic `receipt` mark), `examples/working/baseline/README.md`, `examples/README.md` (one count), `../krn.dev/src/lib/receipts.ts` (new), `../krn.dev/src/lib/receipts.test.ts` (new), `../krn.dev/src/components/ExampleStatus.astro` (new), `../krn.dev/src/content/docs/guides/baseline.mdx` (renamed from `baseline.md`), `../krn.dev/data/receipts/` (exported data)
Refs: 43, 9, 42, 253

### [!] Clean install {#example-0-1}
Depends: #release-cpu #release-gpu #tooling-example-folders #example-case-contract
Refs: 43, 9, 42, 253

### [!] Source identity {#example-0-2}
Depends: #dev-baseline
Refs: 43, 9, 42, 253

### [x] Target discovery {#example-0-3}
Depends: #release-cpu #tooling-example-folders #example-case-contract #tooling-hosts
Refs: 43, 9, 42, 253

### [x] Useful failure {#example-0-4}
Depends: #release-cpu #tooling-example-folders #example-case-contract
Refs: 43, 9, 42, 253

### [!] Evidence handoff {#example-0-5}
Depends: #example-0-1 #quality-export-publish #example-label-harness
Refs: 43, 9, 42, 253

### [!] Baseline guide and replay {#example-0-guide}
Depends: #example-0-1 #example-0-2 #example-0-3 #example-0-4 #example-0-5
Refs: 253

### [~] Every example passes on every device {#example-device-parity}
Found 2026-11-13: the sweep of `examples/working` ran the default device only, so "105 examples pass" meant `apple_m4`. With `KRN_TARGET=neon`, 25 of 105 fail (exit 1): 003, 013, 122, 130, 205, 263, 300, 405, 430, 440, 445, 450, 515, 520, 525, 560, 570, 610, 650, 655, 805, 815, 910, 920, 930. Some are legitimate refusals on a CPU (sanitizer, debugger, graph and cooperative-group examples) that the example must assert by name instead of failing; others are CPU-lowering defects ("distributed tile read outside the register frame", LLVM "does not dominate all uses"). **Do.** Group the failures by root cause, fix each defect in the CPU lowering, and turn each legitimate refusal into an asserted `TargetError` text in the example. **Check.** `KRN_TARGET=neon` and the default sweep both exit 0 for every example, and the sweep script reports each example's devices.
