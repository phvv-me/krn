## [~] Hardware specialization {#specialization-contracts}
Gate: One body by default; target data and typed configuration choose legal plans.

### [x] Shared body {#specialization-config}
Depends: #num-config-snapshot #ir-grammar
Refs: 373, 65, 355, 382

### [~] Operation admission {#specialization-admission}
Depends: #num-config-override #layout-ir-abi #layout-cpu #layout-cuda #layout-metal #specialization-config
Refs: 382, 359, 360, 364, 32, 366

### [~] Pinned variants {#specialization-pins}
Depends: #specialization-admission
Refs: 382, 359, 364

### [~] Plan explanation {#specialization-report}
Depends: #specialization-admission #specialization-budget
Refs: 382, 373, 355

### [~] Specializations {#specialization-budget}
Refs: 103, 105, 108, 111, 113, 118, 33, 121, 356, 358

### [x] Named calls {#specialization-named}
Depends: #callable-typecheck-probe #callable-binding #specialization-config
Refs: 387, 389, 384

### [x] Bracket shorthand {#specialization-brackets}
Depends: #launch-shorthand-contract #specialization-named
Refs: 387

### [~] Combined choices {#specialization-combine}
Depends: #specialization-named
Refs: 389, 386

### [~] Shape guards {#specialization-shape-guards}
Depends: #api-shapes #specialization-combine
Refs: 386

### [~] Late target binding {#specialization-device-binding}
Depends: #specialization-admission #specialization-combine
Refs: 384, 179

### [~] Cache budget {#specialization-cache-budget}
Depends: #specialization-budget #specialization-shape-guards
Refs: 386

### [!] Specialization cases {#specialization-scenarios}
Depends: #callable-cases #specialization-cache-budget
Refs: 385, 214, 386, 408

### [ ] Target and dtype specialization for every kernel {#specialization-kernels}
Depends: #specialization-admission #specialization-pins
Owner, 2026-11-25: "generalize the kernel specialization system in krn to allow for easy target and dtype
specialization like others do". Four studies the same day, kept in the session's `/tmp/krn/spec/`:
- `specialization-survey.md`: 12 systems, read from installed sources.
- `krn-specialization-today.md`: krn's mechanisms, with every claim cited by file and line.
- `patterns-dense.md` and `patterns-light.md`: what the fastest KernelBench versions do that krn's do not.

### [x] Named specialization {#decision-specialization-named .contract}
Refs: 387, 389

### [x] Optional binding {#specialization-explicit-binding .research}
Depends: #callable-typecheck-probe #specialization-cache-budget
Refs: 387, 389, 384

### [x] Dot precision controls {#dot-output-contract .contract}
Depends: #acc-family-contract
Refs: 1, 173, 197, 204, 265, 268
