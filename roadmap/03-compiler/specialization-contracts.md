## [~] Hardware specialization {#specialization-contracts}
Gate: One body by default; target data and typed configuration choose legal plans.

### [x] Shared body {#specialization-config}
Depends: #num-config-snapshot #ir-grammar

### [~] Operation admission {#specialization-admission}
Depends: #num-config-override #layout-ir-abi #layout-cpu #layout-cuda #layout-metal #specialization-config

### [~] Pinned variants {#specialization-pins}
Depends: #specialization-admission

### [~] Plan explanation {#specialization-report}
Depends: #specialization-admission #specialization-budget

### [~] Specializations {#specialization-budget}

### [x] Named calls {#specialization-named}
Depends: #callable-typecheck-probe #callable-binding #specialization-config

### [x] Bracket shorthand {#specialization-brackets}
Depends: #launch-shorthand-contract #specialization-named

### [~] Combined choices {#specialization-combine}
Depends: #specialization-named

### [~] Shape guards {#specialization-shape-guards}
Depends: #api-shapes #specialization-combine

### [~] Late target binding {#specialization-device-binding}
Depends: #specialization-admission #specialization-combine

### [~] Cache budget {#specialization-cache-budget}
Depends: #specialization-budget #specialization-shape-guards

### [!] Specialization cases {#specialization-scenarios}
Depends: #callable-cases #specialization-cache-budget

### [ ] Target and dtype specialization for every kernel {#specialization-kernels}
Depends: #specialization-admission #specialization-pins
Owner, 2026-11-25: "generalize the kernel specialization system in krn to allow for easy target and dtype
specialization like others do". Four studies the same day, kept in the session's `/tmp/krn/spec/`:
- `specialization-survey.md`: 12 systems, read from installed sources.
- `krn-specialization-today.md`: krn's mechanisms, with every claim cited by file and line.
- `patterns-dense.md` and `patterns-light.md`: what the fastest KernelBench versions do that krn's do not.

### [x] Named specialization {#decision-specialization-named .contract}

### [x] Optional binding {#specialization-explicit-binding .research}
Depends: #callable-typecheck-probe #specialization-cache-budget

### [x] Dot precision controls {#dot-output-contract .contract}
Depends: #acc-family-contract
