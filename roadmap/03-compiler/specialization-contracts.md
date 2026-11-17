## [~] Hardware specialization {#specialization-contracts}
Gate: One body by default; target data and typed configuration choose legal plans.

### [x] Shared body {#specialization-config}
Depends: #num-config-snapshot #ir-grammar
Refs: 373, 65, 355, 382

Admit compile-time tile, stage and schedule fields without requiring a copy of the mathematical kernel for each backend.

- Reuse the existing Const record and bracket configuration vocabulary; validate AUTO and Schedule fields rather than introducing another launcher.
- Separate accepted input/output semantics from schedule constraints and record bounded default candidate selection.
- Use a shared helper or schedule specialization when bodies differ only in configuration; keep full family variants for algorithm changes.

### [~] Operation admission {#specialization-admission}
Depends: #num-config-override #layout-ir-abi #layout-cpu #layout-cuda #layout-metal #specialization-config
Refs: 382, 359, 360, 364, 32, 366

Validate automatic and explicit variants against the complete operation before compiling or launching.

- Check dtype combinations, shape, strides, alignment, address space, instruction availability, group participation, resource limits and numerical requirements.
- Feature flags are initial filters, not proof of a legal operation; unknown capability probes cannot count as supported.
- Preserve deterministic selection and reject ambiguous rules; do not change semantics to make a target fit.

### [~] Pinned variants {#specialization-pins}
Depends: #specialization-admission
Refs: 382, 359, 364

Apply the same admission checks to pinned variants and fail with the missing capability or input restriction before dispatch.

- Current Family.\_pinned selects by name without rechecking Rule.matches; close that gap as part of this task rather than treating an audit as hardware proof.
- Check a pin to an unsupported target, unknown variant name, changed dtype/layout and a valid pin.
- Pinning portable still respects requested arithmetic and storage requirements.

### [~] Plan explanation {#specialization-report}
Depends: #specialization-admission #specialization-budget
Refs: 382, 373, 355

Extend the existing explanation path to expose the selected algorithm, schedule, constraints and cache identity without presenting metadata as execution evidence.

- Distinguish compile-time target facts from changing runtime measurements; freeze facts and settings per launch.
- Record unsupported, unrun, compiled and executed states separately for each translated reference.
- Keep the public kernel body identical in cross-target trials and count any schedule or helper code separately.

### [~] Specializations {#specialization-budget}
Refs: 103, 105, 108, 111, 113, 118, 33, 121, 356, 358

Bound cache variants and workspace by shape, type, layout and numerical policy and safely coordinate concurrent compilation and eviction.

### [x] Named calls {#specialization-named}
Depends: #callable-typecheck-probe #callable-binding #specialization-config
Refs: 387, 389, 384

Specialize automatically from ordinary named kernel arguments, declared Const parameters and constant configuration records, leaving tensor contents and ordinary scalar values as runtime operands.

```python
# Proposed ordinary calls; no preparatory API is required.
y = transform(x, fn=square, passes=2)
z = transform(other_x, fn=square, passes=2)
# Reuse compatible code for different tensor values.
# Passing a different fn or declared Const creates another specialization.
```

### [x] Bracket shorthand {#specialization-brackets}
Depends: #launch-shorthand-contract #specialization-named
Refs: 387

Keep brackets as shorthand for one declared configuration record or one typed Device/Launch selector, reject ambiguous mixed tuples or chained merge order, and keep ordinary named calls canonical for callable and Const specialization.

### [~] Combined choices {#specialization-combine}
Depends: #specialization-named
Refs: 389, 386

Use Python signature binding to normalize multiple named callbacks and constant records into one compilation key, rejecting unknown names, duplicate arguments and invalid static values before capture.

### [~] Shape guards {#specialization-shape-guards}
Depends: #api-shapes #specialization-combine
Refs: 386

Keep unconstrained extents symbolic and specialize only when legality or an explicit constant requires it, reporting each guard and testing reuse across compatible lengths.

### [~] Late target binding {#specialization-device-binding}
Depends: #specialization-admission #specialization-combine
Refs: 384, 179

Resolve family selection and compiler admission at each ordinary call on the selected physical device, separating reusable code artifacts from context-owned launch state.

Triage, 2026-11-12: built, its proof to redo. _BUILDS is process-wide by lowered text (backends/_cuda_python.py 80, 415), _programs is per context (cuda_backend.py 465-503), and the launcher key covers the settings snapshot and argument signature (runtime/launcher.py 319). tests/integration/test_layout_specialization.py and test_admission_repr…. Next proof: One kernel launched on each device in krn.devices() with explain() naming each device's target, admission and cache identity.

### [~] Cache budget {#specialization-cache-budget}
Depends: #specialization-budget #specialization-shape-guards
Refs: 386

Enforce a bounded specialization cache with concurrent compile deduplication and explicit exhaustion errors or legal reuse, never silently executing arbitrary Python or changing numerical settings.

### [!] Specialization cases {#specialization-scenarios}
Depends: #callable-cases #specialization-cache-budget
Refs: 385, 214, 386, 408

Compare named fused epilogues, fixed versus runtime quadrature order, attention masks and rapidly changing soft caps, recording code-cache hits separately from sparsity-plan rebuilds. Preserve the former M5 specialized-kernel case for concurrent cache population, bounded eviction and changed reproducibility settings.

### [x] Named specialization {#decision-specialization-named .contract}
Refs: 387, 389

Use named inputs for specialization and retain single-record bracket shorthand; ordinary calls are the main API, while an explicit reusable binder is optional follow-up work.

### [x] Optional binding {#specialization-explicit-binding .research}
Depends: #callable-typecheck-probe #specialization-cache-budget
Refs: 387, 389, 384

Evaluate an explicit specialize helper only after ordinary calls and automatic caching work, comparing it with functools.partial and requiring evidence that it improves usability without weakening typing.

- This helper adds reusable binding, not a second compilation mechanism.
- ParamSpec cannot generally subtract arbitrary named parameters, so prove remaining-signature support or keep the helper deferred.
- Preserve late device selection and reject conflicting launch-time overrides if the helper is admitted.

### [x] Dot precision controls {#dot-output-contract .contract}
Depends: #acc-family-contract
Refs: 1, 173, 197, 204, 265, 268

Admit independent dot dtype and acc requests so dot(dtype=f32, acc=f32) produces an f32 partial with f32 accumulation; reject an unavailable combination and leave omitted-result or acc-only inference to its separate decision.
