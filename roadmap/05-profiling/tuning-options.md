## [ ] Tuning options {#tuning-options}
Gate: Flat defaults are overridden by explicit kernel settings and scoped launch controls without changing numerical contracts.

### [ ] Settings precedence {#tune-precedence}
Depends: #num-config-snapshot #tune-mode
Refs: 453, 414, 421, 422

Resolve explicit scoped or invocation overrides before decorator overrides before process defaults, preserving only explicitly overridden keys and freezing the effective policy per invocation.

### [ ] Context safety {#tune-context-safety .research}
Depends: #runtime-threads #tune-precedence
Refs: 419, 453

Remove the current configure call/enter window that can transiently change global settings when used as a scope, separating scoped construction from global installation if necessary and proving concurrent task isolation.

### [ ] Boolean shorthand {#tune-flags}
Depends: #tune-precedence
Refs: 453, 414, 422

Define tune=True as bounded search, tune=False as off and omission as inheritance, with strings and matching enums equivalent and no decorator allowed to raise an enclosing hard resource cap.

### [ ] Search controls {#tune-controls}
Depends: #tune-budget #tune-flags
Refs: 453, 414, 421, 422

Expose flat validated controls for time, trials, compile workers, workspace, search strategy, seed, timing objective and cache reuse while keeping correctness checks mandatory and graph replay independently admitted.

### [ ] Preset evidence {#tune-options-evidence .benchmark}
Depends: #bench-qualified-envelope #tune-controls
Refs: 453, 414, 421, 422, 431

Compare a small stable preset surface with Torch compile modes, Helion effort controls and TileLang configuration search, documenting effective settings and measuring compile plus validation cost before adding more knobs.
