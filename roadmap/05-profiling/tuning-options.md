## [ ] Tuning options {#tuning-options}
Gate: Flat defaults are overridden by explicit kernel settings and scoped launch controls without changing numerical contracts.

### [ ] Settings precedence {#tune-precedence}
Depends: #num-config-snapshot #tune-mode
Refs: 453, 414, 421, 422

### [ ] Context safety {#tune-context-safety .research}
Depends: #runtime-threads #tune-precedence
Refs: 419, 453

### [ ] Boolean shorthand {#tune-flags}
Depends: #tune-precedence
Refs: 453, 414, 422

### [ ] Search controls {#tune-controls}
Depends: #tune-budget #tune-flags
Refs: 453, 414, 421, 422

### [ ] Preset evidence {#tune-options-evidence .benchmark}
Depends: #bench-qualified-envelope #tune-controls
Refs: 453, 414, 421, 422, 431
