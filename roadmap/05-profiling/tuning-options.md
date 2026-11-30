## [ ] Tuning options {#tuning-options}
Gate: Flat defaults are overridden by explicit kernel settings and scoped launch controls without changing numerical contracts.

### [ ] Settings precedence {#tune-precedence}
Depends: #num-config-snapshot #tune-mode

### [ ] Context safety {#tune-context-safety .research}
Depends: #runtime-threads #tune-precedence

### [ ] Boolean shorthand {#tune-flags}
Depends: #tune-precedence

### [ ] Search controls {#tune-controls}
Depends: #tune-budget #tune-flags

### [ ] Preset evidence {#tune-options-evidence .benchmark}
Depends: #bench-qualified-envelope #tune-controls
