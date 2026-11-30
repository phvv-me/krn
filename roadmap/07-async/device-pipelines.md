## [ ] Device pipelines {#device-pipelines}
Gate: M2 effects and group contracts; public spelling remains a small API design task rather than a copy of TLX intrinsics.

### [ ] Copy completion {#pipeline-copy-groups}
Depends: #memory-stage

### [ ] Matrix completion {#pipeline-matrix-completion}
Depends: #ir-async-effects #memory-stage

### [ ] Producer roles {#pipeline-warp-roles}
Depends: #group-uniform #group-progress #pipeline-copy-groups

### [ ] Failure drain {#pipeline-error-drain}
Depends: #error-barriers #error-group-progress #async-drain-ownership #pipeline-matrix-completion #pipeline-warp-roles

### [ ] Target lowering {#pipeline-targets}
Depends: #pipeline-copy-groups #pipeline-matrix-completion

### [ ] Schedule control {#pipeline-scheduling .research}
Depends: #num-config-snapshot #pipeline-warp-roles #pipeline-targets

### [ ] Overlap evidence {#pipeline-overlap-evidence .verify}
Depends: #bench-semantic-admission #bench-sync #memory-pipeline-cases #pipeline-scheduling

### [ ] Double buffering {#lesson-5-focused-2}
Depends: #memory-stage #pipeline-copy-groups #pipeline-scheduling

### [ ] Matrix operand lifetime {#lesson-5-focused-3}
Depends: #memory-stage #pipeline-matrix-completion

### [ ] Typed completions {#pipeline-token-types}
Depends: #memory-stage

### [ ] Stage ownership {#pipeline-stage-lease}
Depends: #pipeline-token-types

### [ ] Issue and wait {#pipeline-await-semantics}
Depends: #group-uniform #pipeline-token-types

### [ ] Pipeline cleanup {#pipeline-cleanup}
Depends: #error-group-progress #pipeline-stage-lease

### [ ] Completion subscribers {#async-observer-isolation}
Depends: #async-api

### [ ] Progressive overlap {#pipeline-progressive-cases}
Depends: #profile-events #pipeline-cleanup
