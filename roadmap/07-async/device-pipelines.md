## [ ] Device pipelines {#device-pipelines}
Gate: M2 effects and group contracts; public spelling remains a small API design task rather than a copy of TLX intrinsics.

### [ ] Copy completion {#pipeline-copy-groups}
Depends: #memory-stage
Refs: 360, 363, 75, 366

### [ ] Matrix completion {#pipeline-matrix-completion}
Depends: #ir-async-effects #memory-stage
Refs: 361, 364, 73

### [ ] Producer roles {#pipeline-warp-roles}
Depends: #group-uniform #group-progress #pipeline-copy-groups
Refs: 362, 75, 73, 29

### [ ] Failure drain {#pipeline-error-drain}
Depends: #error-barriers #error-group-progress #async-drain-ownership #pipeline-matrix-completion #pipeline-warp-roles
Refs: 352, 353, 73, 75, 360, 361

### [ ] Target lowering {#pipeline-targets}
Depends: #pipeline-copy-groups #pipeline-matrix-completion
Refs: 359, 360, 364, 365, 366, 32

### [ ] Schedule control {#pipeline-scheduling .research}
Depends: #num-config-snapshot #pipeline-warp-roles #pipeline-targets
Refs: 362, 355, 65, 382

### [ ] Overlap evidence {#pipeline-overlap-evidence .verify}
Depends: #bench-semantic-admission #bench-sync #memory-pipeline-cases #pipeline-scheduling
Refs: 355, 360, 361, 65

### [ ] Double buffering {#lesson-5-focused-2}
Depends: #memory-stage #pipeline-copy-groups #pipeline-scheduling
Refs: 75, 360

### [ ] Matrix operand lifetime {#lesson-5-focused-3}
Depends: #memory-stage #pipeline-matrix-completion
Refs: 361, 364

### [ ] Typed completions {#pipeline-token-types}
Depends: #memory-stage
Refs: 360, 390

### [ ] Stage ownership {#pipeline-stage-lease}
Depends: #pipeline-token-types
Refs: 360

### [ ] Issue and wait {#pipeline-await-semantics}
Depends: #group-uniform #pipeline-token-types
Refs: 360, 351

### [ ] Pipeline cleanup {#pipeline-cleanup}
Depends: #error-group-progress #pipeline-stage-lease
Refs: 360, 352

### [ ] Completion subscribers {#async-observer-isolation}
Depends: #async-api
Refs: 351

### [ ] Progressive overlap {#pipeline-progressive-cases}
Depends: #profile-events #pipeline-cleanup
Refs: 360, 385
