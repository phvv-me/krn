## [ ] krn.memory {#advanced-memory}

### [ ] Pipelines {#memory-pipeline}
Depends: #ir-async-effects #group-uniform #memory-shared-life
Refs: 22, 26, 32, 360, 361, 75

### [ ] Transfer cases {#memory-cases}
Refs: 22, 26, 32, 9

### [ ] Copies and pipelines {#memory-async}
Refs: 74, 73, 75, 65

#### [ ] Check stage safety {#memory-stage}
Depends: #memory-pipeline
Refs: 74, 73, 75, 65, 360, 361, 363

#### [ ] Handle TMA constraints {#memory-tma}
Depends: #memory-stage
Refs: 74, 73, 75, 65, 360, 363

#### [ ] Exercise tails {#memory-pipeline-cases}
Depends: #memory-stage #pipeline-copy-groups
Refs: 74, 73, 75, 65, 9, 360, 365

### [ ] Local and constant arrays {#memory-local-constant}
Depends: #memory-pipeline
Refs: 74

### [ ] Warp roles {#memory-roles}
Depends: #memory-pipeline #memory-async
Refs: 74
