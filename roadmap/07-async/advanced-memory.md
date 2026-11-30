## [ ] krn.memory {#advanced-memory}

### [ ] Pipelines {#memory-pipeline}
Depends: #ir-async-effects #group-uniform #memory-shared-life

### [ ] Transfer cases {#memory-cases}

### [ ] Copies and pipelines {#memory-async}

#### [ ] Check stage safety {#memory-stage}
Depends: #memory-pipeline

#### [ ] Handle TMA constraints {#memory-tma}
Depends: #memory-stage

#### [ ] Exercise tails {#memory-pipeline-cases}
Depends: #memory-stage #pipeline-copy-groups

### [ ] Local and constant arrays {#memory-local-constant}
Depends: #memory-pipeline

### [ ] Warp roles {#memory-roles}
Depends: #memory-pipeline #memory-async
