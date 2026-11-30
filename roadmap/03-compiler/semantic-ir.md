## [~] Compiler IR {#semantic-ir}

### [x] Grammar {#ir-grammar}

### [~] Validation {#ir-validation}
Depends: #ir-grammar

### [x] Round trips {#ir-roundtrip}
Depends: #ir-grammar

### [x] Lowering contracts {#ir-lowering}
Depends: #ir-validation

### [x] Async effects {#ir-async-effects}
Depends: #ir-grammar #memory-spaces

### [~] Bounded iteration {#iteration-bounds}

### [~] Transpose and layout {#lesson-2-focused-2}
Depends: #layout-ir-abi #layout-cpu #layout-cuda #layout-metal

### [x] Memory spaces {#memory-spaces}
