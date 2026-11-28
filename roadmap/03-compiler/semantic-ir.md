## [~] Compiler IR {#semantic-ir}

### [x] Grammar {#ir-grammar}
Refs: 61, 32, 26

### [~] Validation {#ir-validation}
Depends: #ir-grammar
Refs: 61, 32, 26

### [x] Round trips {#ir-roundtrip}
Depends: #ir-grammar
Refs: 61, 32, 26

### [x] Lowering contracts {#ir-lowering}
Depends: #ir-validation
Refs: 61, 32, 26

### [x] Async effects {#ir-async-effects}
Depends: #ir-grammar #memory-spaces
Refs: 61, 360, 361, 75

### [~] Bounded iteration {#iteration-bounds}
Refs: 61, 32, 26

### [~] Transpose and layout {#lesson-2-focused-2}
Depends: #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 150

### [x] Memory spaces {#memory-spaces}
Refs: 22, 26, 32
