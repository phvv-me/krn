## [ ] Inference operators {#serving-operators}
Gate: Independent bounded kernels can proceed in parallel after their own prerequisites.

### [ ] Normalization {#serve-normalization}
Depends: #math-surface #reduce-native #serve-version-seal
Refs: 286

### [ ] Rotary embedding {#serve-rotary-embedding}
Depends: #math-surface #serve-version-seal
Refs: 287

### [ ] Linear layers {#serve-linear-layers}
Depends: #la-basic-gemm #serve-version-seal
Refs: 288

### [ ] Packed linear {#serve-packed-linear}
Depends: #num-config-snapshot #quant-integer-i8 #serve-linear-layers #nn-source-contract
Refs: 288

### [ ] Compressed linear inference comparison {#serve-compressed-linear}
Depends: #serve-packed-linear #quant-w4-linear
Refs: 534, 535, 536, 537, 538
