## [ ] Inference operators {#serving-operators}
Gate: Independent bounded kernels can proceed in parallel after their own prerequisites.

### [ ] Normalization {#serve-normalization}
Depends: #math-surface #reduce-native #serve-version-seal

### [ ] Rotary embedding {#serve-rotary-embedding}
Depends: #math-surface #serve-version-seal

### [ ] Linear layers {#serve-linear-layers}
Depends: #la-basic-gemm #serve-version-seal

### [ ] Packed linear {#serve-packed-linear}
Depends: #num-config-snapshot #quant-integer-i8 #serve-linear-layers #nn-source-contract

### [ ] Compressed linear inference comparison {#serve-compressed-linear}
Depends: #serve-packed-linear #quant-w4-linear
