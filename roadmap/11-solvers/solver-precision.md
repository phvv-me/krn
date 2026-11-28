## [ ] Mixed precision {#solver-precision}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Stage policy {#precision-stages}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Prepared operands {#precision-prepare}
Depends: #quant-format #precision-stages
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Scaling {#precision-scales}
Depends: #precision-stages
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134, 143, 144, 145

### [ ] Scaled update {#precision-update}
Depends: #runner-probe #precision-prepare #precision-scales #precision-fp8 #precision-error
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134, 143, 144, 145

### [ ] Packed formats {#precision-format}

Validate NVFP4 and MXFP8 packing, block scales, alignment, edge blocks and target architecture instead of treating formats as simple casts.

#### [ ] FP8 formats {#precision-fp8}
Depends: #quant-format #precision-scales
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134, 143, 144, 145

#### [ ] MXFP8 layout {#precision-mxfp8}
Depends: #quant-format #precision-scales
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

#### [ ] NVFP4 layout {#precision-nvfp4}
Depends: #quant-format #precision-scales
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134, 144, 146

### [ ] Error separation {#precision-error}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Pivoting {#precision-pivot}
Depends: #la-basic-lu #precision-prepare
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] SPD preservation {#precision-spd}
Depends: #la-basic-cholesky
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Refinement {#precision-refine}
Depends: #precision-error #precision-pivot
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Failure policy {#precision-fallback}
Depends: #precision-refine
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Multiple RHS {#precision-rhs}
Depends: #precision-refine #refine-gmres
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Plan reuse {#precision-cache}
Depends: #specialization-budget #precision-update
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Source audit {#precision-audit .research}

Pin and inspect OpenMxP, MAGMA, ECRC and NVIDIA samples for licenses, no-pivot assumptions, zero-tolerance selectors and actual executed precision before adapting them.

#### [ ] OpenMxP {#audit-openmxp .research}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

#### [ ] ECRC Cholesky {#audit-ecrc .research}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

#### [ ] MAGMA and SLATE {#audit-refinement .research}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Algorithm sketch {#precision-pseudocode}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Quantization recipes {#quant-recipe}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Failure contract {#precision-failure-contract}
Refs: 110, 114, 115, 122, 125, 126, 128, 129, 130, 131, 132, 133, 134

### [ ] Solution improves while factors stay approximate {#lesson-8-9}
Depends: #la-reuse #precision-error #refine-classical
Refs: 132

### [ ] Repeated singular values define a subspace {#lesson-8-10}
Depends: #la-svd #decomposition-reproducibility
Refs: 231
