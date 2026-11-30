## [ ] Mixed precision {#solver-precision}

### [ ] Stage policy {#precision-stages}

### [ ] Prepared operands {#precision-prepare}
Depends: #quant-format #precision-stages

### [ ] Scaling {#precision-scales}
Depends: #precision-stages

### [ ] Scaled update {#precision-update}
Depends: #runner-probe #precision-prepare #precision-scales #precision-fp8 #precision-error

### [ ] Packed formats {#precision-format}

Validate NVFP4 and MXFP8 packing, block scales, alignment, edge blocks and target architecture instead of treating formats as simple casts.

#### [ ] FP8 formats {#precision-fp8}
Depends: #quant-format #precision-scales

#### [ ] MXFP8 layout {#precision-mxfp8}
Depends: #quant-format #precision-scales

#### [ ] NVFP4 layout {#precision-nvfp4}
Depends: #quant-format #precision-scales

### [ ] Error separation {#precision-error}

### [ ] Pivoting {#precision-pivot}
Depends: #la-basic-lu #precision-prepare

### [ ] SPD preservation {#precision-spd}
Depends: #la-basic-cholesky

### [ ] Refinement {#precision-refine}
Depends: #precision-error #precision-pivot

### [ ] Failure policy {#precision-fallback}
Depends: #precision-refine

### [ ] Multiple RHS {#precision-rhs}
Depends: #precision-refine #refine-gmres

### [ ] Plan reuse {#precision-cache}
Depends: #specialization-budget #precision-update

### [ ] Source audit {#precision-audit .research}

Pin and inspect OpenMxP, MAGMA, ECRC and NVIDIA samples for licenses, no-pivot assumptions, zero-tolerance selectors and actual executed precision before adapting them.

#### [ ] OpenMxP {#audit-openmxp .research}

#### [ ] ECRC Cholesky {#audit-ecrc .research}

#### [ ] MAGMA and SLATE {#audit-refinement .research}

### [ ] Algorithm sketch {#precision-pseudocode}

### [ ] Quantization recipes {#quant-recipe}

### [ ] Failure contract {#precision-failure-contract}

### [ ] Solution improves while factors stay approximate {#lesson-8-9}
Depends: #la-reuse #precision-error #refine-classical

### [ ] Repeated singular values define a subspace {#lesson-8-10}
Depends: #la-svd #decomposition-reproducibility
