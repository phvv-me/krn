## [ ] Precision experiments {#training-fp4}
Gate: Record storage, arithmetic, accumulators, outputs, gradients, master weights, optimizer state and scaling separately.

### [ ] Precision ledger {#fp4-precision-ledger}
Depends: #acc-defaults #quant-format
Refs: 500, 501, 494

### [ ] NVFP4 baseline {#fp4-training-baseline}
Depends: #torch-interop-checks #precision-scales #fp4-precision-ledger #fp4-surrogate-gradient
Refs: 500, 501

### [ ] Transpose consistency {#fp4-transpose}
Depends: #layout-ir-abi #precision-nvfp4 #fp4-precision-ledger
Refs: 500, 501

### [ ] Stochastic rounding {#fp4-stochastic}
Depends: #random-stream #precision-nvfp4 #fp4-precision-ledger
Refs: 500, 501

### [ ] Outlier transforms {#fp4-hadamard}
Depends: #la-basic-gemm #fp4-precision-ledger
Refs: 500, 501

### [ ] Precision islands {#fp4-sensitive-stages .research}
Depends: #research-admission #optim-resume #training-mnist #fp4-training-baseline #fp4-recipe-parity
Refs: 501, 494

### [ ] Low precision Muon {#fp4-muon}
Depends: #muon-newton-schulz #muon-polar-reference #fp4-training-baseline
Refs: 495, 501, 231

### [ ] Training performance {#training-performance-ledger}
Depends: #profile-provider-admission #bench-qualified-envelope #fp4-precision-ledger
Refs: 502, 470, 501
