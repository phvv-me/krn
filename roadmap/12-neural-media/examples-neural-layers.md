## [ ] Examples {#examples-neural-layers}

### [ ] Quantized linear layer {#example-11-2}
Depends: #serve-packed-linear #example-case-contract #bench-qualified-envelope
Refs: 56, 57, 9, 253, 35, 191, 190, 194

### [ ] Normalize a row {#example-nn-normalize}
Depends: #serve-normalization #nn-residual-norm #example-case-contract #profile-provider-admission
Refs: 286, 444, 447

### [ ] Fused activation {#example-nn-epilogue}
Depends: #nn-gemm-epilogue #example-case-contract #profile-provider-admission
Refs: 444, 442

### [ ] Stable loss {#example-nn-loss}
Depends: #nn-cross-entropy #nn-loss-gradients #example-case-contract #profile-provider-admission
Refs: 444, 445, 448, 446

### [ ] Streamed heads {#example-nn-head}
Depends: #head-fixture #head-performance #example-case-contract #profile-provider-admission
Refs: 457, 459, 458, 460

### [ ] Image convolution {#example-media-conv}
Depends: #media-convolution #example-case-contract #profile-provider-admission
Refs: 461, 462, 463, 464, 465, 466, 467

### [ ] Nearest resize {#example-media-resize}
Depends: #media-resize #example-case-contract #profile-provider-admission
Refs: 461, 462, 463, 464, 465, 466, 467

### [ ] Channel scaling {#example-media-normalize}
Depends: #media-normalize #example-case-contract #profile-provider-admission
Refs: 461, 462, 463, 464, 465, 466, 467

### [ ] Audio windows {#example-media-audio}
Depends: #media-audio-window #example-case-contract #profile-provider-admission
Refs: 461, 462, 463, 464, 465, 466, 467

### [ ] Engine pipeline {#example-media-engine}
Depends: #media-evidence #media-engine-admission #example-case-contract #profile-provider-admission
Refs: 461, 462, 463, 464, 465, 466, 467
