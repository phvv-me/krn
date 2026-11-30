## [ ] Examples {#examples-neural-layers}

### [ ] Quantized linear layer {#example-11-2}
Depends: #serve-packed-linear #example-case-contract #bench-qualified-envelope

### [ ] Normalize a row {#example-nn-normalize}
Depends: #serve-normalization #nn-residual-norm #example-case-contract #profile-provider-admission

### [ ] Fused activation {#example-nn-epilogue}
Depends: #nn-gemm-epilogue #example-case-contract #profile-provider-admission

### [ ] Stable loss {#example-nn-loss}
Depends: #nn-cross-entropy #nn-loss-gradients #example-case-contract #profile-provider-admission

### [ ] Streamed heads {#example-nn-head}
Depends: #head-fixture #head-performance #example-case-contract #profile-provider-admission

### [ ] Image convolution {#example-media-conv}
Depends: #media-convolution #example-case-contract #profile-provider-admission

### [ ] Nearest resize {#example-media-resize}
Depends: #media-resize #example-case-contract #profile-provider-admission

### [ ] Channel scaling {#example-media-normalize}
Depends: #media-normalize #example-case-contract #profile-provider-admission

### [ ] Audio windows {#example-media-audio}
Depends: #media-audio-window #example-case-contract #profile-provider-admission

### [ ] Engine pipeline {#example-media-engine}
Depends: #media-evidence #media-engine-admission #example-case-contract #profile-provider-admission
