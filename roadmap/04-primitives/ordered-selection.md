## [x] Ordered selection {#ordered-selection}
Gate: Generic selection is shared by dense heads, ANN, sampling and experts.

### [x] Selection contract {#topk-order}
Depends: #num-divzero #num-softmax-nonfinite
Refs: 457, 458, 459, 460

### [x] Streaming merge {#topk-merge}
Depends: #group-width #topk-order
Refs: 458, 460

### [x] Selection oracle {#topk-oracle}
Depends: #topk-merge
Refs: 457, 459, 460
