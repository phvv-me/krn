## [x] Ordered selection {#ordered-selection}
Gate: Generic selection is shared by dense heads, ANN, sampling and experts.

### [x] Selection contract {#topk-order}
Depends: #num-divzero #num-softmax-nonfinite

### [x] Streaming merge {#topk-merge}
Depends: #group-width #topk-order

### [x] Selection oracle {#topk-oracle}
Depends: #topk-merge
