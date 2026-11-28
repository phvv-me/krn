## [ ] krn.nn heads {#nn-heads}
Gate: Torch integration and model-facing probability contracts reuse earlier generic selection.

### [ ] Torch head {#head-torch-adapter}
Depends: #torch-interop-checks #head-linear-topk
Refs: 454, 455, 457

### [ ] Probability boundary {#head-sampling-boundary}
Depends: #head-normalizer
Refs: 314, 457
