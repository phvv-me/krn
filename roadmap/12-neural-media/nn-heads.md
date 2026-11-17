## [ ] krn.nn heads {#nn-heads}
Gate: Torch integration and model-facing probability contracts reuse earlier generic selection.

### [ ] Torch head {#head-torch-adapter}
Depends: #torch-interop-checks #head-linear-topk
Refs: 454, 455, 457

Wrap qualified linear/top-k kernels as optional Torch operators with fake metadata and explicitly supported derivatives, keeping candidate IDs nondifferentiable and defining tie boundaries.

### [ ] Probability boundary {#head-sampling-boundary}
Depends: #head-normalizer
Refs: 314, 457

Keep full-vocabulary log probabilities, top-k conditional probabilities and approximate-candidate distributions distinct in model and sampling adapters, testing logits \[ln(2),0,0] as full \[0.5,0.25] versus shortlist \[2/3,1/3].
