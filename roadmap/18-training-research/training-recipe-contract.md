## [ ] Training contracts {#training-recipe-contract}

### [ ] Gradient meaning {#fp4-surrogate-gradient .contract}
Depends: #torch-grad-registration #fp4-precision-ledger
Refs: 500, 501, 517

Specify separately quantized linear-layer backward formulas as a chosen surrogate training gradient, test dX/dW against the declared algebra and error envelope, and reserve finite-difference gradcheck for an admitted smooth reference rather than the discontinuous quantizer.

### [ ] Reference recipe {#fp4-recipe-parity .verify}
Depends: #fp4-training-baseline #fp4-transpose #fp4-stochastic #fp4-hadamard
Refs: 500, 501

Reproduce the pinned NVFP4 training recipe only after its transpose, scaling, stochastic and matched-transform components pass, listing every retained higher-precision island and every intentional departure.
