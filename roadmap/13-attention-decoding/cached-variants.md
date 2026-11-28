## [ ] Attention variants {#cached-variants}

### [ ] Specialized families {#attention-specialized}

These operators need their own semantic and error contracts; they are not interchangeable dense-attention backends.

#### [ ] Latent attention {#attention-mla}
Depends: #serve-kv-descriptors #attention-head-contract #attention-fa12
Refs: 337, 338, 346, 280

#### [ ] Quantized attention {#attention-quantized}
Depends: #quant-products #attention-fa12 #serve-quantized-kv
Refs: 339, 340, 321

#### [ ] Selected keys {#attention-dynamic-sparse}
Depends: #attention-block-sparse
Refs: 337, 341, 336
