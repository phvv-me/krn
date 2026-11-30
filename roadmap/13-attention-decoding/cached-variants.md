## [ ] Attention variants {#cached-variants}

### [ ] Specialized families {#attention-specialized}

These operators need their own semantic and error contracts; they are not interchangeable dense-attention backends.

#### [ ] Latent attention {#attention-mla}
Depends: #serve-kv-descriptors #attention-head-contract #attention-fa12

#### [ ] Quantized attention {#attention-quantized}
Depends: #quant-products #attention-fa12 #serve-quantized-kv

#### [ ] Selected keys {#attention-dynamic-sparse}
Depends: #attention-block-sparse
