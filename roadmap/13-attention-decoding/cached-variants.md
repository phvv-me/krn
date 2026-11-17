## [ ] Attention variants {#cached-variants}

### [ ] Specialized families {#attention-specialized}

These operators need their own semantic and error contracts; they are not interchangeable dense-attention backends.

#### [ ] Latent attention {#attention-mla}
Depends: #serve-kv-descriptors #attention-head-contract #attention-fa12
Refs: 337, 338, 346, 280

Implement an explicit MLA descriptor for latent KV state and positional components with a dense reconstruction reference before optimizing compression or paging.

- Pin source format and architecture: current FlashMLA main removed earlier Hopper support and changed cache formats.
- Do not confuse MQA/GQA head sharing with MLA latent compression.

#### [ ] Quantized attention {#attention-quantized}
Depends: #quant-products #attention-fa12 #serve-quantized-kv
Refs: 339, 340, 321

Implement opt-in Q/K/P/V quantization paths with separate storage, scale, product, accumulation and output policies and measured end-to-end error.

- Compare original-input and reconstructed-quantized references to separate quantization from arithmetic error.
- FP8 KV storage alone does not imply FP8 QK or PV products; include packing, scaling, outliers and fallback costs.

Select a generic admitted product/scaling receipt for its exact format and backend; a solver-specific nvmath update experiment is not required.

#### [ ] Selected keys {#attention-dynamic-sparse}
Depends: #attention-block-sparse
Refs: 337, 341, 336

Define explicit selected-key attention with selection error reported separately from kernel error when a method drops keys from a dense model.

- An explicit sparse model is exact with respect to its mask; an inferred mask approximating dense attention requires a caller-approved quality budget.
