## [~] Inference research {#serving-study}
Gate: Evidence now; architecture remains a later decision.

### [x] Framework boundary {#serve-research-direction .decision}
Refs: 56, 282

Keep krn a general kernel framework with reusable operator and memory primitives; build tokenizer and serving engines as downstream applications rather than built-in krn products.

### [x] Source inventory {#serve-source-inventory .research}
Refs: 311, 280, 335, 345, 347, 349

Retain the source study for dense, split-KV, jagged, paged, sparse, quantized, latent and distributed attention with vendor implementations; each implementation task refreshes its specific sources and records unverified claims. Mamba and neural-layer sources are a separate pending inventory, so this historical completion does not certify the new families.

### [ ] Backend admission {#serve-backend-admission .research}
Refs: 56, 303, 305, 304

Describe capability cells by target, operation, dtype, layout and shape using NVIDIA, AITER, XPU and MLX baselines, marking the owned Intel iGPU and untested AMD paths unknown until measured.
