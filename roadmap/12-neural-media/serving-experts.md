## [ ] Expert kernels {#serving-experts}
Gate: Conditional expansion for an admitted MoE model.

### [ ] Expert routing {#serve-expert-routing}
Depends: #serve-linear-layers
Refs: 296

Implement top-k expert selection, token permutation and inverse permutation with explicit tie, overflow and capacity behavior.

- Tiny deterministic fixtures recover original token order and account for every dispatched or deliberately dropped token.

### [ ] Expert computation {#serve-expert-computation}
Depends: #num-config-snapshot #serve-linear-layers #serve-expert-routing
Refs: 296, 288

Compose grouped expert GEMM and weighted combination with separate atomic and fixed-order finalization capabilities.

- Reference and optimized paths agree within the admitted contract; repeatable mode refuses an uncontrolled atomic accumulation path.

Begin with floating-point grouped GEMM; packed formats are optional extensions after their codec and plan are admitted.
