## [ ] Expert kernels {#serving-experts}
Gate: Conditional expansion for an admitted MoE model.

### [ ] Expert routing {#serve-expert-routing}
Depends: #serve-linear-layers
Refs: 296

### [ ] Expert computation {#serve-expert-computation}
Depends: #num-config-snapshot #serve-linear-layers #serve-expert-routing
Refs: 296, 288
