## [ ] Expert kernels {#serving-experts}
Gate: Conditional expansion for an admitted MoE model.

### [ ] Expert routing {#serve-expert-routing}
Depends: #serve-linear-layers

### [ ] Expert computation {#serve-expert-computation}
Depends: #num-config-snapshot #serve-linear-layers #serve-expert-routing
