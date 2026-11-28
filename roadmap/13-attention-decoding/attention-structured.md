## [ ] Structured attention {#attention-structured}
Gate: General pattern and tensor primitives belong in krn; model loading, cache policy and service request routing remain downstream.

### [ ] Masks and bias {#attention-masks}

Implement the requested attention pattern exactly before considering approximate replacement of dense attention.

#### [ ] Windows and sinks {#attention-local}
Depends: #attention-modifier-contract
Refs: 341, 336, 335

#### [ ] Prefix and cross attention {#attention-prefix}
Depends: #attention-jagged-contract #attention-modifier-contract
Refs: 336, 335, 281

#### [ ] Score fusion {#attention-score-codegen}
Depends: #attention-modifier-contract #attention-fa12
Refs: 335, 336

#### [ ] Block sparse {#attention-block-sparse}
Depends: #attention-modifier-contract #attention-fa12
Refs: 341, 336, 335
