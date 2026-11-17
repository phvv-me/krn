## [ ] Structured attention {#attention-structured}
Gate: General pattern and tensor primitives belong in krn; model loading, cache policy and service request routing remain downstream.

### [ ] Masks and bias {#attention-masks}

Implement the requested attention pattern exactly before considering approximate replacement of dense attention.

#### [ ] Windows and sinks {#attention-local}
Depends: #attention-modifier-contract
Refs: 341, 336, 335

Implement causal windows and explicit sink positions using logical token indices and a deduplicated union of admissible keys.

- With q=5, a three-key causal window and sink 0 admit {0,3,4,5}; a sink already inside the window is counted once.

#### [ ] Prefix and cross attention {#attention-prefix}
Depends: #attention-jagged-contract #attention-modifier-contract
Refs: 336, 335, 281

Implement document isolation, prefix-LM and cross-attention masks with independent query and KV boundaries.

- A two-token prefix attends bidirectionally within the prefix while following tokens attend to the prefix and their causal past.
- Cross-attention remains noncausal unless the caller supplies a pattern.

#### [ ] Score fusion {#attention-score-codegen}
Depends: #attention-modifier-contract #attention-fa12
Refs: 335, 336

Lower admitted ALiBi, relative-bias and softcap score transforms into the tiled kernel while keeping their order and units explicit.

- Check the transform against a dense expression before fusion; unsupported effects or captures produce source-mapped errors.

#### [ ] Block sparse {#attention-block-sparse}
Depends: #attention-modifier-contract #attention-fa12
Refs: 341, 336, 335

Implement a validated block schedule with intra-block masks and per-head patterns, avoiding dense score allocation and double-counted blocks.

- A dense block schedule matches dense attention; duplicate, out-of-range and empty block rows follow declared validation rules.
- Neighborhood or dilated image/video patterns use explicit coordinate mapping rather than pretending flattened positions are spatial neighbors.
