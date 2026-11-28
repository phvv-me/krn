## [ ] Attention contracts {#serving-contracts}
Gate: Public operators live under krn.nn and reuse krn.runtime; keep engine-specific state and adapters private until their public boundary is accepted.

### [ ] Attention semantics {#serve-attention-semantics}
Depends: #attention-empty-default #attention-causal-default
Refs: 314, 311, 281

### [ ] Empty attention rows {#attention-empty-default .contract}
Refs: 315, 316

### [ ] Causal positions {#attention-causal-default .contract}
Refs: 314, 311

### [ ] KV descriptors {#serve-kv-descriptors}
Refs: 281, 282

### [ ] Numerical receipts {#serve-numerical-receipts}
Depends: #acc-family-contract #serve-attention-semantics
Refs: 283, 284, 285

### [ ] Operator details {#attention-contract-details}

Use semantic descriptors independent of storage and execution plans; API spellings below remain proposals.

#### [ ] Head mapping {#attention-head-contract}
Depends: #serve-attention-semantics
Refs: 314, 311

#### [ ] Jagged boundaries {#attention-jagged-contract}
Depends: #serve-kv-descriptors
Refs: 334, 281, 344

#### [ ] Merge state {#attention-state-contract .contract}
Depends: #num-softmax-nonfinite #attention-empty-default #serve-numerical-receipts
Refs: 333, 332, 331

#### [ ] Score modifiers {#attention-modifier-contract .contract}
Depends: #serve-attention-semantics
Refs: 335, 336
