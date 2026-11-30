## [ ] Attention contracts {#serving-contracts}
Gate: Public operators live under krn.nn and reuse krn.runtime; keep engine-specific state and adapters private until their public boundary is accepted.

### [ ] Attention semantics {#serve-attention-semantics}
Depends: #attention-empty-default #attention-causal-default

### [ ] Empty attention rows {#attention-empty-default .contract}

### [ ] Causal positions {#attention-causal-default .contract}

### [ ] KV descriptors {#serve-kv-descriptors}

### [ ] Numerical receipts {#serve-numerical-receipts}
Depends: #acc-family-contract #serve-attention-semantics

### [ ] Operator details {#attention-contract-details}

Use semantic descriptors independent of storage and execution plans; API spellings below remain proposals.

#### [ ] Head mapping {#attention-head-contract}
Depends: #serve-attention-semantics

#### [ ] Jagged boundaries {#attention-jagged-contract}
Depends: #serve-kv-descriptors

#### [ ] Merge state {#attention-state-contract .contract}
Depends: #num-softmax-nonfinite #attention-empty-default #serve-numerical-receipts

#### [ ] Score modifiers {#attention-modifier-contract .contract}
Depends: #serve-attention-semantics
