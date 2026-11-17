## [ ] Attention contracts {#serving-contracts}
Gate: Public operators live under krn.nn and reuse krn.runtime; keep engine-specific state and adapters private until their public boundary is accepted.

### [ ] Attention semantics {#serve-attention-semantics}
Depends: #attention-empty-default #attention-causal-default
Refs: 314, 311, 281

Specify Q/K/V shapes, MHA/GQA/MQA head mapping, scaling, masks, positions and window bounds before fusing arithmetic; apply the accepted empty-row and causal-position contracts, with invalid admitted normalization following the checked default.

### [ ] Empty attention rows {#attention-empty-default .contract}
Refs: 315, 316

Implement the accepted ZeroDivisionError for each final query row with no admitted keys, without treating an empty batch or intermediate empty partition as an error.

- Classify structural emptiness from masks and valid lengths, separately from NaN or infinite scores.
- Mask-all row fails; offsets \[0,0] with zero queries return an empty array.
- An early empty tile followed by valid keys succeeds; a fully empty final merge fails.

### [ ] Causal positions {#attention-causal-default .contract}
Refs: 314, 311

Implement upper-left causal=True and explicit logical query/key positions for cached or cross attention; never infer token positions from physical storage.

```python
# One query and four keys
# Query position 0: [True, False, False, False]
# Query position 3: [True, True, True, True]
```

### [ ] KV descriptors {#serve-kv-descriptors}
Refs: 281, 282

Define versioned logical KV descriptors for contiguous, ragged and paged data with layout, index width, lengths, strides, dtype and scale metadata.

- Equivalent logical tokens decode from contiguous and permuted physical pages; overflow, invalid pages and unsupported layout combinations are rejected.

### [ ] Numerical receipts {#serve-numerical-receipts}
Depends: #acc-family-contract #serve-attention-semantics
Refs: 283, 284, 285

Extend the numerical receipt with attention merge order, storage/product/accumulator precision, backend, plan signature and random-stream identity.

- Each result records whether native, repeatable or portable requirements were admitted and why stronger requirements were refused.

### [ ] Operator details {#attention-contract-details}

Use semantic descriptors independent of storage and execution plans; API spellings below remain proposals.

#### [ ] Head mapping {#attention-head-contract}
Depends: #serve-attention-semantics
Refs: 314, 311

Define MHA, GQA and MQA head mapping with checked divisibility, unequal Q/KV lengths and independent value width.

- Eight query heads and two KV heads map four consecutive query heads to each KV head without physically repeating K/V.
- Reject three KV heads for eight query heads unless an explicit general mapping operator is introduced.

#### [ ] Jagged boundaries {#attention-jagged-contract}
Depends: #serve-kv-descriptors
Refs: 334, 281, 344

Specify separate query and KV offset arrays with checked terminal sizes, monotonicity, empty segments and explicit logical position offsets.

- Lengths \[2,0,3] use offsets \[0,2,2,5]; no output or read may cross a segment boundary.
- Adapters check index width and range instead of silently casting krn offsets to FlashInfer int32.

#### [ ] Merge state {#attention-state-contract .contract}
Depends: #num-softmax-nonfinite #attention-empty-default #serve-numerical-receipts
Refs: 333, 332, 331

Define one versioned attention state with normalization convention, log base, dtype and empty identity before supporting split or cascade execution.

- Use accepted public natural-log LSE by default with explicitly tagged base-2 support and convert FlashInfer base-2 values explicitly at the adapter boundary.
- For zero logits and V=\[2,4,8], merging a one-key partition with a two-key partition yields 14/3, not the unweighted mean 4.
- Merge two empty partitions as an identity without infinity subtraction, then raise ZeroDivisionError only if finalization still has no admitted keys.

```python
# Proposed public normalization convention
# ln(Z) = log2(Z) * ln(2)
# O = sum(exp(log_z_i - log_z) * O_i)
# Use a stable logsumexp and an explicit empty-state identity.
```

#### [ ] Score modifiers {#attention-modifier-contract .contract}
Depends: #serve-attention-semantics
Refs: 335, 336

Define a typed pure score transform and a separate admissibility predicate, recommending built-in masks first and general captured callbacks after compiler validation.

- The score transform sees the scaled score and logical batch/head/query/key indices; it may not allocate, perform I/O or mutate hidden state.
- Specify transformation order for scaling, bias, softcap, mask and dropout; applying a mask as a score edit does not prove blocks can be skipped.
