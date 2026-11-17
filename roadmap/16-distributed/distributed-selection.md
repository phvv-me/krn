## [ ] Sharded selection {#distributed-selection}
Gate: The local exact selector is the reference for cross-device aggregation.

### [ ] Vocabulary merge {#head-sharded-merge}
Depends: #topk-merge #comm-lifetime #comm-progress #comm-transport-admission #head-normalizer
Refs: 460, 458

Merge disjoint vocabulary-shard candidates under global IDs and combine optional full logsumexp with explicit collective failure semantics and bounded candidate storage.
