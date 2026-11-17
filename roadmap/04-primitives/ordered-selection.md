## [x] Ordered selection {#ordered-selection}
Gate: Generic selection is shared by dense heads, ANN, sampling and experts.

### [x] Selection contract {#topk-order}
Depends: #num-divzero #num-softmax-nonfinite
Refs: 457, 458, 459, 460

Define score order with explicit lowest-global-ID ties, unique global IDs, NaN ordering and capacity/count results for k=0, k>N and ragged rows without inheriting Torch’s unstable ties.

Decision, 2026-11-13 (owner: follow the recommendations; implemented by lane prims-b): a NaN is ordered by its bit pattern, as `sort.py`'s total order: +NaN is the largest key and -NaN the smallest, and a NaN never fails a row (this replaces the earlier "NaN failure").

### [x] Streaming merge {#topk-merge}
Depends: #group-width #topk-order
Refs: 458, 460

Merge per-block top-k candidates under the same total order and validate disjoint global-ID ranges, preserving exact selection over the computed scores across chunk boundaries.

### [x] Selection oracle {#topk-oracle}
Depends: #topk-merge
Refs: 457, 459, 460

Compare streaming selection with an independent full sort, including close thresholds, all-equal scores, nonfinite policies and counts, rejecting a threshold-and-truncate algorithm that drops a larger score.
