## [ ] Streaming linear heads {#linear-selection}
Gate: Begin with exhaustive score coverage and declared arithmetic; private manuscript results remain in the lake and public guides use synthetic fixtures.

### [ ] Reuse audit {#head-source-audit .research}
Depends: #topk-oracle
Refs: 457, 458, 460

Review the existing house head and selection implementations through the private task packet, retaining the close-threshold counterexample and using public selection contracts as independent oracles before porting.

### [ ] Linear top-k {#head-linear-topk}
Depends: #topk-merge #la-basic-gemm #head-source-audit
Refs: 457, 460, 288

Implement krn.nn.linear_topk with streamed weight blocks, bias and global vocabulary IDs so every row is scored without retaining the full batch-by-vocabulary logits matrix.

### [ ] Full normalizer {#head-normalizer}
Depends: #num-softmax-nonfinite #head-linear-topk
Refs: 314, 333

Optionally accumulate a stable full-vocabulary logsumexp while streaming scores and distinguish resulting full probabilities from a softmax over only the retained candidates.

### [ ] Head example {#head-fixture}
Depends: #head-linear-topk #head-normalizer
Refs: 457, 459

Publish the synthetic two-row linear/top-2 example with values \[\[3,3],\[2,1]] and IDs \[\[1,2],\[0,2]], plus tied, ragged and k>N cases with explicit valid counts.

```python
# Proposed public API; X @ W.T + bias is the reference.
X = [[1, 2], [2, -1]]
W = [[1, 0], [0, 1], [1, 1], [-1, 2]]
bias = [0, 1, 0, -1]
# scores = [[1, 3, 3, 2], [2, 0, 1, -5]]
# top-2 values = [[3, 3], [2, 1]]
# top-2 IDs = [[1, 2], [0, 2]]; lowest-ID tie policy.
```

### [ ] Head benchmark {#head-performance .benchmark}
Depends: #bench-qualified-envelope #head-fixture
Refs: 458, 460

Measure full GEMM plus selection against fused streaming selection with equal score arithmetic, reporting rank agreement, peak live memory, weight traffic, compile time and the best verified schedule inside a finite budget.
