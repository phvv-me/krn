## [~] Prefix scans {#prefix-scans}
Gate: These generic primitives unlock state-space models and remain independent of neural-network packages.

### [x] Affine composition {#scan-affine-contract}
Depends: #callable-effects #group-width
Refs: 435, 438

Specify ordered affine composition and identity for a prefix scan without claiming floating-point associativity or shape-invariant rounding.

```python
# Apply (a1, b1), then (a2, b2).
# h_next = a * h + b
def compose(left, right):
    a1, b1 = left
    a2, b2 = right
    return a2 * a1, a2 * b1 + b2

# Identity = (1, 0); operand order is significant.
```

### [x] Serial oracle {#scan-serial-oracle}
Depends: #scan-affine-contract
Refs: 436, 438

Implement an independent scalar recurrence oracle whose h0=0, a=0.5 and b=\[1,2,3] produces \[1,2.5,4.25], including a nonzero initial state and an empty sequence.

### [x] Segment boundaries {#scan-segmented}
Depends: #group-uniform #scan-serial-oracle
Refs: 436, 438

Define inclusive and exclusive scans with reset offsets so empty segments retain their initial state and no prefix reads another sequence.

### [~] Cooperative scan {#scan-tree}
Depends: #group-progress #reduce-repeatable #scan-segmented
Refs: 435, 437

Lower a bounded associative-combine scan to admitted cooperative groups and compare ordered results to the serial oracle within the declared numerical contract.

Triage, 2026-11-12: built, its proof to redo. frontend/groups/cg.py:31 Operator[T] is any Callable[[T,T],T] and cg.py:572-580 scan over it, so noncommuting combines are admitted in code; example 440 asserts the inclusive and exclusive values (lines 126-127); no device comparison of noncommuting pairs to the oracle (proof only). Next proof: Device scan of affine pairs against the serial oracle on the M4 Pro and one card.

### [~] Scan evidence {#scan-qualification .verify}
Depends: #scan-serial-oracle #scan-tree
Refs: 436, 438

Qualify ragged tails, widths, reset flags, noncommuting affine pairs and carried states on each owned target while reporting repeatable and portable admission separately.

State, 2026-11-13: `tests/integration/test_scan_layouts.py` and the prefix-sum cases pass on the Mac. Open: each owned card.

### [~] Scan and compaction {#lesson-2-focused-1}
Depends: #group-cuda #group-hip #group-sycl #group-metal #group-cpu
Refs: 262

Publish one focused lesson.

- Input: values=\[3,1,4,1]; mask=\[True,False,True,True].
- Expected: Inclusive scan=\[3,4,8,9]; exclusive scan=\[0,3,4,8]; stable compaction=\[3,4,1]. Distinguish subgroup, block and whole-array scan.
- Failure: A partial final group must not read inactive lanes or wait at an unmatched collective.
