## [ ] Translated references {#translations-5}
Gate: Code is a proposed contract; independent fixture checks do not establish compilation or hardware execution.

### [ ] Asynchronous matrix multiplication {#translation-pipeline-gemm}
Depends: #specialization-budget #pipeline-matrix-completion #pipeline-error-drain #pipeline-scheduling
Refs: 355, 375, 376

Implement the proposed asynchronous matrix multiplication contract with its independent fixture before optimizing.

- Input: The same A and B as the tiled GEMM reference; also test fewer K tiles than stages.
- Expected: All admitted schedules compute \[\[4, 5], \[10, 11]]; explicit unsupported specialization raises before launching.
- Distinguish copy completion from the last matrix consumer before reusing shared storage.
- Check prologue/epilogue, wraparound, masked tails and exception paths that would strand producers or consumers.
- stages=2 describes storage/scheduling constraints, not a guarantee of physical overlap; inspect generated operations and a profiler timeline.

Proposed syntax and arithmetic are not execution evidence.

```python
# Uses the one gemm body and Matmul record shown in the GEMM reference.
from krn import WarpSpecialized

automatic = gemm(a, b)
staged = gemm[Matmul(stages=2)](a, b)
specialized = gemm[Matmul(
    stages=3,
    schedule=WarpSpecialized(producers=1, consumers=2),
)](a, b)
```
