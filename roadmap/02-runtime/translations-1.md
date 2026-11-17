## [~] Translated references {#translations-1}
Gate: Code is a proposed contract; independent fixture checks do not establish compilation or hardware execution.

### [x] Elementwise arrays {#translation-elementwise}
Verdict, 2026-11-13: example 105 exits 0 on apple_m4 and with KRN_TARGET=neon with the same two result lines, the empty array returns an empty array, and a wrong length is refused before launch; two readers agree (lanes d and a), re-run by the manager. The NVIDIA rows are the card round.
Depends: #return-map #return-allocation
Refs: 367, 149

Implement the proposed elementwise arrays contract with its independent fixture before optimizing.

- Input: add(\[1, 2, 3], \[4, 5, 6]); square_root(\[0, 1, 4, 9]).
- Expected: New arrays \[5, 7, 9] and \[0, 1, 2, 3]; input storage stays unchanged.
- Check empty and ragged lengths without out-of-bounds reads or stores.
- Reject incompatible shapes; do not introduce broadcasting beyond the admitted array contract.
- Check alias ownership separately from arithmetic; x.sqrt\_() is the explicit mutation alternative.

Proposed syntax and arithmetic are not execution evidence.

```python
from krn import T, Vector, kernel

@kernel
def add(x: Vector[T.f32], y: Vector[T.f32]) -> Vector[T.f32]:
    return x + y

@kernel
def square_root(x: Vector[T.f32]) -> Vector[T.f32]:
    return x.sqrt()
```

### [~] Kernel methods {#translation-bound-methods .contract}
Depends: #return-allocation #callable-methods #callable-cache
Refs: 388, 387

Implement the proposed kernel methods contract with its independent fixture before optimizing.

- Input: map_values(\[2, 3], ShiftedGain(factor=2, shift=1).apply).
- Expected: \[5, 7]; factor and shift remain typed runtime fields, while the concrete method implementation specializes.
- Check self calls and inherited override resolution; preserve both call-site and method-source diagnostics.
- Reject multiple inheritance, arbitrary descriptors and dynamic receiver layouts until their own contracts are admitted.
- Changing a runtime field must not freeze a stale value in compiled code.

Proposed syntax and arithmetic are not execution evidence.

```python
import krn
from krn import Kernel, T, Vector, items, kernel, memory

@krn.struct
class Gain:
    factor: T.f32

    @kernel
    def apply(self, value: T.f32) -> T.f32:
        return value * self.factor

@krn.struct
class ShiftedGain(Gain):
    shift: T.f32

    @kernel
    def apply(self, value: T.f32) -> T.f32:
        return super().apply(value) + self.shift

@kernel
def map_values(x: Vector[T.f32], fn: Kernel[[T.f32], T.f32]) -> Vector[T.f32]:
    y = memory.empty(x.shape, dtype=T.f32, space="global")
    for i in items(x.shape[0]):
        y[i] = fn(x[i])
    return y
```
