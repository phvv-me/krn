# Kernel methods

Kernel methods translates the linked sources into a proposed krn contract.

:::caution[Planned reference]
This desired API is not runnable yet. Syntax and mathematical fixtures can be checked independently; compilation, type-checking, device support and performance remain unverified.
:::

Waits on: kernel values passed as host arguments. `map_values(x, ShiftedGain(...).apply)` still raises `` `fn` is a kernel, and a kernel is not a host argument `` at `src/krn/runtime/launcher.py:180` (#callable-binding, which is marked blocked). The method part works now: `Kernel.__get__` binds a struct kernel's receiver as `self`, so `Scale(factor=2.0).apply(x, out)` runs (`examples/working/668_dense_call_a_kernel_method_on_a_struct.py`). The sketch's `Gain.apply` returns a value, and an entry kernel that returns a value waits on #return-contract; `super().apply` in an override is not checked. `memory.empty` is also not exported at the root; `empty_like` is the current spelling.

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



## Expected result

- Input: map_values([2, 3], ShiftedGain(factor=2, shift=1).apply).
- Output: [5, 7]; factor and shift remain typed runtime fields, while the concrete method implementation specializes.

## Cases to preserve

- Check self calls and inherited override resolution; preserve both call-site and method-source diagnostics.
- Reject multiple inheritance, arbitrary descriptors and dynamic receiver layouts until their own contracts are admitted.
- Changing a runtime field must not freeze a stale value in compiled code.

## Hardware specialization

- Flatten receiver fields through the ordinary argument ABI rather than adding a device Python object model.
- A backend may inline or emit a legal helper; correctness does not require one mandatory strategy.

See [specialization](https://krn.dev/language/specialization/) for automatic choices, explicit constraints and admission checks.

## Sources

- [Python descriptors](https://docs.python.org/3.14/howto/descriptor.html)
- [Python callable types](https://typing.python.org/en/latest/spec/callables.html)

Implementation prerequisites: `callable-methods`, `callable-cache`, `return-allocation`.
