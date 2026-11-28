## [ ] Classes and Python features in kernels: one method rule {#object-model .research}
Depends: #type-system #python-next #ir-operation-functions
Refs: 393, 551, 552, 565, 566, 567, callable-kernels.md, type-system.md, python-3-15-16-and-typing-tools.md, ../03-compiler/ir-levels.md

### What exists {#object-model-today}
- **Reading.** Source through `inspect` and `ast` with names resolved in the caller's namespace (`compiler/source.py`, 806 lines), and annotations through `annotationlib` (`_internals/annotations.py`).
- **Admitted.** `@struct` (a frozen dataclass under `dataclass_transform`) with `Const[X]` fields that join the cache key, kernel methods, overriding, `super()`, a struct as a kernel parameter with a specialization a class (example 668), local closures (147), callable arguments (162, 720), `match` with capture-time patterns (140, 146), comprehensions (175), device exceptions with handlers (160, 161), type aliases and forward references (156).
- **Refused by name.** Recursion, `nonlocal`, a nested struct field, a bound method as a kernel argument, a decorator on a local `def`, a string pattern in `match`, `@=`.

### What others do {#object-model-survey}
| System | Classes in kernels | How a type is taught to the compiler |
|---|---|---|
| numba-cuda | none: no `jitclass` or `StructRef` in its tree | `overload`, `overload_method`, `overload_attribute`, `register_model`, `intrinsic` in `extending.py`: typing and lowering declared outside the compiler |
| Taichi | `ti.dataclass`; the transformer has no handler for a class definition | not read |
| Warp | `wp.struct` with typed and nested fields | not read |
| CuTe DSL | `native_struct` with annotated fields and `Constexpr[T]` | not read |
| cuTile | none public; `static_eval`, `static_iter`, `static_assert` for capture-time code | not read |
| Triton | none; `tl.constexpr` values | not read |

### The design {#object-model-design .contract}
1. **The method rule.** If Python would call a method, capture expands that method on the same receiver. So for a `@struct`: arithmetic and comparison operators (`__add__`, `__mul__`, `__matmul__`, `__neg__`, `__lt__`, with the reflected forms), indexing (`__getitem__`, `__setitem__`), calling (`__call__`), `len`, truth, a `property`, a `staticmethod` and a `classmethod`. Each is an ordinary kernel method and follows the rules a method follows today. A method becomes a function of the IR and is called (#ir-operation-functions), so recursion with a bounded depth can be weighed again once that exists.
2. **Contracts are abstract base classes, resolved at capture.** A kernel generic over `A: Activation`, where `Activation` is an ABC of structs with an abstract kernel method, compiles once for each concrete class it is launched with. There is no table of methods on the device and no call through a pointer. An abstract method reached at capture is refused, naming the class to pass. This is the house rule for contracts (an ABC, never a Protocol) applied inside kernels.

### The reflection the standard library gives, and what each replaces {#object-model-reflection}
| Tool (Python 3.14 unless noted) | Use in krn |
|---|---|
| `symtable` | Classifies every name of a function as local, free, global or cell. Replaces capture's own scope bookkeeping, and gives closures and comprehensions one answer. |
| `__closure__`, `inspect.getclosurevars` | The values a closure holds become capture-time constants in the key, as a module constant does under decision 3 of #schedule-plan. |
| `__type_params__`, `types.get_original_bases` | The parameters and bounds of a PEP 695 function or class, read for the specialization a concrete class. |
| `typing.get_overloads` | The `@overload` stubs of an operation as data. The typed forms a checker sees and the rows the compiler resolves then come from one place and cannot disagree. |

### Plan {#object-model-plan}
Each step is accepted by two or three working examples on both Mac devices and a card, as the acceptance rule of 2026-11-13 says.

#### [ ] O1. The method rule on structs {#object-methods}
**Do.** Operators, indexing, `__call__`, properties, static and class methods of a `@struct`. **Check.** Three examples: a dual number struct whose `__add__` and `__mul__` give a forward derivative of a polynomial, checked against the closed form; a callable struct passed as an activation; a struct with a property read in a loop. Each also shows one refusal by name.

#### [ ] O2. Contracts and richer values {#object-contracts}
**Do.** An ABC of structs with abstract kernel methods, a kernel generic over it, nested struct fields, enum members and `match` over them. **Check.** One kernel launched with three activation classes compiles three programs and a fourth launch of the first compiles none; passing the abstract class is refused by name.

#### [ ] O3. Reading through the standard library {#object-reflection}
**Do.** Name scopes from `symtable`, closure values as constants, typed forms from `get_overloads`. Behavior preserving. **Check.** The examples' IR is unchanged, and `compiler/source.py` and the scope code of capture are shorter.

#### [ ] O4. Declared lowering for methods and attributes {#object-extension}
**Do.** The operation decorators for a method and an attribute, with the tile and tensor handlers moved onto them. **Check.** No `method_<name>` or `call_<name>` handler remains on the builder; the fluent examples are unchanged.

#### [ ] O5. Later {#object-later .research}
Template strings for device print. Tagged unions of structs with `match` on the class. Structs as tensor elements. Bounded recursion.

### Decisions
Accepted by the owner on 2026-11-16 ("I agree to all points").
1. **The method rule as the one principle for classes in kernels.** Recommended.
2. **Static resolution only: a concrete class a specialization, no dispatch on the device.** Recommended. A union of structs chosen at run time stays research.
3. **O1 and O2 after L2 of #ir-levels**, since a method should be a function of the IR before more methods are admitted. Recommended.
