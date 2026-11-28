## [~] The type system: rank, element formats, storage classes and optional layout {#type-system}
Depends: #mixed-inputs
Refs: mixed-inputs.md, ein.md, ../08-numeric-formats/dot-precision.md, ../03-compiler/op-definitions.md

### The design
```python
type Rank = L[0, 1, 2, 3, 4, 5, 6, 7, 8]
type Element = Scalar | Format

### Layout: hidden by default, inspectable always, assertable on request
A function written once over `Matrix[E]` accepts `a`, `a.T`, a strided slice or a broadcast view, and runs efficiently by specializing on a **layout class** per argument (axis order, unit-stride axis, 16-byte alignment, divisibility of extents by 16, zero strides) that the launcher keys into its specialization cache. The tradeoffs of the three ways to do it:
| | Fully hidden (Triton) | Explicit layouts (CuTe) | krn: hidden, inspectable, assertable |
|---|---|---|---|
| Writing a kernel | Index with strides; the compiler picks tile layouts | Compose shape and stride algebra by hand | Index naturally; tile layouts compiler-owned |
| Control | Little; heuristics decide, surprises are silent | Total | Assertions (`RowMajor`, `Aligned[16]`) and, later, an expert layout interface |

### Checked prototype (2026-11-12, ty 0.0.100)
A stub module with `Tensor[E: Element, R: Rank = Rank]`, `Tile`, `NM[E, P]`, `CSR`, the aliases and `Annotated[Matrix[f32], Axes("m", "k")]` type-checks as designed: `a.T @ b` and rank-polymorphic `exp` are accepted; `Tensor[f32, Literal[9]]`, `Tensor[str, ...]`, a float32 by float16 `@` and a vector by matrix `@` are rejected; int literals as type arguments are invalid (hence the aliases and pattern markers). pyrefly accepts the module and does not flag the bad cases (it checks bounds less strictly): ty is the stricter gate. The prototype lives in the session scratch (`/tmp/krn/typeproto/proto.py`) and is the first test of the migration.

### Migration
1. A prototype branch of the types only: `Tensor[E, R]` and `Tile[E, R]` in `frontend/tensor.py`, `tile.py`, `memory.py` (the `QTile` fold), the rank aliases, with every `*S`, `*tuple[int, ...]` and `_shape` variance workaround replaced; the captured IR of the 76 working examples must stay identical (the IR snapshot tool).
2. The element family: `Format` base class and the first formats; `QTile` folded into `Tile`; the quantization examples (F1 and F2) rerun on the cards.
3. The storage classes (`NM`, `CSR`) with their first rows (#mixed-inputs).
4. The layout class in the launcher's specialization key, `x.layout`, the `Annotated` assertions read through `annotationlib`, the named errors.
5. Named axes in `Annotated` and the capture's shape check (shared with `.ein`).

### Spelling (owner, 2026-11-12)
`from typing import Literal as L` is the one sanctioned alias, so the ranks read `Tensor[E, L[3]]`, `type Matrix[E] = Tensor[E, L[2]]` and `type Rank = L[0, 1, 2, 3, 4, 5, 6, 7, 8]`. ty resolves the alias as `Literal` (checked: `L[9]` is rejected against the `Rank` bound). Pattern markers for `NM` can use it too: `NM[E, L[2], L[4]]` is valid where `N2M4` would be a marker class, so either spelling is available when the rows are written.

### Decisions of the second pass (owner approved all, 2026-11-12)
1. **Rank arithmetic.** A literal rank cannot compute `R - 1` or `R + 1`. Rank-changing operations (`sum(axis)`, `unsqueeze`, `matmul`, indexing out a scalar) are overloads on the literal ranks where the result is exact and simple, and return the default `Rank` (unknown) elsewhere; each operation left unknown is listed in the migration report, never guessed.
2. **One mechanism for static facts.** A `Const` extent and a named axis in `Annotated` are one idea, a fact about an extent that the capture knows before the kernel runs. A `Tile[f32, L[2]]` of 128 by 64 takes its register layout from the checked extents, and a dynamic extent stays a runtime value.
3. **Scale placement belongs to the format.** Where the scales of `mx4` and `nv4` sit (separate tensor, one per block along the last axis, the swizzled 128 by 4 tile that `mma.block_scale` and block-scaled cuBLASLt read) is stated once in the `Format` class, not in `block_scaling.py` and `precision.py` separately.

### Option groups and callable forms (typing spec, Callables chapter; owner idea 2026-11-12)
The chapter (https://typing.python.org/en/latest/spec/callables.html) offers four tools that fit krn's API:
- **Typed keyword groups: `**options: Unpack[TypedDict]` (PEP 692).** The keyword options that recur across operations (`axis`, `keepdims`, `Acc=`, `D=`, `precision=`) become named groups defined once: `ReduceOptions` for `sum`, `max`, `min`, `mean`, `prod` on `Tile`, `Tensor` and the host library, `DotOptions` (`Acc`, `D`, `precision`) for `dot` and `matmul`. Groups extend each other by TypedDict inheritance, which is the "subgroup" relation: `SparseDotOptions(DotOptions)` adds the pattern for `NM` products, and a function that accepts `DotOptions` accepts a `SparseDotOptions` by the spec's assignability rules. Items are `NotRequired` (the defaults stay the exact, contract-following ones), values are `Literal` where closed (`precision: L["exact", "tf32", "emulated"]`), the group is a single place for the docstring of each option, and an unknown or misspelled option is a checker error instead of a late capture error. Checked with ty: a bad `precision` literal and a positional use of a keyword-only option are rejected, an option from another group is rejected, and an inherited group adds its items. DRY with the rule that correct behavior is never an opt-in flag: these are the knobs two callers genuinely need.

### Tried and not adopted yet: the shape as a type list, `Tensor[E, [M, K]]` (owner idea, 2026-11-12)
The owner asked for the `Callable[[x, y], z]` spelling: a list of types for the dimensions. PEP 612 allows exactly that for a class parameterized by a `ParamSpec` (`class Tensor[E: Scalar, **S]`, used as `Tensor[f32, [M, K]]`), with `...` for any shape and `Concatenate[Batch, R]` for a leading prefix. Checked with ty 0.0.101 on a prototype (`/tmp/krn/typeproto/plist.py`):
- Works: the list parses; entries may be type variables, so `matmul(a: Tensor[E, [M, K]], b: Tensor[E, [K, N]]) -> Tensor[E, [M, N]]` infers the result dimensions from named-axis arguments (`Tensor[f32, (m, n)]`), `transpose` swaps them, `Tensor[f32, ...]` is the gradual any-shape form, and the element bound still rejects `Tensor[str, [int]]`.

### [~] Scalar bounds are the number sets {#scalar-number-sets}
Depends: #type-system #tooling-type-debt
**Owner, 2026-11-16: "We should only use these math like symbols if possible from now on for scalar. Let's do this as soon as you can, using N, Z, R, C, etc with mathematical correctness accordingly to the supported function."** It follows the same day's question about `F | float` parameters ("Can't we just use the T: R (Real) for these types?").
