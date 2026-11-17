# Generic boundaries

A kernel is specialized on what its body folds, and a value keeps its declared kind when it folds. This page states which
parameters are compile-time, which are runtime, and what each refuses. The growth cap on specializations is not stated
here yet; see Open.

## Compile-time: part of the specialization key

- Element types from annotations (`Vector[f32]`, `T.i32`) and the rank of each tensor. A tile's shape is a capture-time
  constant, so an emitter never needs a shape at run time.
- `Const[int]`, `Const[float]` and `Const[bool]` parameters are folded into the body, and each value joins the key.
  - A `Const[int]` takes an int. A bool is not an int, and a float is refused.
  - A `Const[float]` takes a float, or an int that a float holds exactly. An int that a float would round is refused,
    naming the parameter (`krn/runtime/runtime.py`, `_fold`) or the struct field (`krn/compiler/capture.py`,
    `exact_float`).
  - A `Const[bool]` takes a bool.
- `@struct` fields typed `Const[X]` join the cache key and are not marshalled (`krn/frontend/records.py`).
- Any other `Const` element type is refused: `a typed constant belongs in a @struct field` (`krn/compiler/capture.py`,
  `scalar_param`).

## Runtime: marshalled at each launch

- A tensor's extents, element strides and element offset. These are ABI slots named `_n`, `_s` and `_off`
  (`krn/compiler/ir.py`, `TensorRef`).
- A scalar parameter without `Const`.
- A struct field without `Const`.

## Precision rule

A compile-time value is never rounded to fit a declared type. Where it cannot be held exactly, the call is refused and the
message names the parameter or the struct field: a launch parameter before capture (`_fold`), a struct field during it
(`Builder.exact_float`, `Builder.const_field`). Each `Const` value joins the specialization key, so a different value
compiles its own specialization.

## Open

- The growth cap: how many specializations one kernel may hold. This belongs to `#specialization-budget`, which round 3
  builds in another session (k18) and has not reported, so no cap is claimed here.
- The precision of a runtime scalar at the launch boundary is not stated here.
