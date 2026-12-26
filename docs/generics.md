# Generic boundaries

A kernel is specialized on what its body folds, and a value keeps its declared kind when it folds. This page states which
parameters are compile-time, which are runtime, and what each refuses.

## Compile-time: part of the specialization key

- Element types from annotations (`Vector[f32]`, `T.i32`) and the rank of each tensor. A tile's shape is a capture-time
  constant, so an emitter never needs a shape at run time.
- `Const[int]`, `Const[float]` and `Const[bool]` parameters are folded into the body, and each value joins the key.
  - A `Const[int]` takes an int. A bool is not an int, and a float is refused.
  - A `Const[float]` takes a float, or an int that a float holds exactly. An int that a float would round is refused by the
    name of the parameter or the struct field.
  - A `Const[bool]` takes a bool.
- `@struct` fields typed `Const[X]` join the key and are not marshalled. Any other `Const` element type is refused.

## Runtime: marshalled at each launch

- A tensor's extents, element strides and element offset, as the ABI slots `_n`, `_s` and `_off`.
- A scalar parameter or a struct field without `Const`.

## Precision rule

A compile-time value is never rounded to fit a declared type. Where it cannot be held exactly, the call is refused and the
message names the parameter or the struct field. Each `Const` value joins the specialization key, so a different value
compiles its own specialization.
