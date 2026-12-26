# AMD's and Intel's `expm1`, and AMD's `log1p`, turn -0.0 into +0.0

C (Annex F) and OpenCL C ask for `expm1(-0.0)` and `log1p(-0.0)` to return -0.0. Measured through krn on loki:

| Function | R9700, ocml of rocm-device-libs 7.2.4 | Arc Pro B70, compute runtime 26.44.40734.8 |
|---|---|---|
| `expm1` | +0.0 in 16, 32 and 64 bits | +0.0 in 64 bits, right in 16 and 32 |
| `log1p` | +0.0 in 64 bits, right in 16 and 32 | right |

Eleven more functions that keep a zero (`sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`, `asinh`, `atanh`, `cbrt`, `erf`,
`sqrt`) keep its sign on both. For a zero operand krn takes the operand times 0.0, not the call (`zero_sign_kept` in the
AMD and SPIR-V dialects); `test_a_function_that_keeps_a_zero_keeps_its_sign_on_every_device` holds it.

## State

Seen 2026-12-23. Next: a kernel without krn for each (the call to `__ocml_expm1_f32`, and `expm1` of a `double` in OpenCL
C), on the newest release of each library.
