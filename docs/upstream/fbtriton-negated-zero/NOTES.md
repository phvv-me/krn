# fbtriton 3.7.4: the negative of +0.0 is +0.0

`-x` compiles to `0 - x`, so the sign of a zero is lost, for half, bfloat16 and float32. IEEE 754 and stock Triton flip
the sign bit.

Run on a Jetson AGX Thor (`sm_110a`), 2026-12-24, twice each, for the inputs 0.0, -0.0, 1.0 and inf:

| Compiler | `-x` | PTX |
|---|---|---|
| fbtriton 3.7.4 | 0.0, 0.0, -1.0, -inf | a subtraction from zero |
| Triton 3.9.0 | -0.0, 0.0, -1.0, -inf | the sign bit flipped |

Three board folders fail under TLX for it and pass under stock Triton: `F2_nan_semantics`, `F9_fp4_pairs` and
`F9_fp6_codes`. Their rows stay failing.
