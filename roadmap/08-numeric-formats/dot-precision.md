## [ ] Dot precision modes: exact, TF32 and emulated wider precision {#dot-precision}
Refs: ../01-language/math-semantics.md, ../03-compiler/op-definitions.md

Owner idea, 2026-11-11: a TF32 mode in krn, and "a general solution" for the tensor-core precisions the new parts add (the owner named a TF64 on Vera Rubin).

### What the hardware has (checked 2026-11-11)
- TF32 (a 19-bit input format: 8 exponent bits, 10 mantissa bits, accumulated in float32): NVIDIA Ampere and newer; other vendors name theirs (AMD XF32 on MI300, Intel XMX TF32).
- Rubin and Blackwell do not document a `TF64` format. What exists is FP64 emulation on low-precision tensor cores: the Ozaki scheme splits float64 operands into INT8 or FP8 slices and recombines the exact slice products (cuBLAS exposes it as an emulated compute mode; Rubin's native FP64 is about 33 TFLOP/s, so emulation is the route to more). Accuracy depends on the number of slices. Blackwell and Rubin also emulate FP32 from bf16 splits. So "tf64" is a user-facing name for an emulated mode, not a number format; the contract must say so.

### The contract
One axis, `precision`, on `dot`/`matmul` and the tile `dot`, per call (a keyword, never global state), with these modes, each a row of the operation table keyed by target, architecture and dtype the way reproducibility modes are (`minimum=`, `requires=`; a mode a target lacks is refused by name, with the target, the reason and the alternative):
- `exact` (the default): IEEE float32 multiply-add, two roundings unless `fma` is named; what krn does today (the Triton comparison sets `input_precision="ieee"` to match).
- `tf32`: inputs rounded to the TF32 format, float32 accumulate; NVIDIA Ampere and newer, AMD and Intel by their equivalents; refused on Apple.
- `emulated`: float32 or float64 results from lower-precision slices (bf16 splits for float32, the Ozaki scheme on INT8 or FP8 slices for float64), with a stated slice count or an error bound; NVIDIA Blackwell and Rubin through the library route first.
`Acc=` and `D=` keep their roles (the accumulator and the result type); `precision` names how the products are formed. The result carries its mode in the receipt, and a benchmark names it in `[strictness]` (examples/kernelbench GEMMs). Where a mode changes results, the oracle's tolerance is stated for that mode, never loosened silently.

### Order
1. `tf32` on NVIDIA: the row, the refusal text on Apple and CPU targets, a benchmark pair (L1_001 `exact` against `tf32`, with Triton's `ieee` and `tf32` beside it).
2. `emulated` float32 through bf16 splits, then float64 through the library route once a Blackwell or Rubin card is owned.
3. The same axis for the quantized and block-scaled dots (#narrow-formats), so one parameter covers them.

### Built (2026-11-12)
`precision` is the existing `Compute` of `lib.matmul` (`EXACT` default, `STRICT`, `TF32`, `EMULATED`; the old `NATIVE` was renamed `EXACT`; strings accepted). Float64 `EMULATED` sets cuBLASLt's emulation descriptor (eager strategy, dynamic mantissa, or fixed bits through `LibOptions(mantissa_bits=N)`) and declines any algorithm without emulation support; Apple and pre-Ampere refuse by name; the receipt names the compute type, strategy, mantissa mode and cuBLASLt build (cuBLAS exposes mantissa bits, not slice counts). Measured on the RTX 4090: 2048^3 emulated 2.10 ms (8.2 TFLOP/s) against torch native FP64 14.3 ms (1.2 TFLOP/s), 6.8x, max absolute error 3.4e-13; 4096^3 dynamic 9.91 ms against native 113.9 ms, 11.5x, relative error 1.8e-16 (fixed 40 bits misses 1e-12, 48 passes). nvmath's emulated matmul measures the same (2.20 ms). The RTX 3090 run waits on crimson's disk: the install of `krn-interop` there would leave 22.3 GiB free, under mainboard's 30 GiB floor, so about 7.7 GiB must be freed first (owner decision, crimson also serves AIZK).
