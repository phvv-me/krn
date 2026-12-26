# LLVM's AMD backend rounds a float product to a half once, and drops the sign of a zero

LLVM 22.1.0 (llvmlite 0.50) turns a float product, sum or fused product that is rounded to a half into one
`v_fma_mixlo_f16`, with no fast-math flag asked for. `scaled.ll` at level 3 for `gfx1201`, and for every card with the
instruction (`gfx906`, `gfx1030`, `gfx1100`):

```
v_fma_mixlo_f16 v0, v0, s0, 0 op_sel_hi:[1,0,0]
```

Two things go wrong:

- the addend is +0.0, so a product of -0.0 becomes +0.0 (`-0.0 * 0.0174533`);
- the instruction rounds once, straight to the half, where the program rounds to a float and then to a half. On the
  R9700, 358 of 5,242,880 products and 283 of as many fused products differed from the two roundings, 80 of them zeros of
  the other sign. The RTX 3090 and the Arc Pro B70 differed in none.

Found 2026-12-23 while testing special functions: `deg2rad`, `rad2deg` and `gelu` of a half lost the sign of a zero. krn
writes `llvm.canonicalize.f32` between the operation and the rounding (`AMDGPU.halved`), which LLVM selects as
`v_mul_f32` and `v_cvt_f16_f32`. An arithmetic fence there stops LLVM (`llvm-amdgpu-fence-uniform`).

## State

Nothing to file, both are known upstream:

- the sign: llvm/llvm-project#214544, merged 2026-08-07 on `main` and not in 23.1.8, whose pattern still adds +0.0;
- the rounding: llvm/llvm-project#236759, open since 2026-10-29. It asks for the `contract` flag before the fold.

Drop the canonicalization when llvmlite carries an LLVM with both.
