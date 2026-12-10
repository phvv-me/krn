# Pallas's Triton lowering: no `erf`, and `erf_inv` broken by `fmuladd`

Board 9 refuses Pallas's exact GELU (`L1_026_gelu`) because JAX's Pallas Triton lowering has no rule for `lax.erf`.
`repro.py` compiles one Pallas kernel of `lax.erf_inv` and one of `lax.erf` with the Triton backend. On a quarter
GH200 with jax and jaxlib 0.12.1 (the latest release, 2026-12-05), both fail, the same way in two runs (job 4393629):

```
erf_inv: NotImplementedError: Unimplemented primitive in Pallas Triton lowering: fmuladd. Please file an issue at https://github.com/jax-ml/jax/issues/new/choose.
erf: NotImplementedError: Unimplemented primitive in Pallas Triton lowering: erf. Please file an issue at https://github.com/jax-ml/jax/issues/new/choose.
```

[Outputs](../../../evidence/bench/checks-1205/gh200-pallas-erf/)

Two findings, read from JAX's main branch on 2026-12-05:

- **`erf` (a request).** `jax/_src/pallas/triton/lowering.py` registers no rule for `lax.erf_p`, while it lowers
  `erf_inv` and many other functions to libdevice (`__nv_nextafterf` and the like). libdevice's `__nv_erff` and
  `__nv_erf` would serve.
- **`erf_inv` (a regression).** Its Triton rule lowers `pallas_utils.erf_inv_lowering_helper`, which since JAX turned
  `jax_accurate_erf_inv` on by default (commit `1fc0c01400`, 2026-11-11) calls `lax.special.erf_inv_impl`. That
  evaluates its polynomials with `lax.polynomial`, which binds the `fmuladd` primitive added on 2026-11-04
  (`e4b8f8725f`). Mosaic's lowering has a rule for `fmuladd`; Triton's has none, so every Pallas Triton kernel that
  calls `erf_inv`, or anything else built on `lax.polynomial`, stopped compiling.

The extended `repro.py` shows each step alone, the same in two runs (job 4393657): `lax.fma` and `lax.fmuladd` fail
("Unimplemented primitive in Pallas Triton lowering: fma", and `fmuladd`), `lax.polynomial(x, (1.0, 5.0, 2.0))` fails
on `fmuladd`, as does `erf_inv`, while `erf_inv` with `jax_accurate_erf_inv` off compiles and equals XLA's result
exactly. [Outputs](../../../evidence/bench/checks-1205/gh200-pallas-erf2/)

The tracker had no issue on either (searched `fmuladd`, `fmuladd pallas`, `erf_inv pallas`, `pallas triton erf_inv`,
`accurate_erf_inv`, `pallas erf`, `Unimplemented primitive in Pallas Triton lowering`). Not filed: the owner sends
reports (upstream row T6). Two reports, one a regression (no Triton rule for `fma` and `fmuladd`, so `polynomial` and
the default `erf_inv` fail; `repro.py`'s first four cases and the last) and one a request (`erf`).

The leaderboard's refusal text in `tests/bench/L1_026_gelu/common.toml` still names JAX 0.12.0.1; it changes between
board 9's replicates, since the folder's manifest is in every version's resume key.
