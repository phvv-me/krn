## [ ] Family template: elementwise {#family-elementwise .contract}
Refs: ../coverage-program.md

The template every version of an elementwise example follows (#coverage-program, step H4). Folders: E1 (17: acos,
asin, atan, cos, cosh, erf, exp, exp2, expm1, floor, log, log1p, log2, sin, sinh, sqrt, tan), E2 (12: digamma, erfc,
erfinv, expit, gamma, gammaln, i0, i0e, i1, j0, j1, ndtr), the L1 activations (19 to 22, 25, 27 to 32, 88), GM_01
vector add and GM_04 grayscale.

### What every version holds
Only its algorithm. The number types and devices come from `kbench.tensors`: `best_device()`, `hold(a, device)`,
`to_numpy(t)`, and `Codec(device)` for a version that decodes float8 or float4 to compute in float32. No version
defines its own device or dtype helpers. A version calls `bench(fn)(...)` once, with no synchronize and no allocation
outside what the call itself needs; the harness synchronizes. `torch_compile` has no file: kbench derives it from
`_torch.py` (`kbench.derive`).

### The four competitors
- **`_torch.py`**: the library call (`torch.exp`, `torch.special.gammaln`, `F.selu`), as KernelBench's reference
  module writes it; CUDA or MPS through `best_device()`.
- **`_triton.py`**: the vector-add kernel of the Triton tutorial (`python/tutorials/01-vector-add.py`) with the body
  replaced: a flat 1-D grid of `triton.cdiv(n, BLOCK)` programs over the flattened tensor, `BLOCK = 1024`, offsets in
  int64 (`tl.program_id(0).to(tl.int64) * BLOCK`), a bounds mask. Math functions from `tl` where they exist, else
  libdevice through `triton.language.extra.cuda.libdevice` (`erfinv`, `lgamma`, `tgamma`, `j0`, `j1`, `cyl_bessel_i0`,
  `cyl_bessel_i1`, `normcdf`, `expm1`, `log1p`, ...), each in float32. A function libdevice lacks (digamma) is written
  from a cited series or recurrence, or refused by name if no accurate form fits.
- **`_helion.py`**: the flat elementwise form of Helion's `examples/add.py`: one `hl.tile` over the flattened size,
  a fixed `helion.Config(block_sizes=[...])`, `_triton_config_enable_fp_fusion=False`, the body in torch ops Helion
  lowers. An op Helion cannot lower is a named refusal with Helion's own error.
- **`torch_compile`**: derived; nothing to write.

Cite the reference each file follows in its docstring, with a revision where it is a repository file, and record the
same in `common.toml` under `[provenance.<language>]` (source, path, revision, license, adapted, strictness).

### Checks before a version counts
Every row `correct` on its card, at small and at the timed size, in every number type the folder lists in `[types]`
for that language: `HOST=<card> /tmp/krn/c1/check_version.sh <lane> <folder> torch,torch_compile,triton,helion bench`.
A `loose` row means the version is less accurate than the folder's ulp band: fix it (libdevice's accurate form, a
float64 step) rather than widening the band. A version is also checked to time within the 3 s run bound at the timed
size; one that cannot is slow for a reason to report, never trimmed to pass.

### Pitfalls seen so far
- Helion does not clamp a fixed block to a short dimension: tile flat so no row length leaves lanes idle.
- Triton fp8 (`fp8e4nv`) needs sm_89 or newer: wrap the call in `NamedRefusal.triton_fp8(CompilationError)`.
- A math function's float32 form in libdevice may differ from torch's by a few ulp; the folder's `ulp` states the band.
