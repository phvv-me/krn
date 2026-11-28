## [ ] Family template: the krn feature series {#family-features .contract}
Refs: ../coverage-program.md, elementwise.md

The template every competitor version of a krn correctness folder follows (#coverage-program, step H4). Folders: A1
(atomics), C1 to C4 (votes, shuffles, block handoff, grid sync, clusters), F1 to F9 (conversions, NaN, signed zero,
subnormals, integer division, wrap and widths, packed words, fp8, fp6 and fp4 codes), G2 (graph replay), H1 (hashes),
M1 to M3 (async copy, mbarrier, bulk copy), N2 to N5 (rounding modes, directed arithmetic, reduction repeatability,
fast-math bounds, libm accuracy), P1 (Philox), U1 (UTF-8).

### What a competitor computes
Each folder defines an exact output in `common.py` (or a closed form in its `common.toml`); the krn version reaches it
through one language feature. A competitor computes the same output by its own means and is judged on that output
alone: the folder measures the task, not the mechanism. Where the language has the folder's mechanism, the version uses
it and says so (Triton: `tl.atomic_add`, `tl.histogram`, inline PTX through `tl.inline_asm_elementwise` for a rounding
mode or a packed conversion, tensor descriptors for a bulk copy, `tl.randint4x` for Philox; torch: the library call
that does it, `torch.cuda.CUDAGraph` for G2). Where it has none, the version computes the output with its plain idiom
(a direct copy for M3, a gather from the partner block's rows for C4) and its docstring and `[provenance]` say which
mechanism it stands in for. A version that cannot produce the output at all on a target (no float6 type, no grid-wide
barrier) is a named refusal that says what is missing.

### The four competitors
- **`_torch.py`**: written first where the folder has none, as a torch user would compute the output (the closed form
  of `common.py` in torch ops, a library call where one exists); CUDA or MPS through `best_device()`.
- **`_triton.py`** and **`_helion.py`**: the elementwise template's flat form where the output is per element, the
  family template of the shape otherwise; the mechanism the language has, as above.
- **`torch_compile`**: derived.

### Checks before a version counts
Every row `correct` (these checks are exact or the folder's stated band) on the lane's card and at every size the folder
lists: `HOST=<card> /tmp/krn/c1/check_version.sh <lane> <folder> torch,torch_compile,triton,helion bench`. A folder with
only a small size has no timed regime; its rows are correctness evidence and the report says so. A refusal names the
mechanism and the target; it is never used for an output the language can compute another way.
