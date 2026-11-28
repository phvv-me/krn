## [~] The examples are krn's benchmark {#benchmark-examples}

Owner decisions of 2026-11-08 and 2026-11-09 (CONTRIBUTING "Benchmark examples" rules 1 to 8). Hundreds of short examples, one per feature, each written in every language, show that krn is the shortest, simplest and most natural way to write these kernels at competitive speed. krn's losses are published beside its wins.

### [-] Folder layout {#benchmark-layout}
**Do.** Convert the examples to `NNN_group_what/` with `common.toml`, `_numpy.py`, `_krn.py`, one file per language (`_cuda.py`, `_cutile.py`, `_cute.py`, `_triton.py`, `_helion.py`, `_tilelang.py`, `_tilus.py`, `_mojo.mojo`, `_julia.jl`) and the references (`_torch.py`, `_jax.py`, `_cupy.py`, `_numba.py`). Each version is the best and shortest its language allows, upstream first.

### [ ] One example per feature {#benchmark-coverage}
**Do.** Every feature of #lang-ergonomics and #portable-intrinsics gets a short example in every language that can express it, and "unsupported" where it cannot.

### [-] Tables per machine {#benchmark-tables}
**Do.** Tables read from the lake, one per machine, with work and FLOPs columns. Depends: #bench-v1.
