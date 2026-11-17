## [ ] Block transforms {#block-transforms}
Gate: `x.fft[8]()` and `x.dct[8, 8]()` run one transform per block of a tile, fused with the surrounding chain, on CPU, Metal and CUDA, with accuracy measured against numpy and scipy.
Depends: #block-map-typing #block-map-lowering
Files: src/krn/frontend/blocks.py, src/krn/math/transforms.py, tests/math/test_block_transforms.py

Per-block transforms are common building blocks: JPEG-style 8×8 DCTs, short FFTs in spectral filters, windowed FFTs in audio. Each registers as a shape-keeping block template over a power-of-two size, written once in krn as radix-2 or radix-4 butterflies over a `Tile`. A non-power-of-two size, or a block beyond the target's budget, is refused with the reason named.

### [ ] Block FFT {#block-fft}
Depends: #block-map-lowering #complex-arithmetic

**Do.** Register `fft[n]()` and `ifft[n]()` for n in {2, 4, …, 64} along the last axis. They take complex input, or real input promoted to complex. Proposed: `rfft[n]()` for real input with a half-length result, declared as such.

**Needs.** Complex primitives (#complex-arithmetic); the template registry; `numpy.fft` as the oracle.

**Deliver.** Templates in `src/krn/math/transforms.py`, registered in `frontend/blocks.py`, and tests.

**Check.** `x.fft[8]()` matches `numpy.fft.fft` per block within 4·n·eps relative error in f32 on every backend, and `ifft(fft(x))` returns `x` within the same bound. Failure case: `x.fft[6]()` raises "fft block size 6 is not a power of two".

### [ ] Block DCT {#block-dct}
Depends: #block-fft

**Do.** Register `dct[n, n]()` and `idct[n, n]()` (type II and III, orthonormal) over square power-of-two blocks, computed as separable 1-D transforms.

**Needs.** #block-fft; `scipy.fft.dctn` as the oracle.

**Deliver.** Templates and tests, plus one 8×8 JPEG-style round-trip example.

**Check.** `x.dct[8, 8]()` matches `scipy.fft.dctn(..., norm="ortho")` per block within 8·eps relative error in f32 on every backend. Failure case: a non-square block raises naming the shape.
