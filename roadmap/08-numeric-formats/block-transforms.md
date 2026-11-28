## [ ] Block transforms {#block-transforms}
Gate: `x.fft[8]()` and `x.dct[8, 8]()` run one transform per block of a tile, fused with the surrounding chain, on CPU, Metal and CUDA, with accuracy measured against numpy and scipy.
Depends: #block-map-typing #block-map-lowering
Files: src/krn/frontend/blocks.py, src/krn/math/transforms.py, tests/math/test_block_transforms.py

### [ ] Block FFT {#block-fft}
Depends: #block-map-lowering #complex-arithmetic

### [ ] Block DCT {#block-dct}
Depends: #block-fft
