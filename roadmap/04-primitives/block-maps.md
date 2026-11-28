## [~] Block maps {#block-maps}
Gate: Any fluent operation can take a block shape, `x.max[2, 2]()`, and run once per block of the tile instead of once per element, fused with the surrounding chain on the emulator and on CUDA through the cuda-python backend. Pooling, blockwise normalization and convolution are one call each, and a block that does not fit exactly is a compile error.
Depends: #fluent-method-steps #fluent-helper-binding
Files: src/krn/compiler/capture.py, src/krn/compiler/ir.py, src/krn/_internals/nvvm/, src/krn/frontend/memory.py, src/krn/frontend/blocks.py, tests/frontend/test_block_maps.py, examples/working/primitives/composition/

### [~] Template registry and syntax {#block-map-typing}
Depends: #block-map-contract #fluent-tile-typing

### [~] Reduction and normalization templates {#block-map-lowering}
Depends: #block-map-typing #fluent-helper-binding #reduce-native

### [~] Steps, dilation, shape steps and convolution {#block-map-slide}
Depends: #block-map-lowering #layout-ir-abi

### [~] User templates {#block-map-register}
Depends: #block-map-typing #callable-binding

### [!] Runtime-sized blocks {#block-map-runtime-sizes .research}
Depends: #block-map-slide

### [~] Block map examples {#block-map-examples}
Depends: #block-map-lowering #block-map-slide #block-map-register
