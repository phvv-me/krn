## [~] Block maps {#block-maps}
Gate: Any fluent operation can take a block shape, `x.max[2, 2]()`, and run once per block of the tile instead of once per element, fused with the surrounding chain on the emulator and on CUDA through the cuda-python backend. Pooling, blockwise normalization and convolution are one call each, and a block that does not fit exactly is a compile error.
Depends: #fluent-method-steps #fluent-helper-binding
Files: src/krn/compiler/capture.py, src/krn/compiler/ir.py, src/krn/_internals/nvvm/, src/krn/frontend/memory.py, src/krn/frontend/blocks.py, tests/frontend/test_block_maps.py, examples/working/primitives/composition/

### [x] Block template contract {#block-map-contract .contract}

**Do.** Fix the semantics of `x.op[size](..., step=, dilation=)`:
- block order is row-major over the blocks;
- each block is a `Tile[T, *size]` view, never a copy unless named;
- the result-shape rule of each template kind (reduction, shape-keeping, declared);
- dtype comes from the template;
- exact fit: `(n − dilation·(size − 1) − 1) % step == 0` on every axis, otherwise a compile error that suggests `pad`, slicing, `reshape` or `unfold`;
- sizes are integers or float or `Fraction` shares of the extent, resolved at capture, and must give whole blocks;
- at a tensor's ragged edge, blocks see invalid lanes, which a reduction ignores (#num-decision-padded-rows) and a shape-keeping template leaves unwritten;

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

### [x] Decided: Window defaults {#block-decision-window-defaults .decision}

The rules:
- `step` equals the size, so blocks don't overlap;
- `dilation` is 1;
- a block that does not fit exactly is always a compile error. There is no remainder or edge option: the user pads, slices, reshapes or unfolds first;
- sizes are integers or float or `Fraction` shares of the extent (`[1/2, 1/2]`), resolved at capture; a non-integral result is a compile error;
- convolution is valid-only.

### [x] Decided: Block shapes on operations {#block-decision-named-templates .decision}

The block shape is a subscript on any named operation (`x.max[2, 2]()`), and `map[...]` is the same mechanism with a user function. Named operations are block templates declared once in one registry, and users can register their own. Taken by the manager on 2026-11-05 from the owner's description; reversible at the milestone review.
