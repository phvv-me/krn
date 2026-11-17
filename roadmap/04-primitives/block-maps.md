## [~] Block maps {#block-maps}
Gate: Any fluent operation can take a block shape, `x.max[2, 2]()`, and run once per block of the tile instead of once per element, fused with the surrounding chain on the emulator and on CUDA through the cuda-python backend. Pooling, blockwise normalization and convolution are one call each, and a block that does not fit exactly is a compile error.
Depends: #fluent-method-steps #fluent-helper-binding
Files: src/krn/compiler/capture.py, src/krn/compiler/ir.py, src/krn/_internals/nvvm/, src/krn/frontend/memory.py, src/krn/frontend/blocks.py, tests/frontend/test_block_maps.py, examples/working/primitives/composition/

A subscript after an operation's name gives the block it works on. With no subscript, the block is one element.

**Templates.** Every named operation is a block template, written once over a `Tile[T, *B]`, and the subscript chooses `B`:
- `x.max[2, 2]()` is 2×2 max pooling;
- `x.mean[2, 2]()` is average pooling;
- `x.softmax[1, 8]()` normalizes every 8-element block of a row;
- `x.map[2, 2](f)` uses the same mechanism with the user's function;
- advanced templates register the same way: convolution here, per-block linear algebra in #block-linalg, per-block FFT in #block-transforms.

**Result shape follows the template.**
- A reduction template (`max`, `min`, `sum`, `prod`, `mean`, `norm`, `logsumexp`) gives one element per block, so the output shrinks by the block shape.
- A shape-keeping template (`softmax`, `log_softmax`, normalization, a blockwise transform, `inv`) keeps the tile's shape.
- A template that changes shape (an SVD returning factors) states its result type.

**The window spec.**
- The subscript gives the block size.
- Two optional call keywords follow PyTorch's `unfold` and `MaxPool2d` and JAX's `reduce_window`:
  - `step` is the distance between block starts; it defaults to the size, so blocks don't overlap;
  - `dilation` is the spacing inside a block; it defaults to 1.
- `x.max[3, 3](step=1)` slides the window, and `slide[3, 3]` is its short form.

**Exact fit or a compile error.** Windows must tile the axis exactly: `(n − dilation·(size − 1) − 1)` must be a multiple of `step`, which for non-overlapping blocks means the size divides the extent. A 9×9 tile with `max[2, 2]` raises "2 does not divide 9 on axis 0", and nothing is floored, padded or dropped silently. To make it fit, the user adds an explicit step first:
- `pad[...]`: `x.pad[0, 1](-inf).max[2, 2]()` pads one row and column to 10×10;
- slicing, `reshape`, or `unfold`.

**Flexible sizes.** A size may be an integer or a float fraction of the tile's extent: `x.max[1/2, 1/2]()` on an 8×256 tile is a 4×128 block. A `Fraction` also works, since it is a number. Sizes resolve at capture against the tile's constant shape. A fraction whose product with the extent is not a whole number is a compile error naming the axis, for example "1/3 of 8 is not a whole block". Fractions of runtime extents are #block-map-runtime-sizes.

**Explicit shape steps.**
- `pad[before, after](value)`: padding with a stated value, as in `torch.nn.functional.pad`.
- `reshape[...]`.
- `unfold[size](step=...)`: the windows as a new axis, as in `torch.Tensor.unfold`.
- `repeat[2, 2]`: nearest-neighbor upsampling, the inverse of pooling. `x - x.mean[2, 2]().repeat[2, 2]()` centers every block.

**In place.** Underscore twins exist where the result has the receiver's shape: `x.softmax_[1, 8]()`, `x.map_[2, 2](f)`. A shrinking or growing template has no in-place form, so `x.max_[2, 2]()` is a compile error naming the shape change.

**Fusion and errors.** A block step fuses with the steps before and after it, as in #fluent-chains. Anything impossible is a compile error naming the step:
- a block that does not fit;
- a non-integral fraction;
- a runtime block size;
- a block beyond the target's per-thread or shared-memory budget;
- a template that is not admitted for the dtype.

```python
@kernel
def pool(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    out[block.tile(4), slice(0, 128)] = x[block.tile(8), slice(0, 256)].max[2, 2]()     # 2x2 max pooling
    # x[...].max[1/2, 1/2]() instead takes the max of each half: four 4x128 blocks, one value each

@kernel
def blur(x: Matrix[T.f32], w: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    out[block.tile(8), slice(0, 256)] = x[block.tile(8), slice(0, 256)].pad[1, 1](0.0).conv[3, 3](w)   # same-size 3x3

@kernel
def center(x: Matrix[T.f32]) -> None:
    x[block.tile(4), slice(0, 256)].map_[2, 2](lambda b: b - b.mean())                    # blockwise, in place
```

### [x] Block template contract {#block-map-contract .contract}

**Do.** Fix the semantics of `x.op[size](..., step=, dilation=)`:
- block order is row-major over the blocks;
- each block is a `Tile[T, *size]` view, never a copy unless named;
- the result-shape rule of each template kind (reduction, shape-keeping, declared);
- dtype comes from the template;
- exact fit: `(n − dilation·(size − 1) − 1) % step == 0` on every axis, otherwise a compile error that suggests `pad`, slicing, `reshape` or `unfold`;
- sizes are integers or float or `Fraction` shares of the extent, resolved at capture, and must give whole blocks;
- at a tensor's ragged edge, blocks see invalid lanes, which a reduction ignores (#num-decision-padded-rows) and a shape-keeping template leaves unwritten;
- `pad`, `reshape`, `unfold` and `repeat` are ordinary shape steps;
- in-place twins exist only for shape-keeping templates.

Write the contract by checking each rule against `torch.Tensor.unfold`, `torch.nn.MaxPool2d`, `torch.nn.Unfold`, `torch.nn.functional.pad` and `jax.lax.reduce_window`. Note where krn deliberately differs: it refuses where PyTorch floors.

**Needs.** #fluent-decision-whole-tile; views from #layout-ir-abi; #num-decision-padded-rows.

**Deliver.** The contract in this feature's summary; a language-guide page draft (`language/blocks.md` for krn.dev later).

**Check.** Every example in #block-map-examples has its result shape and dtype stated by the contract. Failure case: an example the contract leaves ambiguous is a defect in the contract, fixed before #block-map-typing starts.

### [~] Template registry and syntax {#block-map-typing}
Depends: #block-map-contract #fluent-tile-typing

**Do.**
- Capture `x.op[s0, s1](...)` and `x.op_[s0, s1](...)` for every registered template: a subscript of the method name, then a call.
- Subscripts accept constant integers and constant float or `Fraction` shares, resolved at capture to integer block sizes; call keywords carry `step` and `dilation`.
- One registry in `frontend/blocks.py` declares each template once: its name, its kind, its block parameter `B`, its body as a krn helper over `Tile[T, *B]`, and its admitted dtypes. `map` is the template whose body is the user's function.
- Each template's method is declared by hand in `frontend/tile.py` and `frontend/tensor.py` beside its registry entry (no generator, #fluent-decision-handwritten), so a checker sees `x.max[2, 2]()` as `Tile[T, 4, 128]` for an 8×256 tile.
- Python's checkers cannot do shape arithmetic, so a stub types a fractional or stepped result with unknown extents (`Tile[T, *tuple[int, ...]]`). Capture still computes the exact shape and reports it in errors and in `explain`.

**Needs.** `capture.py` method dispatch and `Builder.method_map` (#fluent-method-steps); `frontend/memory.py` `Tile`; `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`.

**Deliver.**
- `frontend/blocks.py` with the registry;
- capture of block subscripts;
- the hand-written declarations in `frontend/tile.py` and `frontend/tensor.py`;
- `tests/frontend/test_block_maps.py` (syntax, typing, refusals);
- typing fixtures beside #fluent-tile-typing.

**Check.**
- ty and pyrefly accept `x.max[2, 2]()` as `Tile[T.f32, 4, 128]` from `Tile[T.f32, 8, 256]`.
- `x.max[1/2, 1/2]()` captures as 4×128 blocks.
- Failure cases:
  - `x.max[3, 2]()` raises "3 does not divide 8 on axis 0: pad, slice, reshape or unfold first";
  - `x.max[1/3, 1/2]()` raises "1/3 of 8 is not a whole block on axis 0";
  - `x.max[n, 2]()` with a runtime `n` raises "block shape must be constant";
  - `x.max_[2, 2]()` raises "max[2, 2] shrinks the tile, so it has no in-place form".

### [~] Reduction and normalization templates {#block-map-lowering}
Depends: #block-map-typing #fluent-helper-binding #reduce-native

**Do.** Register and lower the first templates:
- the reductions `max`, `min`, `sum`, `prod`, `mean`, `norm` and `logsumexp`, one element per block;
- the normalizations `softmax` and `log_softmax`, which keep the shape;
- generic `map`.

A small block is a small unrolled loop inside the element loop, with no buffer, so it fuses with its neighbors. A block beyond the target's per-thread budget (registers on NVIDIA, threadgroup memory on Apple) is staged once in shared memory, or refused with the budget named.

**Needs.** The element loop and value access of the NVVM printer (#nvvm-printer); its reduction lowering (#nvvm-collectives); `facts/targets.py` for budgets; `validity.py` for ragged edges; the accumulator rules of #acc-defaults.

**Deliver.** IR and lowering for blocked templates on the llvmlite CPU backend, the Apple GPU backend (Mojo) and the cuda-python backend; the emulator path; tests.

**Check.**
- `x.max[2, 2]()` on an 8×256 f32 tile equals numpy `x.reshape(4, 2, 128, 2).max(axis=(1, 3))` bit for bit on the CPU backend, the Apple GPU backend (Mojo) and CUDA, with no buffer for that step in the generated LLVM IR.
- `x.softmax[1, 8]()` equals numpy per 8-element block, within the softmax tolerance of #acc-defaults.
- Failure case: a 64×64 block on Apple raises the threadgroup-memory budget error naming 32 KB.

### [~] Steps, dilation, shape steps and convolution {#block-map-slide}
Depends: #block-map-lowering #layout-ir-abi

**Do.**
- Lower `step` (overlap when smaller than the size) and `dilation`, with the exact-fit rule.
- Add `x.slide[k0, k1]`, the short form for `step=1`.
- Add the named sliding template `x.conv[k0, k1](w)`: a weighted sum over each window, valid only, with `w` a `Tile[T, k0, k1]` or a matrix argument.
- Add the shape steps `pad[before, after](value)`, `reshape[...]`, `unfold[size](step=...)` and `repeat[...]`.
- Overlapping windows read neighbors through the tile's halo, which the load includes.

**Needs.** #block-map-contract; the staging rules of shared tensors (#memory-shared-life); the load lowering of the NVVM printer (#nvvm-printer); #num-fma for the multiply-add order in `conv`.

**Deliver.** Capture, typing and lowering for `step`, `dilation`, `slide`, `conv`, `pad`, `reshape`, `unfold` and `repeat`; tests.

**Check.**
- `x.slide[3, 3].mean()` on a 10×10 tile gives 8×8, equal to numpy `sliding_window_view(x, (3, 3)).mean(axis=(2, 3))`.
- `x.pad[1, 1](0.0).conv[3, 3](w)` equals `scipy.signal.correlate2d(x, w, mode="same")` within one rounding per term on every backend.
- On a 9×9 tile, `x.pad[0, 1](-inf).max[2, 2]()` gives 5×5, equal to `torch.nn.functional.max_pool2d(ceil_mode=True)`.
- `x.max[3, 3](step=2, dilation=2)` on a 9×9 tile matches `max_pool2d(kernel_size=3, stride=2, dilation=2)`.
- `x.mean[2, 2]().repeat[2, 2]()` equals numpy `repeat` on both axes.
- `x.unfold[4](step=2)` equals `torch.Tensor.unfold(-1, 4, 2)`.
- Failure case: `x.max[2, 2]()` on a 9×9 tile raises "2 does not divide 9 on axis 0: pad, slice, reshape or unfold first".

### [~] User templates {#block-map-register}
Depends: #block-map-typing #callable-binding

**Do.** Let a user register a block template, so a custom block operation reads like a built-in.
- The decorator is `@block_op(kind="reduce")` (Proposed name) on a helper over `Tile[T, *B]`.
- The template becomes `x.<name>[...]()` in kernels of the same module and of modules that import it.
- The registry rejects a name that collides with a built-in, naming both.

**Needs.** The registry in `frontend/blocks.py`; capture's module resolution; #callable-binding.

**Deliver.** The decorator; capture of user templates; tests; a short guide section.

**Check.** A user `range_` template (max minus min) registered with `@block_op(kind="reduce")` gives the same bits as `x.map[2, 2](lambda b: b.max() - b.min())`. Failure case: registering `max` raises "max is a built-in block template".

Triage, 2026-11-12: reopened, not built. No block_op anywhere in src, tests or examples; BLOCK_TEMPLATES (frontend/blocks.py:28) is a fixed table with no registration path.

State, 2026-11-13: `@block_op(kind=...)` registers a user block template (`frontend/blocks.py`; example 530).

### [!] Runtime-sized blocks {#block-map-runtime-sizes .research}
Depends: #block-map-slide

**Do.** Decide whether block sizes may follow runtime extents (a fraction of a dynamic tensor dimension, or a size passed as a kernel argument). Admit them only for templates whose lowering is a runtime loop (the reductions), with the per-thread budget and the exact-fit rule checked at launch instead of at capture. If yes, build it; if no, record why.

**Needs.** The launch planner of #outputs and #launch-1; the budget facts of `facts/targets.py`; #block-map-lowering.

**Deliver.** A short note with the decision; the measured cost of a runtime-sized reduction against a constant one on the M4 Pro and the RTX 5080; the tasks to build it if the answer is yes.

**Check.** The note gives the measured ratio and the launch-time refusal for a runtime size that does not fit or exceeds the budget. Failure case: if runtime sizes cannot be bounded before launch, the verdict says so and sizes stay static-only.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): block sizes are static per specialization; runtime block sizes are refused by name.

### [~] Block map examples {#block-map-examples}
Depends: #block-map-lowering #block-map-slide #block-map-register

**Do.** Write six small runnable examples, each checked against numpy, scipy or torch:
- 2×2 max pooling (`x.max[2, 2]()`);
- average pooling by halves (`x.mean[1/2, 1/2]()`);
- 2×2×2 pooling on a rank-3 tile;
- blockwise softmax (`x.softmax[1, 8]()`);
- a same-size 3×3 convolution (`x.pad[1, 1](0.0).conv[3, 3](w)`);
- in-place blockwise centering (`x.map_[2, 2](lambda b: b - b.mean())`).

**Needs.** The tasks above; #example-case-contract.

**Deliver.** Files in the composition topic folder (named by #tooling-example-folders), plus README rows.

**Check.** `mb proc timeout 900 mb run --env krn krn-test -- tests/examples -k block` passes on CPU, and `mb proc timeout 900 mb run --env krn krn-hardware -- -k "block and metal"` passes on the Mac. Failure case: a non-fitting block prints its compile error as the example's documented refusal.

### [x] Decided: Window defaults {#block-decision-window-defaults .decision}

The rules:
- `step` equals the size, so blocks don't overlap;
- `dilation` is 1;
- a block that does not fit exactly is always a compile error. There is no remainder or edge option: the user pads, slices, reshapes or unfolds first;
- sizes are integers or float or `Fraction` shares of the extent (`[1/2, 1/2]`), resolved at capture; a non-integral result is a compile error;
- convolution is valid-only.

Decided by the owner on 2026-11-05.

### [x] Decided: Block shapes on operations {#block-decision-named-templates .decision}

The block shape is a subscript on any named operation (`x.max[2, 2]()`), and `map[...]` is the same mechanism with a user function. Named operations are block templates declared once in one registry, and users can register their own. Taken by the manager on 2026-11-05 from the owner's description; reversible at the milestone review.
