# krn

Write GPU kernels in typed Python. Run the same algorithm on different devices, inspect
the compiler's choices and specialize a step when the hardware calls for it.

This checkout targets **0.0.2, experimental**. It supports Python 3.14 on macOS and Linux.
Published wheels can differ from this tree.

## First kernel

Save this as a Python file. krn captures the source at compile time.

```python
import numpy as np
from krn import empty_like, grid, kernel


@kernel
def saxpy(a, x, y):
    out = empty_like(x)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = a * x[i] + y[i]
    return out


x = np.arange(1000, dtype=np.float32)
np.testing.assert_array_equal(saxpy(2.0, x, x).numpy(), 3 * x)
```

In a Python 3.14 environment install this checkout with `pip install '.[apple]'` on
macOS or `pip install '.[nvidia]'` on Linux. Apple GPUs require Xcode's Metal Toolchain.
NVIDIA GPUs require a compatible CUDA driver. AMD GPUs run through HIP and Intel GPUs through
Level Zero, both on Linux and both experimental. The CPU is the reference device. See the
[hardware notes](roadmap/hardware.md).

## Choosing a level

Start with the fewest lines and go down a level only where the speed matters. The product of two
4,096 by 4,096 matrices, in TFLOP/s for float16 / float32 (December 23, one process each):

| Level | Tokens | M5 Ultra | M4 Pro | Thor |
|---|---|---|---|---|
| Library call, `a @ b` | 8 | 120 / 30 | 5.8 / 5.0 | 116 / 5.5 |
| Tiles, the kernel below | 108 | 114 / 27 | 5.3 / 4.0 | 8.4 / 2.3 |
| Formula, `c[i, j] = sum(a[i, k] * b[k, j] for k in range(n))` | 80 | 4.6 / 3.0 | 0.7 / 0.5 | 0.6 / 0.6 |
| [Threads and vendor instructions](examples/working/653_dense_multiply_in_tensor_memory.py) | 380 | | | |

```python
from krn import Matrix, block, empty, kernel, pipelined, zeros
from krn import types as T


@kernel
def product[E: T.fp](a: Matrix[E], b: Matrix[E], bm=64, bn=64, bk=32) -> Matrix[E]:
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    for ks in pipelined(a.shape[1], bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c
```

This one source runs on every device and keeps 80 to 94% of the call's speed on the Apple GPUs. On Thor it
keeps 7% in float16, because its threads carry each tile through shared memory. Handing that work to
the card's copy engine is [compiler work](roadmap/compiler.md#levels) still to do.

- [Ordinary math and callbacks](examples/working/293_numerics_soften_a_softmax_general_over_its_functions.py)
  let one kernel express several algorithms.
- [Working examples](examples/README.md) cover logical items, tiles, physical threads and
  vendor instructions. A planned example documents a gap.
- [Hardware and numerics](docs/guide.md) cover transfers, layouts, precision and replay.

A device tensor keeps its placement. Inputs must agree. Host arrays use the current
device. Unsupported features raise an error.

## Inspect execution

Use `krn.hw` for device facts, `krn.math` for math, `krn.la` for linear algebra and
`krn.nn` for neural operations. Shared dispatch lives in `krn.ops`.

```python
import krn

with krn.trace(where=lambda event: event.outcome == "declined") as run:
    weights = krn.nn.softmax(krn.tensor(x.reshape(10, 100)))

refusals = [(event.site, event.route, event.reason) for event in run.events]
```

An event is one thing the host did: the target, the route it took or refused, the reason and the
nanoseconds. A replay can run without choosing a route again.

- **Before a run**, `kernel.explain(...)` shows the grids, the threads and every decision of the compiler, and
  [`plan.source_map.ranked()`](docs/guide.md#inspecting-a-specialization) the Python lines that grew most.
- **During a run**, a [watch](docs/guide.md#reusing-a-watch) filters events or stops in Python where a choice changes.
  `krn.Watch.compiler("casts")` follows [one decision of the compiler](docs/guide.md#watch-a-compiler-choice).
- **On the GPU**, use [`with krn.trace(profile=True) as run`](docs/guide.md#profiling-a-gpu-trace) and read
  `run.profile`. `profile="auto"` adds native kernels where the device reports them.
- **From Python**, [`krn.Watch.caller(layer.forward)`](docs/guide.md#following-a-python-call) follows one method, and
  `inspect.getsource` and `inspect.signature` work on [kernels and dispatchers](docs/guide.md#python-inspection-and-debugging).
- **In a long-running worker**, a [recorder](docs/guide.md#inspecting-a-live-worker) keeps the last decisions.

`breakpoint()` works inside a kernel on the CPU. [Compiler warnings](docs/guide.md#compiler-warnings) name a
kernel that converts too often, spills registers or fills too little of the device.

krn keeps freed buffers for later calls. `krn.cache.clear()` gives them back, as `torch.cuda.empty_cache()` does,
and `device.resident_bytes()` then counts live tensors alone.

## Matrix products

Use `@` on device operands. A dense tensor always declares dense storage. Sparse
builders pack values explicitly. A product never scans its inputs to infer zeros.

```python
import krn
import numpy as np
from krn.la.sparse import csr

device = krn.device()
a = csr(device, np.eye(4, dtype=np.float32))
b = krn.tensor(np.arange(8, dtype=np.float32).reshape(4, 2), device=device)
plan = krn.la.explain_matmul(a, b)
with krn.trace() as run:
    c = a @ b
choice = run.decision("spmm")
assert plan.decision is not None and plan.decision.diff(choice) == {}
np.testing.assert_array_equal(c.numpy(), b.numpy())
```

`krn.structure(a)` reports buffers, sizes, strides and layout parameters without copying data to the host.
A decision holds the operands, the target, the bodies that could run, why each other one did not, and the
parameters of the one that did. `before.diff(after)` compares two of them, and `first.diff(second)` two
[whole steps](docs/guide.md#comparing-a-whole-step).

CSR, ELL, BSR and COO multiply dense matrices and vectors. A right-hand CSR, ELL or BSR accepts a contiguous
row-major matrix or another row layout. Outputs are dense. NVIDIA 2:4 takes a packed `NM` left operand of FP16 or
BF16. `NM.from_dense` checks and packs on the GPU, and `NM.prune` changes values to fit. A product accumulates in
FP32 and returns it. Pass `out=` with the input dtype to round once at the end.

Rows that share columns take matrix instructions together, and the device checks on every launch that they still do.
A trace with `branches=True` says [which groups fell back](docs/guide.md#sampled-products-and-attention).

### Symmetric rank-k updates

`krn.la.syrk(x)` is the Gram matrix of dense or packed rows, with both triangles written. Pass `c`, `alpha`, `beta`
and `diagonal_shift` for an update. `target_error=1e-5` checks the largest absolute error on the GPU and repeats
what misses it with a more accurate product. `krn.la.ScaledRows.pack(rows, storage=MXFP8)` packs block-scaled rows
once for several products, on devices with the instructions.

### Kernel arguments

Use `Tensor[E, R, Storage]` to require a representation. `Tensor[E, R]` and
`Matrix[E]` stay dense. Pass the packed object directly, for example `a` above.
The kernel reads logical dimensions from `shape` and physical fields through
`representation`. This kernel accepts CSR, ELL and BSR.

```python
from typing import Literal as L
from krn import T, Tensor, Vector, items, kernel
from krn.la.sparse import Rows

@kernel
def row_sums[F: T.fp](a: Tensor[F, L[2], Rows[F]], out: Vector[F]) -> None:
    for i in items(a.shape[0]):
        out[i] = 0.0
        for j, v in a.representation.row(i):
            out[i] += v
```

Use `Csr[F]` for a kernel that needs row pointers or `NM[T.f16, N2M4]` to
require a particular pattern. `row_sums.explain(a, out).signature` shows the
concrete representation. A kernel declaration does no packing. New storage
classes can use `@krn.storage("rows", "columns")` above `@krn.struct` with a
`values` tensor and scalar extents. An optional host method
`storage_parameters(self)` supplies named integers to `krn.structure`.
Product dispatch needs a compatible implementation.

An operand a call may leave out is annotated `| None`. Pass a tensor, a number or `None`, and read it under
`is not None`: the test is decided once for each call, so the absent case compiles no read and takes no slot.

```python
@kernel
def scaled(x: Vector[T.f32], out: Vector[T.f32], table: Vector[T.f32] | None = None) -> None:
    for i in items(out):
        out[i] = x[i] * table[i] if table is not None else x[i]
```

Reading `table` outside that test, or passing `None` to a parameter without `| None`, is a capture error that names
the form to write.

### Reusing a product

Prepare a product once and update the contents of the same buffers between calls. Construction computes the first
result in `product.out`.

```python
product = krn.la.plan_matmul(a, b)
with krn.trace() as replay:
    result = product()
assert result is product.out
print(product.decision.implementation, dict(product.decision.parameters))
```

A sparse plan binds its operands to their stream. Use one calling thread, and build the plan again when a buffer,
a shape or a layout changes.

## Flexible attention

Use `krn.nn.attn(q, k, v)`, `attn(q, kv)` or `attn(qkv)`. Group inputs as tuples or stack them on a leading axis.
Query heads can share K and V. For variable lengths pass `segments=krn.nn.segments(q_offsets, kv_offsets,
device=q.device)` with [token-major inputs](docs/guide.md#packed-sequences).

A score or mask callback is a plain Python function or lambda, and krn compiles its body into the attention kernel.
A closure reads the current value. A default like `window=width` captures it at definition.

```python
with krn.trace(profile=True) as run:
    y = krn.nn.attn(q, k, v, causal=True,
                    mask=lambda b, h, i, j: i - j < 128,
                    score_mod=lambda s, b, h, i, j: s * 0.5)
print(run.decision("attention").implementation)
print(run.profile.report())
```

[Compose callbacks](docs/guide.md#composing-attention-callbacks) with `krn.nn.and_masks`, `krn.nn.or_masks` and
`krn.nn.chain_scores`. [Example 660](examples/working/660_dense_customize_attention_scores.py) combines a sparse
window, a causal document mask and two score transforms. For a mask built from an array,
`krn.la.sparse.coo(device, dense, ordered=True)` packs the coordinates once for both `mask @ v` and attention.

krn picks the schedule from [the device's own numbers](docs/guide.md#schedules-from-a-devices-numbers), and the
decision names what it chose and why. See [the API and its limits](docs/guide.md#flexible-attention).

## Measuring progress

The [roadmap](roadmap/README.md) targets at least 80% outright wins across seven GPUs, seven input sizes, seven
number formats and seven compressed layouts (7777). The [benchmark contract](roadmap/benchmark.md) says what counts
as a win. [`tests/bench`](tests/bench) holds one folder a problem, krn's version beside every competitor's own code.

`krn-board` runs krn's version of every folder at its smallest size on every device here and checks each result. It
is the gate of a change.

```sh
mb run --env krn krn-board
```

`krn-contact` runs 480 ordinary programs that others wrote for 120 computations, and 156 that krn once got wrong, with
Python as the referee. It fails on a wrong value and on a first call of more than 20 seconds, and measures how much of the
best speed of any tool each way to write a program reaches
([the numbers](roadmap/approach.md#how-we-know-whether-it-gets-better)).

```sh
mb run --timeout 3000 --env krn krn-contact --random 400
```

Time one problem against the others from the Mainboard workspace with a wall budget:

```sh
mb run --env krn krn-leaderboard --family softmax --bench-problem=exp_identity --bench-size=small --bench-languages=krn --problem-seconds=180
```

[Contributing](CONTRIBUTING.md) · [50 families](tests/bench/families.toml) ·
[Hardware](roadmap/hardware.md) · [krn.dev data flow](roadmap/publication.md) · [License](LICENSE)
