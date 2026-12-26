# Kernel guide

[First kernel](../README.md) · [Examples](../examples/README.md) · [Measurement](../roadmap/benchmark.md)

## Random streams

In a kernel, `krn.rng.philox4x32_block(c0, c1, c2, c3, k0, k1)` draws four u32 words per counter. The scalar and tile forms use the same rounds. `krn.rng.philox4x32(..., word)` selects one word. A recorded event is awaitable: `await stream.record()` waits for the stream's work so far and raises its device failure. [Examples](../examples/README.md)

Use an integer seed for a single stream. Reusing the seed and offset reproduces the draw. For independent batches, split a Philox key or fold in a batch ID.

```python
import krn.rng as rng

batch = rng.uniform(42, (3, 5))
last_row = rng.uniform(42, 5, offset=10)  # replays batch[2]
mask_key, noise_key = rng.PhiloxKey(42).fold_in(7).split()
keep = rng.bernoulli(mask_key, (3, 5), p=0.8)
noise = rng.normal(noise_key, (3, 5))
```

Inside a kernel's `for i in items(out)` loop, use `index = T.u64(i)` for the logical sample index.
With seed 42, `rng.uniform_at(index, 42)` replays the tensor constructor.
For a derived key, pass its `seed` and `stream` words to `rng.uniform_at` or `rng.normal_at`.
For `rng.bernoulli_at(index, seed, threshold, stream)`, compute `threshold = rng.bernoulli_threshold(p)` on the host.
CPU and GPU transcendental functions can round the Normal result differently. [Random stream examples](../examples/README.md)

`krn.rng` also exposes Threefry-2x64-20, Threefry-4x64-20, Squares32, PCG32, `xoshiro256**`, `xoroshiro128++` and wyrand. For cryptographic host bytes, install `krn[secure]` and call `krn.secure.random_bytes` after importing `krn.secure`. It supports `algorithm="chacha20"` and `algorithm="aes-ctr"`.

## Hardware and placement

Python 3.14 on macOS or Linux. A CUDA device also needs its NVIDIA driver, which pip cannot install; the CPU device needs nothing else:

| Device | System packages | Python extra |
|---|---|---|
| CPU | none | `krn[cpu]` |
| NVIDIA GPU | the NVIDIA driver for CUDA 13; cuda.core, libNVVM and nvJitLink come with the extra, which the default cuda-python backend needs | `krn[nvidia]` |
| Apple GPU | macOS with Xcode's Metal Toolchain, whose `metal-as` is found through `xcrun` | `krn[apple]`, for the Metal bindings and its hardware readers |
| Intel GPU | Experimental Level Zero, Xe driver and Intel compute runtime | `krn[intel]`, for LLVM and hardware readers |
| AMD GPU | Experimental HIP, COMGR and amdgpu, and `rocm-device-libs` (conda-forge or ROCm) for the math functions | `krn[amd]`, for LLVM and hardware packages |

`krn.devices()` yields each device krn can launch on here, in index order: the GPUs whose backend loads, and no adapter krn refuses. `krn.device(i)` is the device at index `i` of that list, `krn.device(device.token)` names a device by its token, and `krn.device()` is the default usable device.
On a machine with no usable GPU there is no default: `krn.device()` raises a `DeviceLookupError` that says why.
Check the [current qualification status](../roadmap/hardware.md) before timing. A visible adapter can still fail to initialize.

`krn.hw.System()` detects the machine when it is built, once a process (`System.forget()` drops what it found). `system.devices` is the host CPU first, then each GPU and NPU, and each is a `krn.hw.Capabilities` that holds one attribute for every answer: `kind`, `vendor`, `target`, `limits`, `features`, `elements`, `libraries` and the memory `model`.
A device takes the driver's answer where it gave one and the hand-written row of its architecture otherwise, and `table()` prints every answer with its source.
The model is `HOST`, `UNIFIED` (an Apple GPU, an NVIDIA GB10 or Jetson Thor), `COHERENT` (a GH200) or `DISCRETE` (a PCIe card), and a kernel reads a host array in place, as `krn.tensor(x, copy=False)` asks, only where `shares_host` is true.

```python
from krn.facts.targets import Feature
from krn.hw import System

gpu = System().devices[1]  # devices[0] is the host CPU
print(gpu.model, gpu.shares_host)  # unified True, on an M4 Pro
print(gpu.has(Feature.TENSOR_CORE), gpu.shared_bytes)
print(gpu.table())
```

## Arguments and specialization

A call takes its device from the tensors it is given, or from `with device:` when its arguments are host arrays; a call names no device.
A call whose arguments are NumPy arrays alone runs on `krn.device()`, and a call on tensors that all live on one device runs there; tensors of two devices in one call are refused by name.
A NumPy array places nothing: `kernel(array, out)` copies each array to the device, copies the arrays the kernel writes back into the caller's memory, and returns with them filled, and `kernel[device](array, out, launch=Items(n))` names the geometry the same way.

Parameters need no annotation.
Each call binds the dtype and rank of its arrays and the layout class of each one (axis order, unit stride, contiguity, broadcast axes, 16-byte alignment, and divisibility of each extent and stride by 16 or 4), so a transposed view, a strided slice, a misaligned array and a broadcast each get their own specialization, while arrays of one class share one.
A parameter may assert a layout in its `Annotated` metadata: `RowMajor`, `ColMajor` and `Aligned[N]` (N up to 16) are checked at each launch, and an array that does not meet one is refused by name with the copy that fixes it, such as `x.copy()`; nothing is copied silently.
A struct binds its class, and a Python `int` or `float` is a weak scalar that adopts the type it meets at each use.
A struct may hold other structs, and a field annotated with a base `@struct` takes any of its subclasses, whose methods the kernel then calls.
A parameter annotated `type[A]` takes a number type, as `kernel(x, out, acc=T.f32)` does for an accumulator: it binds the type parameter `A`, reads as that type in the body (`x[i].to(acc)`, `acc(0)`, `zeros(acc, 64, 64)`), and keys the launch like a `Const`, so each type is its own specialization.
A parameter may be annotated with a set of number types in place of a type parameter: `row: T.Integer` takes any integer and `x: Vector[T.fp]` a vector of any float, each such parameter with its own type, in an entry, a helper and a struct's method, and an argument outside the set is refused with the conversion to write. A type parameter is still written where two parameters share one type or the result has it (`def twice[F: T.fp](v: F) -> F`). A `type` alias of a union of structs, of the kernel's file or of one it imports from, takes each member and refuses another struct by name.
A Python `bool` is the one-bit type `T.u1`, which a comparison also returns: a mask is `u1`, and a NumPy `np.bool_` on the host. In arithmetic it is the number 0 or 1, as in Python: `(a > 0) + (b > 0)` and `(a > 0).sum(1)` are i32 counts, and `n + (a > 0)` stays in the type of `n`. The operators `&`, `|`, `^` and `~` keep it a mask.
An annotation still checks as before.
A literal dimension is a promise the launch checks by name: `Vector[T.f32, Literal[4]]` refuses a length-5 array before any device work, and a dimension shared by two arguments is not yet expressible. `x.T` and `x.transpose(*axes)` are views of the same storage that copy nothing, `x.copy()` makes a dense device copy that owns its storage (for a vector or a matrix), and a kernel defined in a `@struct` binds the struct as `self`, so `Scale(factor=T.f32(2.0)).apply(x, out)` runs it.
The host methods `x.sum`, `x.max`, `x.min` and `x.mean` take `axis` and `keepdims`, reduce one axis or every axis, and return a device tensor of the operand's type: a sum or mean of a float of 32 bits or fewer folds in f32, and a mean of an integer is refused by name.
The host index strings `x.ein("a [b] -> a", op="sum")`, `x.ein("b c -> c b")` and `a.ein("m k, k n -> m n", b)` name every axis: a permutation or a flattened group `(a b)` is a view, a bracketed group is reduced by sum, mean, max or min, and two inputs that share one axis are a matrix product, with the other forms refused by name ([`198_language_name_axes_with_ein.py`](../examples/working/198_language_name_axes_with_ein.py)).
In a notebook a kernel may sit in a later cell than the structs and krn names it uses, which it reads from the notebook's namespace, and a struct redefined in a new cell is read by the next launch ([`199_language_define_kernels_across_cells.ipynb`](../examples/working/199_language_define_kernels_across_cells.ipynb)).
The host scans `x.softmax(axis)` and `x.cumsum(axis)` take one axis, negative ones included, and return a device tensor of the operand's shape and type: a softmax refuses an integer by name, a softmax or cumsum of a float of 32 bits or fewer folds in f32, an integer cumsum wraps in its own type, and a cumsum of a mask counts in i32. `krn.math` holds the reductions of a tile as plain functions `f(x, axis=-1, keepdims=False)`, NumPy's names: `mean`, `var`, `std`, `rms`, `mean_abs`, `amax`, `amin`, `ptp` and `logsumexp`, with `softmax` and `log_softmax` over an axis, and linear algebra is `krn.la` (NumPy's `linalg`): the vector norm `la.norm` (`ord` 1, 2 or `math.inf`), `la.normalize`, and the tile products `la.matmul`, `la.matvec`, `la.vecmat` and `la.vecdot`.
Each reduction is a kernel, so it is called in a kernel, passed to one as an argument, or bound by `functools.partial`, and a parameter that receives a kernel needs no annotation. Every operation of `krn.math` is passed the same way, as `math.atan2` or `math.softmax`. `krn.la.normalize(x, axes, center=..., scale=...)` is every normalization over the `axes` trailing axes of a device float tensor in one function, `(x - center) / scale` on each line, the center a reduction of the line and the scale one of the moved line: `center=math.mean, scale=partial(math.rms, eps=1e-5)` is a layer norm, `scale=math.rms` alone an RMS norm, `scale=la.norm` divides by the Euclidean norm, `math.mean_abs` by the mean magnitude, and `center=math.amin, scale=math.ptp` maps onto [0, 1]; `la.softmax(x, axes)` and `la.log_softmax` are the softmaxes.
A line stays in one block and is read once, and any reduction runs there, a user's kernel too, until the device finishes sooner with [several blocks a line](#rows-of-a-loop); it is then cut into chunks and read twice, and takes the listed reductions, whose chunk forms are built from the chunks' shifted sums and extremes. `x.reshape(*shape)` sees a device tensor's storage with another shape of as many elements, one extent -1 to infer.
The host elementwise methods `x.gelu()`, `x.tanh()`, `x.exp()`, `x.log()`, `x.sqrt()`, `x.sigmoid()`, `x.silu()`, `x.relu()`, `x.softplus()`, `x.abs()`, `x.erf()` and `x.neg()`, and the operators `+ - * / **` between a device tensor and a Python number (either side) or a same-shape device tensor, return a device tensor of the operand's shape and type: they take a float of 32 bits or fewer and fold in f32, and refuse other types, mixed types, shape mismatches and a number out of the operand's range by name.
A kernel returns the arrays it allocates at the top level of its body: `out = empty_like(x)`, `out = empty((a.shape[0], b.shape[1]), dtype=a.dtype)` or `total = full(1, 0, dtype=T.u32)`, then `return out` or `return lo, hi`.
The host plans each shape from the inputs before the launch (`x.shape`, `x.shape[k]` or a constant), and `empty_like` takes the input's element type unless `dtype=` names another. `empty` and `empty_like` leave the array uninitialized, so each element is written once: every axis is covered by an `items(n)` loop over a rank-one array, by `for b, c in items(n, m)` over the row-major pairs of two axes (one item per pair, each name read from the flat index), by one thread per element under `if i < n:` of `i = grid.thread_rank()` (which sizes the launch from the array), by a `block.tile` axis, or by a `pipelined` loop over the axis. A `range` loop inside an `items` loop covers another axis (`for i in items(rows):`, then `for j in range(cols):`), `rows, cols = x.shape` and `len(x)` name extents, and an `if` and its `else` may each write the element. An expression over whole arrays is returned as it is written, as `return 2 * x - y.relu()`, and `x *= 2` updates an array in place. It takes operators, every elementwise function and method, `math.where`, `min` and `max` of several values, conversions such as `(x / 2).to(T.f16)`, a reduction along one axis (`x - x.mean(1, keepdims=True)`, `(a * b).sum(1)`, `x.argmax(0)`), a view (`x.T`, `x[::-1]`, `x[:, 0]`) and a product (`a @ b`). Arrays of two types meet as they do in a loop, and a sum or a running total of an integer below 32 bits is an i32. An array of fewer axes is lined up by its last ones, so `matrix + row` adds the row to every row. Lengths that do not agree are refused at the launch with a `ValueError` that names both, and only an axis written as `:1` or `None` stretches. `full` starts the array at a Python number, so the body may write part of it or accumulate into it with atomics, and a one-element vector stands in for a scalar, read on the host with `.item()`.
A rank-zero result is refused by name.
A subscript that names fewer axes takes the others whole, as in NumPy: `x[i]` of a matrix is its row `x[i, :]`, `a[i] @ b[:, j]` is a dot product, `a[rows] @ v` multiplies a tile of rows by all of a vector, and `for value in x[i]:` walks the row's values. `.T` swaps the axes of a matrix or a tile, so attention for one query is `out[i] = (q[i] @ k.T).softmax() @ v`, for as many keys as their scores and weights fit a block's shared memory (about 4,000 on Apple).
A call with NumPy arguments only returns the arrays as device tensors.
A struct's fields are device tensors too, so host data enters one as `krn.tensor(array)`, as in `Column(values=krn.tensor(arr), ...)`, and a NumPy array in a field is refused by name.
A configured kernel chains its brackets in either order: `gemm[Tiling(bm=64)][device](a, b, c)` is `gemm[device][Tiling(bm=64)](a, b, c)`, and naming two devices, or two configurations, raises a TypeError that names both. `gemm.run_on_all_devices(a, b, c)` launches the kernel on every usable device at once, each on its own copies of the NumPy arrays, and returns, per device, the host copies of the arrays it wrote; the caller's arrays stay as they were. `krn.tensor(array, device=device)` copies any object that implements the interop protocols (DLPack, the array interface, the buffer protocol, nested sequences and scalars) to a device tensor, as `torch.tensor` does, and `krn.asarray(array, device=device)` views its memory where the device can share it, as `torch.as_tensor` does; `krn.empty(shape, dtype=..., device=...)`, `krn.zeros`, `krn.ones`, `krn.full(shape, value, dtype=..., device=...)`, `krn.eye` and `krn.arange` allocate one, and `tensor.numpy()` copies one back.
A CPU or Apple GPU tensor also exports its host memory through the same protocols, so `np.asarray`, `memoryview`, `np.from_dlpack` and `torch.from_dlpack` read its bytes with no copy once the launches that wrote them settle; CUDA card memory refuses the host protocols by name. `device.sync()` blocks until everything queued on the device has run, releases the arguments of the launches it finished, and `await device.record()` waits for the same work on asyncio.

The NVIDIA backend, `nv`, prints each kernel as NVVM IR text and compiles it through libNVVM and cuda.core. krn writes and compiles no C or C++, and every backend builds on a Python-native stack.
Each backend is one object in `krn.backends`, named by its vendor: `krn.backends.nv`, `apple`, `cpu`, `amd` and `intel`. `is_available()` says whether this machine can run it, and `unavailable_reason()` says why not; `krn.configure(backend=krn.backends.cpu)` chooses one, and the name `"cpu"` is accepted too.
A kernel with `breakpoint()` is built for debugging with no setting: line tables are always on, and the breakpoint lowers to a debug trap. `krn.profile` records spans on every host, and on NVIDIA it adds device activity through CUPTI (the `perf` extra).
Without cupti-python the default profile records device activity as unavailable, with the install remedy, and its spans still time the work.
A default profile also warns `FeatureUnavailable` (or `MissingPermission` for a permission refusal) for each feature the machine refuses, so `warnings.catch_warnings` can record or filter it, while a direct device reading such as `device.readings().temperature_c` raises `TargetError` rather than returning `None`.
The NVIDIA profiler can run Nsight Systems and Nsight Compute over a Python script. [Nsight provider](../src/krn/profile/providers/nv/nsight.py)

Compiled kernels are kept on disk between processes, in `~/.cache/krn` unless `krn.configure(cache_dir=...)` names another directory: Metal libraries and NVIDIA cubins, 512 of each at most, the least recently used removed first. `krn.Cache(disk=False)` keeps them in memory only, and `disk_bytes` bounds each store in bytes.
A table a kernel reads is kept on the device the same way: `TABLE = krn.cache.Resident(build)` names it, `TABLE.on(device)` builds and uploads it once and returns the kept tensors after, `krn.Cache(device_bytes=...)` bounds what a device keeps (the least recently used table is let go first, and one the program holds stays valid), and `krn.cache.usage()` lists every cache in entries and bytes. `krn.data.strings.UNICODE` is the Unicode case tables kept that way.
A call that repeats the tensors and numbers of a recent call submits the launch already encoded for them, and `kernel[device].bind(...)` holds one for arguments you keep, so a kernel called in a loop costs one dispatch.

```python
from krn import T, Vector, items, kernel, math


@kernel
def square_root(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])
```

### Kernels from a device's features

The compiler asks what a device does and never which card it is. Each feature
is one fact of the target in [`targets.py`](../src/krn/facts/targets.py), and a
pass reads it:

| Fact | What it says of the device | What the compiler then does | On for |
|---|---|---|---|
| `branch_holds_loads` | A load inside a branch waits for the branch | Always reads, and drops the value where the guard fails | Apple, AMD |
| `extends_index` | A load extends a 32-bit index itself | Works out an index in 32 bits wherever its range proves that safe | Apple, Intel |
| `reads_ahead` | How many trips of a loop send their reads together | Groups the reads of that many trips | Apple, 16 trips |
| `wide_store_bytes` | The most bytes a thread moves in one access | Moves neighbouring values as one vector | AMD 64, Apple 32, Intel 32, NVIDIA 16 |
| `pair_bytes` | A group that folds two tensors together reads each faster by a narrower access | Moves at most 4 bytes of each at once | M4 and before |
| `fills_threads` | A thread without work costs more than a narrower access | Keeps that vector within each thread's share of a tile | Apple |
| `walks_rows` | A thread that folds a row alone is fastest reading it in order | Grows 4 to 16 totals side by side, so that a trip of its loop reads 128 bytes | Apple |
| `packs_groups` | A block of several groups of lanes starts sooner than a block for each | Lets short rows share a block, one group a row | NVIDIA, Apple |
| `lone_bytes` | The longest line that a thread folds alone as fast as a group folds it together | Gives each line of a fold that makes several values a thread or a group | NVIDIA 64, Intel 256, AMD 512, Apple 64 values |
| `scan_threads` | The most threads that scan a row faster than fewer do | Bounds the block of a running sum | Intel 16, the others 128 |
| `shared_banks` | How many banks its shared memory has | Starts the lanes of a scan an odd number of values apart, so that no two wait for one bank | NVIDIA, AMD |
| `unit_rows` | How many rows in the cache, each read by many others, a compute unit folds well with a block a row | Gives each row a thread where there are more, as in the products of all pairs of rows | Apple, 64 |
| `sums_warp` | One instruction adds a value over a warp | Counts one step in [the price of a launch](#schedules-from-a-devices-numbers) | Apple |

A fact is on for a vendor where it pays: each was timed on and off on seven GPUs
of the four vendors with [`choices.py`](../tests/hardware/heuristics/choices.py)
(2026-12-25). A new GPU of that vendor then needs no change. `explain()` lists
what each pass did to a kernel.

### What a kernel means

A kernel means what Python computes when it runs the same text over NumPy arrays, with one difference: the passes of a
loop over `items` run at once.

- **Statements run once, in their order.** A loop waits for the loops before it whose results it needs, and a statement
  beside the loops runs once, not once a thread.
- **A pass owns the names it assigns.** A name that every pass changes by one operation, as `total += x[i]` or
  `low = min(low, x[i])`, is one total of them all. Any other value that would go from one pass to the next is refused.
- **Passes that change one element share it.** `out[k] += v`, `-=`, `|=`, `&=`, `^=`, `max` and `min` count every pass,
  also where two lines of one pass change the element. A sum into one element costs one addition a thread.
- **A loop is refused where its order would show:** a pass reads an element that another changes, or two passes store
  different values into one element or change it in two ways. The message names two such passes and the element. A place
  read from memory is taken at its word: `out[keys[i]] = x[i]` keeps any one of the values where a key repeats.
- **`for i in items(x)` goes over the rows of a matrix,** and `for i, j in items(x)` over its elements.
- **A row is a view.** `x[i]`, a name for it and `x[i][1:]` show what is written later, and `row[j] = v` and `row += v`
  write into `x`. Write `row + 0` for a copy.
- **Numbers follow Python.** `/` of two integers is a float, `//` and `%` round down, and an index below 0 counts from
  the end. The index of a loop is a plain number: `out[i] = i` stores it in the type of `out`, and `i * 0.5` is an `f32`,
  as `math.sqrt(n)` of a plain number is.
- **A kernel may take several steps.** Whole arrays, their folds and loops follow each other as in NumPy, so a loop may use
  `mean = x.mean(0)` of the line before. krn runs each step as a kernel with a size and a plan of its own, and `explain()`
  lists them. A `range` loop around such steps runs in Python, once for all threads.
- **A place past the end of an axis** is refused where every length would reach it. The CPU checks each other place, a
  GPU does not.
- **A program with no loop to share runs on one thread,** and warns with a `PerformanceWarning`.

`python -m tests.contact.check` holds krn to this. It runs ordinary programs by writers who had one page about krn, with
Python as the referee.

### Loops over rows

A kernel may be written row by row, as one thread would run it. The compiler
chooses which threads run each part.

```python
from krn import Matrix, T, items, kernel


@kernel
def centered(a: Matrix[T.f32]) -> None:
    for i in items(a.shape[0]):
        mean = a[i].mean()
        for j in range(a.shape[1]):
            a[i, j] = a[i, j] - mean
```

- A row takes one thread, one warp, one block or several blocks. Its length,
  the number of rows and what neighbouring rows read together decide which.
  `for i, j in items(out)` maps its rows as a loop over one count does.
- A plain loop whose passes do not depend on each other is shared out over the
  row's threads. It costs what the row expression `a[i] - mean` costs.
- A loop that carries a total, a count, a largest or smallest value, its place,
  or whether any or all passes hold runs as the method does: `total += a[i, j]`
  as `a[i].sum()`, and with each total stored on the way as `a[i].cumsum()`.
  Guards, several totals in one loop, a window such as `range(1, n - 1)`, a
  neighbour `a[i, j + 1]`, a `break` and a loop of loops are fine.
- A loop that carries anything else, such as a running maximum that it stores
  or `s = 0.9 * s + a[i, j]`, keeps its order and one thread.
- A plain loop directly inside `items(n)` runs as `items(n, m)` does.
- The arrays decide which axis of `items(n, m)` runs fastest, not the order in
  which the loops are written.
- A row that is changed in place is read as it stands at that line.

A sum that is folded so rounds in another order than the loop does. It keeps the
loop's order where the numerics settings fix the bits, and where the kernel asks
whether the sum equals another float.

A kernel that folds whole rows, or loops to a row's length after folding it,
compiles once for each row length. The first call with a new length takes 50 to
130 ms, so pad rows whose length changes at every call.

## Tiles and function calls

A slice with a runtime end takes its width from `bounded(start, stop, C)`: a tile of `C` lanes whose lanes at or past `stop` are invalid, so a dot counts them as zero and a store does not write them. A plain `x[start:stop]` between places that a thread computes is such a tile by itself: as wide as the two can be apart, 5 for `x[max(0, i - 2) : i + 3]`, or as the whole axis, as `x[: i + 1]`. Its bounds mean what they do in NumPy, so one below 0 counts from the end.

A chain of tile methods, `x[r, c].map(f).exp().clip(0.0, 1.0)`, is one expression per element with no temporary in memory. `Kernel.explain` lists each step with its line and column and each region boundary with its reason, and it also says where the launch would run: the device of each argument, the winner and why it won, the stream, the backend, and whether the specialization is cached or compiles; an explicit device that cannot run the arguments is explained as a refusal. [fluent-chain example](../examples/working/130_language_chain_a_fluent_expression.py) runs one.

A function a kernel calls is written with Python's own `if`, `else` and early `return`, and serves one value and a tile alike.
On one value the `if` is a branch.
On a tile each element takes the value of the arm its own test picks: both arms are computed and the names they assign are selected, as `math.where` selects, so an arm of an `if` on a tile only assigns names, and a store or a raise in one is refused by name.
A kernel also reads a module constant: a name bound once at module level to a number literal or to a tuple of them (`HANDOVER = 0.625`, the coefficients of `math.poly`).
The literal is read from the source text, so it is part of the key a compiled kernel is cached by; any other module variable stays invisible to a kernel.

## Precision and formats

A constant of `krn.math.cte` takes the type of the operand beside it, as a literal does, and is the value rounded once to that type from 100 digits: `x * cte.log2e`. A constant only one function uses is a name at the top of its file, as `EDGE` in `tanh.py`. A conditional expression, `signed if size >= TINY else x`, is the select that `math.where` is, on one value and on a tile.

A function of `krn.math` has up to 3 versions, and its argument `method` picks one when the kernel is compiled: `"approx"`, the fastest there is; `"precise"`, within a few units of the type; and `"native"`, the device's own function.
A call that names none takes the function's default. That is `"approx"`, and `"precise"` for `sqrt`, `recip`, `div`, `sin`, `cos` and `tan`.
`"approx"` and `"precise"` are always there: where nothing is faster they are one version, as for `acos` or an f64. Only `"native"` can be missing, and then the call raises `MethodNotImplemented` and names the versions there are.

| f32 on an M4 Pro | instructions, precise and approximate | largest error in units, precise and approximate |
|---|---|---|
| `tanh` | 51, 9 | 3, 40 |
| `exp` | 7, 2 | 1.6, 64 |
| `log` | 10, 2 | 2.7, 4.1 |
| `pow` | 271, 15 | 8, 340 |
| `gelu` | 995, 17 | 3.7, 118 |
| `silu` | 38, 5 | 4, 65 |
| `softplus` | 122, 13 | 3.2, 56 |
| `erf` | 268, 25 | 1.68, 2.5 |
| `cbrt` | 112, 4 | 0.75, 31 |
| `sin`, `cos` | 54, 12 | 3.5, small angles only |
| `sqrt`, `recip`, `div` | 14, 10, 30, then 2, 1, 2 | 0.5, then 1.8, 0.72 and few |

A kernel's own argument can pick the version. `def act[F: T.fp](x: Vector[F], out: Vector[F], method: T.Method) -> None` with `math.tanh(x[i], method=method)` in its body launches as `act(x, out, method="precise")`, and each version is a kernel of its own, compiled once.
A half computes the f32 form of the version, and a `c32` the c64 one, rounded once: `math.tanh(x)` of an f16 has the bits of `math.tanh(x.to(T.f32)).to(T.f16)`.
A call inside a body takes the version of the call that expanded the body, so a precise function stays precise all the way down and a complex `tanh` follows its method through its parts; a function with one version is precise.
Each version states its largest error beside the function, `tanh.within(f32, approx={...}, precise={...})`, which `math.tanh.bound(target, T.f32, "approx")` reads and the tests hold it to; an approximate version is within 2**-11 of the value on every device.
The approximate `sin`, `cos` and `tan` state none, since they hold for small angles alone: up to 100 pi their absolute error is below 2**-14.7, and past 2**14 their value means nothing. The approximate quotient is 0 for a divisor past 2**126.
A tile has the bits of its elements in either version.
The method forms take the same argument, `x.tanh(method="precise")` and `x.tanh_(method="precise")` of a tile and `tensor.tanh(method="precise")` on the host, `x.softmax(method="precise")` picks the exponential inside, and its type is `T.Method`, so the 2 type checkers refuse any other name.
A body is registered for a version with `@tanh.on(method="approx")`, and names a device, `@tanh.on(NV | Apple, method="approx")`, only for what that device alone has or does.
The functions with versions are `acos`, `asin`, `atan`, `cbrt`, `cos`, `cosh`, `digamma`, `div`, `erf`, `erfc`, `erfinv`, `exp`, `exp2`, `exp10`, `expm1`, `gamma`, `gammaln`, `gelu`, `i0`, `i0e`, `i1`, `i1e`, `j0`, `j1`, `log`, `log1p`, `log2`, `log10`, `log_softmax`, `ndtr`, `pow`, `recip`, `rsqrt`, `sigmoid`, `silu`, `sin`, `sinh`, `softmax`, `softplus`, `sqrt`, `tan` and `tanh`; any other takes no `method`.
An Apple GPU reads and writes a subnormal f32 as zero, which `explain()` says on its line `subnormals`.
`math.poly` is a chain of fused multiply-adds for an f32 or an f64, one rounding a coefficient and the same bits on every device. `math.fma` takes more operands in pairs, a multiplier and a term, each one more fused step in the order written: `math.fma(c3, x, c2, x, c1, x, c0)` is `fma(fma(fma(c3, x, c2), x, c1), x, c0)`, and its factors need not be one value.

`exp`, `log`, `sqrt`, `sin` and `tanh` of an integer return an integer of its type: the exact value rounded to the nearest one, computed with no float function (`tanh` is the sign, `sin` is -1, 0 or 1 from the fraction of a turn, `exp` and `log` are short lists of constants).
A result the type does not hold raises OverflowError, and a logarithm or a root of an integer below zero raises ValueError.
Write `math.exp(x.to(T.f32))` for the float.
Other functions of an integer still convert it to the float of its width, checked.
The four signed FP8 formats evaluate the exponential from a 256-byte table indexed by the input code.

A fraction, `T.q16` to `T.q128`, is a signed numerator over an unsigned denominator of the same width, `frac[i32, u32]` for a `q64`, in lowest terms; its host array is a record of the two integers.
A float function of a fraction returns a fraction of its type, by the compiler and with no body in the function's file: it computes in the float that holds the parts and places the value on the largest power-of-two denominator that keeps the numerator in its type, reduced by a shift.
It is the value to the bits of the type, not the nearest fraction; write `math.exp(x.to(T.f64)).to(x.dtype)` to compute it in a wider float first.

The integers `i1` to `i7` and `u1` to `u7` and the floats of 3 to 7 bits with no NaN (`f3e1m1`, `f4e1m2`, `f4e2m1`, `f5e1m3`, `f5e2m2`, `f5e3m1`, `f6e2m3`, `f6e3m2`, `f6e4m1`, `f7e2m4`, `f7e3m3`, `f7e4m2`, `f7e5m1`) are types of `krn.types`, beside the 8-bit floats, which now include `f8e3m4`.
Each takes a whole byte an element, except the 2- and 4-bit integers, which a host copy packs and a kernel only reads.
A type with no NumPy or ml_dtypes name is a record of that one byte on the host, its field named after the type (`np.dtype([("u3", np.uint8)])`): the byte of an integer holds its value and the byte of a float its code.
A float below 8 bits with no table of its own computes its operators and functions in the 8-bit float that holds every value of it and rounds once back (`f7e5m1`, which none holds, computes in f32).

A function of a block-scaled vector returns the same format with new scales: `krn.quantization.mapped(function, codes, scales, out, out_scales)` decodes each block of an MX vector with its scale, applies a kernel function in float32 and quantizes the results of the block again, bit for bit what `dequantize`, the function and `quantize` give as 3 launches.
No device computes a function in a block-scaled format; the hardware has the conversions and the block-scaled matrix product alone.
An NVFP4 vector takes the 3 kernels (`dequantize_nvfp4`, the function, `quantize_nvfp4`).

`T.f128` is the binary128 float. An NVIDIA device of compute capability 10.0 or later computes it (an RTX 5080 does): `+ - * /`, conversions, and `exp`, `log`, `sqrt`, `sin` and `tanh`, which are NVIDIA's FP128 functions linked into the kernel. Every other device refuses an f128 value by name. NumPy has no binary128, so an f128 array on the host is a record of the 2 words of 64 bits of each value, the low one first.


## Products and scheduling

For each consecutive group of four entries in a row, `NM.from_dense(x, N2M4)`
accepts up to two nonzeros. It reports the first invalid group. Use
`NM.prune(x, N2M4)` to keep the two largest magnitudes explicitly. `N1M2` keeps
one of each pair. Call `to_dense()` to unpack.

For a packed 2:4 left operand and a matching FP16 or BF16 right matrix, `a @ b`
and `krn.la.spmm(a, b)` select `ours:nm24` on supported NVIDIA devices and
return FP32 by default. For these two formats `NM.from_dense` packs valid
matrices on NVIDIA devices and reads back a validation flag. Invalid inputs
take the diagnostic path to locate the first offending group. Supply an
`out` matrix of the input dtype to `spmm` or `plan_matmul` to round once
after FP32 accumulation. `krn.la.explain_matmul(a, b, out=out).decision`
reports the instruction, accumulator, output dtype, tile and grid. `krn.la.plan_matmul(a, b)` computes the first product, then
reuses the same buffers. Call the plan after updating their contents. A plan
also accepts CSR, ELL, BSR and COO left operands with a dense right matrix.

The lower-level `krn.lang.nv.nm_matmul` exposes `mma.sp` from sm_80. It also
accepts 2:4 s8 and u8 with i32 output, and 2:4 e4m3 and e5m2 from sm_89.
For 1:2 f32 inputs request `precision="tf32"`. Both operands lose precision.
Compare compressed encodings with identical nonzeros, arithmetic and output.
Report packing and reuse separately.

`la.matmul(a, b, precision=...)` runs the candidate its rule names for the problem, a vendor library or krn's own kernel, with nothing timed by the call, and its `precision` is per call: `"exact"` (the default) runs each routine's own arithmetic, `"tf32"` and `"emulated"` reduce input precision by choice.
On float64 operands `"emulated"` runs cuBLASLt's FP64 emulation on NVIDIA Ampere and newer, with `ProductOptions(mantissa_bits=N)` fixing the bit count (0 lets the library choose); other targets refuse it by name, and `la.explain_matmul` names the cuBLAS build, the mode and the mantissa control.
Operands of fewer than 8 bits (fp4, fp6), and of 8 bits on an Apple GPU, are widened to float16 on the device, with a warning that names the copy, and their product is held in float32.
Stacks whose matching leading axes can be reshaped into a batch multiply in one call, for example `la.matmul(q, k.transpose(0, 1, 3, 2))`.
FP16, BF16, FP32 and FP64 inputs use one tiled launch on targets that support their type.
NVIDIA can also select cuBLAS strided batched GEMM.
The result defaults to the input type.
Supply an FP32 `out` to retain the FP32 accumulator for half-precision operands.

On an Apple GPU the host `@` is one `General` with a body for each way the device has to multiply: krn's own kernel, MPS, MPSGraph (bfloat16) and, for a call that asks for it, the Neural Engine, which takes the first rows of a float16 result while MPS takes the rest.
Inspect `krn.la.explain_matmul(a, b).decision` for one call and
`krn.la.plan_matmul(a, b).decision` for a prepared product. Preparing
executes the first product and binds its buffers. The two rankings can
differ because a plan pays setup once. On an RTX 3090 with 256 × 256
FP32 inputs, the call ranked krn first and the plan ranked cuBLASLt
first. A dense plan records its accepted body in `bodies`. Each replay
keeps that decision and gets a fresh [invocation](#separating-repeated-executions).

For supported products, request the Apple Neural Engine inside
`with krn.configure(dispatch=krn.Dispatch(matmul="npu")):`.
Apple also exposes `krn.lang.apple.mps.matmul`, `mpsgraph.matmul` and
`npu.matmul` directly. Use `krn.ops.engines.engines(device)` to list
matrix engines and `krn.ops.engines.explain` to inspect the instruction.
The engine pays where it is fast beside the GPU: at 4096 cubed the pair
runs 2.2 times as fast as MPS on an M4 Pro and 1.16 times on an M5
Ultra, whose GPU has matrix units of its own. It rounds the product of
two entries to a multiple of 2**-16, so scale operands whose entries all
lie under 1/64 by a power of two first.
For a sequence of products, element-wise operations, bias, softmax,
reductions or transpose, `krn.ops.graph.Graph` can reuse a compiled graph.

A general host function has one body a class of device (`krn.ops.General`): its own body is krn's kernels, and `@name.on(NV)` or `@name.on(Apple)` adds a body that calls a vendor library, reached as `krn.lang.<vendor>.<library>` (`krn.lang.nv.cublas`, `krn.lang.nv.cudnn`, `krn.lang.apple.mpsgraph`).
Nothing is tuned or timed at run time: a function's `costs` rule gives a number for each body from the sizes and types of a call's arguments and the device's facts, the call tries the bodies in that order, and one call takes one body in every process, which `name.label(...)` names before the call. `krn.ops.routes.seconds` is the rule krn's own functions use: each body has a measured route (`krn.hw.routes.Route`: the seconds a call costs whatever its size, and the share of the device's peak rate it reaches on a large problem), and a call's work (`krn.ops.routes.Work`: operations, bytes moved, and how many of the device's compute units a small grid leaves idle) at the device's peak rates (`device.adapter.peak.seconds`) gives each body's seconds.
The routes live in one table (`krn.hw.route_table`), fitted once a device by `tests/hardware/heuristics` (`routes.py` times every body apart, `fit.py` fits the table and logs how far its picks are from the fastest body); an architecture nobody measured reads its family's rows (`sm`, `apple`), and with no row at all the vendor's body goes first.
A library of one's own writes `@partial(General, costs=...)`, a function of the call's own arguments that returns any numbers that order its bodies, and `plan_costs=...` where a plan of the call orders them differently.
Products, products of stacks, convolutions, reductions over an axis, running sums, attention and graphs choose this way.

`for ks in pipelined(n, 8, stages=3)` reads tiles ahead.
Where the tiles feed a matrix product (`acc += a[rows, ks] @ b[ks, cols]`), the product's operand stages are a ring of 3 slots on an NVIDIA card: each step queues asynchronous copies of the step 2 ahead straight from device memory into shared memory, multiplies from its own slot while they travel, then waits for the next step's copies and synchronizes the block once.
A float16 product of 4096 cubed takes 1,617 us with 2 stages against 2,849 with none on an RTX 5080, and 970 against 1,820 on an RTX 4090.
Operands converted on the way (`a[rows, ks].to(T.f16)` over fp8) keep the ring in their stored type, so the copies stay asynchronous, and each step converts its own slot.
A count whose stages do not fit the block's shared memory is refused by name, and a device with no asynchronous copy (an Apple GPU) takes a product's written count of 2 as a ring that plain loads fill through registers, each step loading the next step's tiles while the product reads this step's, and refuses a larger count by name; it measured 15 to 45% slower than the plain loop on an M4 Pro, so a loop that leaves the count out never takes it there.
Where the tiles feed no product, each thread keeps its own elements, so the loop runs 3 steps a pass with every tile of the pass loaded before any is read, on every device, with no shared memory and no barrier. `stages` is a positive count or left out, and left out the compiler chooses: 2 stages for a product where the device has asynchronous copies and they fit; for a loop with no product on a GPU, as many steps ahead as keep 32 KiB in flight on an NVIDIA card (at most 8) and 16 KiB on an Apple GPU (at most 4), so a 64 by 64 float32 tile a step reads 2 ahead on an RTX 5080 and none on an M4 Pro, where more measured slower; the plain loop on a CPU. `stages=1` is the plain loop; `explain()` names the choice.
A slice whose ends move one base by two constants, `a[rows, k + 8 : k + 16]`, has the extent 8, and a kernel takes a tile's sizes as plain `int` parameters. An index counts from the end wherever it is below 0, as in Python: `x[-1]` is the last element, and `x[i - 1]` takes it in the first pass. A slice of a row or of a whole array takes a literal step of either sign, as `a[i, ::-1]` and `x[1:-1:2]`, whose length is the one that Python gives. In a loop over `items` a matrix named whole is all of its rows, so `((table - x[i]) ** 2).sum(1)` is one number for each row of the table, and `scores[j]` of a local row `scores = q[i] @ k.T` is one element of it.

A product of tiles in fp8, fp6 or fp4 multiplies the stored bytes where the card's matrix unit takes the pair, and `explain()` names the instruction (`instruction of the dot`). e4m3 and e5m2, alone or together, take `mma.sync m16n8k32` from sm_89; every pairing of e4m3, e5m2, e3m2, e2m3 and e2m1 takes it on sm_120a and sm_121a, as `kind::f8f6f4` for a pair of 6 and 4-bit codes and as the block-scaled `kind::mxf8f6f4` with both scales 1 for a pair with a byte of e4m3 or e5m2, which runs at twice the rate (485 against 244 TFLOPS of raw instructions on the RTX 5080) and gives the same exact products.
The step of the k loop is 32 or a multiple of it (a step of 16 converts the operands to float16, as a card without the instruction does; so does a pair of different narrow floats the card lacks, e5m2 by e2m1 on an RTX 4090), and on sm_120a the right operand's columns are a multiple of 16.
An RTX 5080 multiplies 4096 cubed in 674 us in e4m3 or e5m2 (204 TFLOPS), 787 for 6-bit pairs and 760 for a pair of e2m1, against 2,103 through float16 and 1,394 for stored float16; an RTX 4090 in 707 against 1,624 and 915.
The RTX 4090's fp8 instruction keeps 13 bits below the largest addend of a sum (`facts.opacity`), where the RTX 5080's keeps them all.
A product whose accumulators leave through a cast to float16 or bfloat16 converts them as the fragments are stored, with no tile of float32 in shared memory in between.
A block-scaled product, `acc += a[rows, ks].scaled(sa[rows, runs]) @ w[cols, ks].scaled(sw[cols, runs]).transpose()`, multiplies codes by their scales inside the instruction, `(a * sa) @ (w * sw)`, on sm_120a and sm_121a (`mma.sync`) and on sm_110a, a Jetson Thor (`tcgen05.mma`): `a` is (m, k) codes one to a byte, `w` the (n, k) weights, and `sa` and `sw` hold one scale for each run of k.
For MX, one e8m0 scale covers each run of 32. With any of the five types, `kind::mxf8f6f4` reads 32 of k per instruction.
For e2m1 by e2m1, a tile step divisible by 64 selects `kind::mxf4` with two scales and two codes per register byte. A 32 or 96 step keeps the narrower instruction. A study of native SYRK checked the selected forms on an RTX 5080.
For NVFP4, `kind::mxf4nvf4` reads 64 of k with four unsigned e4m3 scales, one for each run of 16.
For packed E2M1 registers, use `krn.lang.nv.mma_sync_m16n8k64_mxf4` with two E8M0 bytes in the low half of each scale register, or `krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4` with four unsigned E4M3 bytes. Both use the same lane assignments and accumulate in FP32.
A scale is read as its magnitude.
The unit adds into its accumulator toward zero, so over a long k a kernel sums a few instructions into a partial sum and adds the partial sums in float32: over k of 2^20 a row drifts 0.26 without them and 0.002 with partial sums of 128 of k. 4096 cubed takes 975 us at 128 by 128 tiles and a K step of 128 in the MX form.
Any other scale type or run is refused by name with the forms the unit takes, a device without the unit names the instruction and the cards that have it, and one operand scaled beside a plain one is refused by name.
On a card with tensor memory (sm_110a) the same source runs on `tcgen05.mma`, where one thread multiplies whole shared tiles of 128 rows by up to 256 columns and the sums live in the block's tensor memory, beside the threads' registers.
The kernel writes no allocation, barrier or phase: the compiler allocates the block's columns once at entry, gives each accumulator its columns and a barrier of its own, lays the codes in the tiles and the scales in tensor memory, commits each product and frees the columns at the kernel's end, and `explain()` names the instruction, the accumulator and the columns.
Its `kind::mxf4` also reads 64 e2m1 codes with two e8m0 scales.
A tile there is at most 128 by 256 and its K step whole instructions, and a loop may zero an accumulator and fill it again. `zeros(T.f32, bm, bn, space="tensor_memory")` places the accumulator of a float16 or bfloat16 product in tensor memory by name (`tcgen05.mma kind::f16`, 16 of k an instruction); left out, such a product stays on `mma.sync`.
A card without tensor memory refuses the placement by name, and so do a product `tcgen05.mma` does not multiply, a placed tile that no product takes, and a product that adds to a placed tile outside the one run that starts at its zeros (products in a row, or the one loop that carries them).
In a `pipelined` loop a product into tensor memory lays its tiles as each step comes and keeps no ring of stages, which `explain()` says.
One session a card, 4096 cubed in 128 by 128 tiles: NVFP4 takes 9.5 ms on the Thor and 1.45 ms on the RTX 5080, and bfloat16 on the Thor 11.3 ms placed against 13.2 in registers; the Thor's route stages every operand twice and is not tuned yet. `krn.lang.nv.tcgen05` is the same unit by hand (`alloc`, `descriptor`, `mma`, `mma_scaled` for the three block-scaled kinds, `commit`, `load`, `store`), over tiles that hold a row's codes packed at the type's own width, 16 codes to 16 bytes under `kind::mxf8f6f4` and 32 e2m1 codes under the `mxf4` kinds. `krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4(a, b, c, sa, sb)` is NVFP4's block-scaled `mma.sync` (`kind::mxf4nvf4.block_scale.scale_vec::4X`) called with a lane's registers as PTX lays them, on sm_120a (sm_121a by the target table, not run): four u32 words of eight e2m1 codes of `a`, two of `b`, four f32 accumulators, and one u32 word of four e4m3 scales for each operand.
It returns the four f32 results, which unpack like a tuple.
A scale byte's top bit must be zero, as PTX reads it unsigned.
A target without the instruction refuses it by name, and the portable form is `Tile.scaled`.
The f16 and bf16 register forms lower to `mma.sync.m16n8k16`.
The s8 and f64 register forms still refuse execution by name.
The leaderboard's NVFP4 matrix-vector product (`tests/bench/B1_nvfp4_gemv`, GPU MODE's three shapes) calls it directly and reads 827, 790 and 775 GB/s cold on the RTX 5080, beside the best library on each: 835 (torch), 770 (nvmath) and 778 GB/s (QuACK).
A copy of a transposed tensor (`b.T.copy()`) reads each tile along the source's own axis into shared memory and writes it along the result's: 4096 square bytes take 29 us on an RTX 5080 where they took 113.

### Warp register transpose

`krn.lang.nv.movmatrix(word)` transposes an 8 by 8 matrix of 16-bit
elements across an entire NVIDIA warp. Lane `l` supplies one `u32`
with the two consecutive elements at row `l // 4`, starting at column
`2 * (l % 4)`. It receives the same positions in the transpose. Each
half-word retains its bits. All 32 lanes must participate. The
[PTX instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-movmatrix)
requires SM75 or newer and PTX 7.8 or newer.

### Tensor memory reductions

`krn.lang.nv.tcgen05.reduce_max(address, columns)` and `reduce_min`
return one FP32 extremum per lane across adjacent tensor memory columns.
All lanes of a warp pass the same base address. The width must be a
compile-time power of two from 2 through 128. Each operation waits for
the load. Callers still own allocation, producer synchronization and
deallocation. Check `krn.Feature.TENSOR_MEMORY_REDUCTION` separately from
`TENSOR_MEMORY`. The compiler enables reductions on sm_103a and sm_110a.

If you also need the inputs, `tcgen05.load_max` and `load_min` return
a tuple with the extremum first and the columns in address order.
For example, a softmax kernel can reuse the scores immediately.

```python
tile = tcgen05.load_max(address, 32)
peak = tile[0]
for i, score in enumerate(tile[1:]):
    weights[row, i] = math.exp(score - peak)
```

For columns alone, `tcgen05.load_columns(address, 32)` returns a
32-tuple. It requires only `TENSOR_MEMORY` and takes the same widths.
All three calls wait for the loaded registers before returning.

The [PTX instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
supports a maximum or minimum across columns. Use separate accumulators
for softmax mass and weighted values. The register and packed online
attention kernels already hold partial scores in registers. They use
shared memory for staging or merging only when the selected plan calls for it.

## Shared matrix loads

On NVIDIA sm_80 and newer, `krn.lang.nv.cp_async` takes the first shared
and global **elements** of an aligned contiguous copy. Use matching FP16,
BF16 or FP32 buffers. Both addresses must be aligned to the copy size
(4, 8 or 16 bytes). Pass a smaller fourth argument to copy that many bytes
and zero the remainder. The caller must provide sufficient storage.

For a block of 32 threads reading 32 rows of eight half words each, use
the following inside a kernel. The copies are private to each issuing thread
until it waits and the block synchronizes.

```python
lane = krn.block.thread_rank()
tile = krn.shared_array(x.dtype, 256)
nv.cp_async(tile[8 * lane], x[lane, 0], 16)
nv.cp_async_commit_group()
nv.cp_async_wait_group(0)
krn.block.sync()
a, b, c, d = nv.ldmatrix_x4(tile[8 * lane])
```

Import `nv` from `krn.lang`. Each lane receives four packed unsigned words
from four 8 × 8 matrices. Use `ldmatrix_x2` for two matrices. Pass
`trans=True` for transposed fragments. All lanes must participate.
Synchronize before overwriting shared data another warp might still read.

## Sampled products and attention

Use a separate packed mask so that a zero dot product still participates in softmax.
For one head, take finite FP32 matrices `q` (M × D), `kt` (D × N) and `v` (N × P)
on one device. Pack the M × N support as CSR, row-sorted COO, ELL or BSR.
Use ones for active positions and zeros for holes and padding. BSR needs both
dimensions divisible by the block side.

```python
from dataclasses import replace

import krn
from krn.la.sparse import Coo, masked_softmax, sddmm

rows = mask.by_row() if isinstance(mask, Coo) else mask
scores = krn.empty(mask.values.shape[0], dtype=krn.T.f32, device=q.device)
weights = replace(mask, values=scores)
scale = krn.T.f32(q.shape[1] ** -0.5)
with krn.trace() as run:
    sddmm(rows, q, kt, scores, masked=True, lanes=32)
    masked_softmax(rows, scores, scale)
    output = weights @ v
```

`PackedRows.slots(i)` yields the column and physical offset. `row(i)` reads the value
there. Existing `Rows` implementations can keep their own iterators. To support
sampling, derive from `PackedRows` and implement `slots` with the same start
and stride arguments.

`Coo.by_row()` checks order and bounds once and shares
the buffers. Keep the indices fixed. Unordered COO still supports direct multiplication.

Packers keep the longest physical row length for scheduling. CSR uses
adjacent pointer differences, ordered COO reuses row counts from packing,
ELL uses its width and BSR counts every column in a stored block.
The hint never bounds traversal. Without a hint the scheduler uses the
average number of stored slots per row. Both measures include padding.
A two-row band of 128 keys in a 128-row matrix has a mean of two and
a longest row of 128. No device readback is needed to choose between them.

For FP32 CSR, ELL and ordered COO products with at least 32 output
columns, the krn implementation can partition one row across four
32-lane warps. The thresholds in stored slots are 8 on Apple, 32 on AMD
and 64 on NVIDIA. Each warp takes every fourth slot. The first warp
sums corresponding columns in 512 bytes of shared memory. A short last
tile still participates in the barrier. The direct call, prepared plan
and trace share the schedule. Other shapes or devices can take the
one-thread-per-output route. The summation order can change rounding.

For 1–16 output columns and at least 128 estimated slots per row,
M4, gfx1201, SM86, SM89 and SM120a can interleave several independent
row sums in one warp. CSR, ordered COO, ELL and BSR inputs use matching
FP16, BF16 or FP32 operands and FP32 sums. On SM89 and on SM86 ordered
COO, adjacent lanes can share a key for even widths. An odd width
keeps all columns in each lane. The reduction uses no shared memory.
Inspect `rows_per_warp`, `warps_per_block`, `columns_per_key`,
`keys_per_step` and `row_tail` on the decision. On SM86 and SM120a,
`reduce_scatter_sum` assigns one column per result lane. Other vector
schedules use `striped_sum`, which replicates the result within each
stripe. Inspect `reduction` and `result_lanes` to tell them apart. Use
`krn.Watch.constraint("row_work")` to stop when a short row
misses the threshold, including calls that took the fallback.

Ordered COO checks both neighbors of an estimated row boundary before
using it. Inspect `row_search` for the exact search method. With
`warp ballot`, 32 lanes test different positions and narrow the search
together. The M4 attention scheduler uses this for ordered COO key tiles
when the longest row exceeds the mean. Other key tiles use binary search.

On M4, SM86 and SM120a, FP16, BF16 and FP32 products above 64 columns
with at least 128 estimated slots per row can use a panel. Inputs and
output share one dtype. Accumulation uses FP32. A lane keeps two
or four sums per row. Two, four or eight warps share a sparse traversal and
combine their sums in shared memory. BSR reuses each right-hand value
across two or four rows within a stored block. Inspect `rows_per_block`,
`columns_per_lane`, `column_panels`, `parts` and `shared_bytes`.

On Thor, matching FP16 or BF16 products with 65–128 output columns use
panels from 256 estimated slots. Outside the matrix and word routes below,
CSR and ordered COO use two warps, ELL four. BSR2, BSR4 and BSR8
share pairs of rows across four, four and eight warps respectively.

Above 128 columns, Thor can reuse one independent FP16 or BF16 block
across 256 columns. Four warps process BSR2 and two process BSR4.
Each step consumes all keys in the block. Inspect `keys_per_step`,
`extra_stripes` and `expanded_blocks`. Keep 64 columns if widening
adds any 32-column stripes, the device size is unknown or the grid
would fall below three blocks per compute unit.

On SM86, SM110a and SM120a, BSR16 can use a warp matrix product for
matching FP16 or BF16 inputs and output, 65–128 columns, at least 256
estimated slots per row and dimensions and slot counts that fit in u32.
Four warps normally split the stored tiles across a 16 × 32 panel
and merge FP32 partials by column in 8 KiB of shared memory. When
the longest row matches the mean and the estimate is below 512 slots,
SM110a uses two warps on 16 × 24 with 3 KiB. SM120a uses four on
16 × 16 with 4 KiB. Inspect `policy`, `wide_threshold`, `instruction`,
`rhs_transpose`, `fragments_per_warp` and `merge`.

Under the same size and dtype limits, BSR8 and CSR with
`common_rows=8` and complete eight-row groups use the transposed
product `B.T @ A.T`. Each warp gathers 16 keys at a time, fills unused
keys with zeros and accumulates 8 × 16 output fragments. Only CSR
needs a block vote on live row lengths and ordered keys. A failed
vote sends that group to independent warps. The trace reports the rule.
Counting groups on each branch would require device instrumentation.

SM86 and uneven SM120a rows use four warps over 32 columns.
Other BSR8 panels use four over 64 columns. Remaining CSR panels span
128 columns with four warps, or two for uneven rows on Thor. Inspect
`operand_order`, `key_check`, `key_tail`, `fallback` and `shared_bytes`.

For independent CSR, ordered COO and ELL under the same limits, a contiguous row-major RHS
with eight-byte alignment and a width divisible by four can use
64-bit reads. Its flat word count must fit in u32. Inspect `rhs_words`
for alignment, stride or width restrictions. A scalar panel handles
ineligible views.

For up to 65,536 RHS words, the kernel packs the word offset and
FP16 or BF16 weight into a register. Each warp handles one row. For
each group of 32 keys, one shuffle per key delivers both fields.
A scalar loop finishes the tail. The row object supplies `span(row)`
and `locate(row, cursor)`. CSR uses pointers, ordered COO checks
proposed boundaries and searches when necessary, and ELL advances
by the number of rows. Inspect `row_lookup` and `slot_stride` for
these rules. The product reads the original compressed buffers.
On SM86, `spmm_halves` divides each full CSR group between two
16-lane groups. Each lane accumulates eight FP32 results. A shuffle
with XOR distance 16 exchanges four partials before the scalar tail.
The changed summation order can change rounding. Each warp owns one row.
Use 16 warps per block when the rows appear uniform and the row count
exceeds eight times the device's compute unit count but fits within
sixteen times that count. The larger block then brings the grid down
to at most one block per compute unit. Otherwise use eight warps.
This heuristic affects grouping only. The kernel reads the actual
row bounds even if a length hint is stale. Inspect `compute_units`,
`row_blocks`, `block_policy`, `groups_per_warp`, `lanes_per_group`,
`metadata_batches`, `prefetch_keys` and `merge`. Other eligible
packed panels use `spmm_pairs`.

For larger operands, ordered COO and ELL retain scalar
panels. CSR uses `spmm_words` to send the fields separately. Thor and SM86 still process two rows per block. SM120a
splits one row between two warps and merges in 1 KiB.

### Wide sparse products

On Apple M4, `a @ b` can reuse the right operand across rows at
65–2,097,120 output columns and at least 256 estimated slots per row.
The upper bound comes from the 65,535-group grid limit at 32 columns.
CSR, ordered COO, ELL, BSR2 and BSR4 need a hint of eight shared
rows. The block checks their lengths and ordered columns on each
launch. If the keys differ, each warp processes independent rows.
The scalar path uses four warps for eight rows or two warps for
sixteen. Each block spans 128 columns.

One SIMD group can accumulate a panel in 8 × 8 FP32 fragments.
BSR8 and BSR16 supply the tiles directly. For CSR, ordered COO,
ELL, BSR2 and BSR4 the device checks each proposed tile before use.
The values must be contiguous. The right operand and output
must have unit column stride.
At 65–128 columns, FP16 and BF16 use the largest panel in
64, 48, 40, 32, 24, 16, 8 that divides the whole eight-column tiles.
At width 100 this gives two 48-column panels and four remaining
columns. At these widths FP32 selects a panel of 24, 16 or 8 columns
and distributes stored or verified tiles round-robin
over four FP32 fragment accumulators. It adds opposite pairs to
shorten each reduction. Inspect `fragment_chains` and `merge`.
If rows cannot share keys, independent unblocked rows can use four
FP32 sums per column. Inspect `sums_per_column` and `sum_slots`.

Above 128 columns the first of 64, 40 and 32 that divides the width
wins. If none divides the width, outputs up to 1,024 columns keep
the scalar path. Wider outputs take 64 columns at a time.
When fewer than eight columns remain in an indexed panel,
each output uses eight FP32 FMA chains merged in pairs. Larger
partial panels use staged fragments. See `tail_instruction` and
`tail_fma_chains` for the selected edge path. Inspect `partial_panel_width` in
`decision.constraints()` for this choice and `column_tail` in the
panel parameters for the number of remaining columns. Full tiles
load directly from device memory.

For layouts without stored 8 × 8 or 16 × 16 blocks, packing
records `tile_side` when every row has the same
stored length and the columns form complete aligned 16 × 16 or
8 × 8 tiles. This is a hint. On every execution, one GPU block
per group verifies the live row spans and every column. It writes
one flag per group and one index per tile. The product reads the
flag and uses independent row traversal for any failed group.
A prepared plan retains its workspace and refreshes its contents
on each replay. No readback of the flags is needed.

CSR and ordered COO use a reshape of the existing values.
ELL, BSR2 and BSR4 reorder their stored values during validation.
Neither path expands missing entries. Inspect `tile_index_bytes`
and `reorder_bytes` for the workspace sizes. The validation stage
is included in both warm and sustained time.

Inspect `plan.decision.constraints()` for `unit_tiles` and
either `full_panel_columns` or `partial_panel_width`. The decision parameters
include `instruction`, `fragments_per_warp`, `columns_per_warp`
and `shared_bytes` for the matrix path. Scratch includes the
staged fallback and alignment padding. The decision reports the
guard and fallback policy. Individual live flags stay on the GPU.

For `a @ b` on SM86 and SM120a, FP16 and BF16 matrix panels can span
129 to 1,048,560 columns. The upper bound fits 65,535 blocks even at
16 columns per block. The row estimate must reach 256 stored slots.
Independent rows keep their own limits for packed word reads.

CSR, ordered COO, ELL, BSR2 and BSR4 need complete groups of eight
rows with `common_rows=8`. Each block verifies current lengths and
ordered keys before reusing the right operand. A failed vote sends
only that group through independent row products. BSR8 and BSR16
share keys within each stored block. ELL uses the first row of the
current group for column indices. Two successive weights in a row
are separated by the matrix height in memory.

For uniform work on SM86 and SM120a, estimate the number of independent
blocks with one warp each. If that reaches 32 blocks per compute
unit, skip the shared reduction. Smaller grids keep their base schedule,
which can split keys across warps. Inspect `panel_blocks`, `uneven_panel`, `value_stride`,
`parts`, `merge` and `shared_bytes` on the applicable routes.

When two eight-row groups still provide that many independent
blocks, one warp can share the right operand across all sixteen rows.
It checks the live keys and lengths before loading a fragment. If the
groups differ, it handles each half separately. A mismatch within a
half sends just that half to independent rows. BSR8 shares keys
within each half by construction. BSR16 uses its stored tile directly.
In a pair, each half holds four fragments for BSR or SM86 CSR, six
for the other row layouts. Inspect `pair_blocks`, `pair_tail`, `fragments_per_group`, `fallback`,
`fallback_key_check` and `fallback_row` to see which checks apply.

FP32 products can share the right operand across eight rows even
when BSR stores smaller blocks. The same live checks protect replay.
On SM86, SM110a and SM120a, wide FP32 BSR16 can reuse one
128-column panel across all 16 rows. Each of four warps advances
by two keys per step within a block. The eight-row schedule stays
available when fewer than three blocks per compute unit would
remain. Inspect `compute_units`, `expanded_blocks` and `extra_stripes`.

By default `sddmm` samples every stored slot, including explicit zeros. Masked mode
skips holes and writes zero there. Softmax overwrites scores in place and leaves
empty rows zero. Keep scores separate from the mask. The three stages reuse
compressed storage.

## Flexible attention

Use `krn.nn.attn` for self-attention, cross-attention and grouped queries.
Python functions, lambdas and decorated kernels all work as score and
mask callbacks, including inside the composition helpers.

```python
def layer(q, k, v, radius, offsets):
    def nearby(b, h, i, j):
        return i - j < radius

    return krn.nn.attn(
        q,
        k,
        v,
        causal=True,
        mask=nearby,
        score_mod=lambda s, b, h, i, j: s + offsets[j],
    )
```

Place the function in a source file or a notebook with readable source.
The compiler reads the callback expression and binds closure cells on each
call. A scalar such as `radius` specializes the kernel. A tensor such as
`offsets` supplies a live operand. The source cache holds no closure data.
To freeze a value when Python creates the function, use a default,
for example `lambda b, h, i, j, window=radius: i - j < window`.
The decision records `mask_mod.default.window`. Keyword-only defaults
also work. A tensor default passes the original operand and the trace
describes its layout. A reassignment outside the callback leaves the
default alone. Python evaluates the default expression once.
The callback must be synchronous and use expressions krn can lower.
A callable object or a bound method needs a plain function wrapper.

| Call | Inputs |
| --- | --- |
| `attn(q, k, v)` | Three tensors, K in its original orientation |
| `attn((q, k, v))` or `attn(q, (k, v))` | A tuple of existing tensors |
| `attn(qkv)` or `attn(q, kv)` | Contiguous row-major tensors stacked on a leading axis of size 3 or 2 |

Without `segments`, each component has shape `[T,D]`, `[H,T,D]` or `[B,H,T,D]`. Use one rank and one
dtype (FP16, BF16 or FP32). Rank three means heads. Q and K share a feature
width. K and V share a sequence length and head count. All batches match.
A query head `h` reads KV head `h // (Hq // Hkv)`, so Hq must be a multiple
of Hkv. One KV head gives multi-query attention. Stacks use views and shared
heads read the original K and V. The result has Q's shape with V's width.

```python
import inspect
from functools import Placeholder, partial

import krn


@krn.kernel
def nearby(b, radius, h, i, j):
    return i - j < radius


@krn.kernel
def distance(score, b, h, i, j, slope):
    return score - krn.T.f32(i - j) * slope


window = partial(nearby, Placeholder, 128)
adjust = partial(distance, slope=krn.T.f32(0.0625))
inspect.signature(window).bind(0, 0, 17, 13)
local = partial(krn.nn.attn, causal=True, mask_mod=window, score_mod=adjust)
with krn.trace() as run:
    y = local(q, (k, v), mask=rows)
choice = run.decision("attention")
assert dict(choice.parameters)["mask_mod.1"] == "128"
```

Use module scope for these explicit `@krn.kernel` declarations. Python fills the
[`Placeholder`](https://docs.python.org/3.14/library/functools.html#functools.Placeholder)
with the batch index. `Signature.bind` checks the Python call without running it.
krn compiles the callback when it specializes the attention kernel. Bind
a number to specialize a constant or a tensor to read a live lookup table.
Changing a bound scalar changes the decision. Tensor bindings record structure
only, so replacing data with the same layout can reuse the schedule.
Inspect `choice.bodies` for callback names and `choice.parameters` for
positional slots and keywords. This works with segmented inputs too.

Here the causal rule (`j <= i`, aligned at the upper left) and the window
intersect the shared packed pattern. A packed `mask` uses the sampled
product's nonzero rule. Alternatively pass a boolean tensor (true keeps a
key) or a compiled predicate as `mask`. A predicate can also go in `mask_mod`
alongside a tensor or packed pattern. Boolean masks and floating-point
`bias` tensors have two to four axes, broadcast from the right to
`[B,Hq,Tq,Tk]`. Singleton axes stay in their original storage.

Each visible key contributes `score_mod(scale * dot(q, k) + bias, b, h, i, j)`.
The defaults are inverse square root of Q's width, zero bias and identity
modification. Explicit `scale=0` keeps the bias. Both callbacks run inside
the kernel and must use operations krn can compile. Return a finite score or
negative infinity to exclude the key. A fully masked row returns zero. Use
finite inputs.

### Composing attention callbacks

[Example 660](../examples/working/660_dense_customize_attention_scores.py)
checks document boundaries against a closed form and a NumPy reference.
Its compressed window limits the keys the kernel visits. Two predicates
further restrict them. The first transform halves each biased score,
then the second adds one to the diagonal.

```python
keep = partial(same_document, documents=documents)
predicate = krn.nn.and_masks(krn.nn.causal, keep)
modify = krn.nn.chain_scores(soften, favor_self)
with krn.trace() as run:
    y = krn.nn.attn(q, k, v, mask=pattern, mask_mod=predicate, score_mod=modify)
fields = dict(run.decision("attention").parameters)
assert (fields["score_mod.0"], fields["score_mod.1"]) == ("soften", "favor_self")
print(fields["mask_mod.1.documents"])
```

Use `or_masks` to accept a key when any predicate passes. For example,
`and_masks(causal, or_masks(first_key, window))` keeps the first key
and the causal part of a window. A union cannot restore a key absent
from the packed pattern. Each combinator takes two or more callbacks.
The arguments combine from left to right. With three score functions,
the first appears at `score_mod.0.0`, the second at `score_mod.0.1` and
the third at `score_mod.1`. Inspect a bound constant or tensor layout
by following its positional slot or keyword below that path.

Before launch, use [Python inspection](#python-inspection-and-debugging)
on the same callback. A partial exposes its callable through `.func`.
`bind_partial` names the arguments already supplied. The public signature
of the chain is `(score, *position)`, so binding the chain alone cannot
validate the arity of each nested callback.

```python
import inspect

bound = inspect.signature(modify.func).bind_partial(*modify.args, **modify.keywords)
assert bound.arguments["first"] is soften
assert inspect.unwrap(bound.arguments["second"]).__name__ == "favor_self"
```

To follow the call from Python, pass a host function to
`trace.Trace(trace=0, count=1).runfunc(run.runfunc, project, x)` with a
fresh `run = krn.Trace(...)`. Python counts the lines in `project`.
krn records the schedule. A `bdb.Bdb(backend="monitoring")` inside `on_event`
reads the selected schedule ID. The callback bodies are inlined on the device, so stepping
through Python stops at the host event.

These are `functools.partial` objects. A module-level `@krn.kernel` can
itself accept another compiled callback as a bound argument. The compiler
inlines the nested calls and passes each captured tensor as a live operand.
A callback can forward `*position` to another device call. The compiler
knows the number of arguments at the call site. Indexing the variadic
tuple and unpacking `**kwargs` remain unsupported.

Packed attention records a private copy of constant callback bindings.
Rebuilding the same chain can replay the launch. Changing a keyword or
a boxed scalar, including the sign of zero, changes the match. Nested
tensor bindings take the ordinary launch path to read the live buffers.

### Profiling a replay with Python

To see where Python spends time, warm the call first. Use
[`cProfile.Profile.runcall`](https://docs.python.org/3.14/library/profile.html)
to keep the result and inspect a schedule from the same invocation.

```python
import cProfile
import pstats

call = partial(krn.nn.attn, q, k, v, mask=pattern, score_mod=modify)
profile = cProfile.Profile()
run = krn.Trace()
y = profile.runcall(run.runfunc, call)
print(run.decision("attention").schedule_id)
print(run.select(krn.Watch(kind="replay", route="held")).events)
pstats.Stats(profile).strip_dirs().sort_stats("tottime").print_stats(10)
```

An empty replay selection means the trace saw no held launch. Compare
the bindings with the last call and check for tensor arguments or a
different packed pattern. To profile many repeats, call
`profile.runcall(call)` in a loop without tracing. [Time submission and
completion](#timing-submission-and-completion) separately with both tools
disabled.

### Replaying views of structured operands

An operation such as `a @ b` can unpack a frozen sparse operand and pass
its index buffers or a reshape of its values to a kernel. A fresh view
of the same field can reuse the recorded work. The runtime borrows the
tensor through a weak reference while the caller holds the structure.
The launch reads the current buffer and produces a fresh output.
Replacing the structure requires its own recording. When a standalone
argument aliases a field, the recorder declines the ambiguous binding.

Use `run.select(krn.Watch(kind="replay", route="held"))` to check reuse
of the whole call. A cached kernel launch alone does not establish that
the surrounding Python dispatch was reused.

### Replaying packed attention

For `krn.nn.attn(q, k, v, mask=pattern)`, pass three tensors and a
packed pattern directly. With the default options, the replay checks
these four arguments. Changing the scale, enabling causal attention
or supplying a modifier takes the full argument path. Both paths
check ranks and report the selected schedule through `krn.trace()`.

For repeated COO calls, pass
`mask.by_row()` once and keep the resulting view. When packing from an array,
`krn.la.sparse.coo(device, support, ordered=True)` creates that same
`OrderedCoo` type directly. Its three buffers have the same size as COO.
Keep both index arrays unchanged. A raw `Coo` checks order and bounds
on every attention call. The decision names the traversal and validation.
Repeated calls can alternate up to four fixed compressed inputs. The
runtime checks two recordings per input before replay. It checks fixed
descriptors by identity and tensor arguments by view, device and storage
sharing. A previous `bind` or `explain` with a different output can still
warm a compatible launch. Traces distinguish a whole call
(`route="held"`) from a single pinned kernel.

With equal head counts and default settings, full and causal calls use
the standard dispatcher. Passing three four-axis tensors skips unpacking
and view normalization. Both paths validate the operands and report the
same reflected decision. The four-axis `krn.nn.attention` and
`krn.nn.flex_attention` entry points remain available. Other calls
accumulate the maximum, exponential sum and weighted values online. They use
the same row-length hint as matmul. GPUs with shuffle support use one
thread below eight slots, one warp from eight and four warps from 64.
On NVIDIA, when query and value widths each equal one warp, the thresholds
are two slots for one warp, 32 for four and 96 for eight. When the query
fits a warp exactly, each lane loads its query feature once before visiting
keys. The trace records `query_preload` and the selected thresholds.
Warps visit disjoint slots. With multiple warps, `merge=shared_peak`
means the first warp finds the maximum of all partial scores, rescales
each FP32 state once and sums the contributions. The CPU
uses one thread. Compare schedules with `lanes=1` or a multiple of the GPU
warp width (1, 2, 4 or 8). A custom predicate alone still visits every key.
A packed mask bounds traversal.

A standard full or causal call has three kinds of body. `rows` gives each
query row a block. `registers` multiplies tiles on the matrix unit, 64
query rows a block on NVIDIA and 16 on Apple, and keeps every sum in
registers. Portable products take the rest. Rows and tiles can split the
keys of a row into up to 64 ranges, which a second launch, `join_ranges`,
folds. Inspect `parts`, `workspace_bytes` and `merge.kernel` on the
decision. `groups`, `group_lanes` and `step_keys` describe a `rows` block.

In FP16 and BF16 a weight is rounded once, to V's type, and the products
add in FP32. On SM86, SM89 and SM120a an FP16 call of 512 keys or more
adds the products of one key tile in FP16, which those cards do twice as
fast, and the tiles in FP32. Inspect `accumulator`. Setting
`reproducibility=krn.Reproducibility.REPEATABLE` keeps FP32 throughout.

For CSR, COO, ELL and BSR masks, `key_tile=` controls how many scores
a warp combines before rescaling its online state. With `key_tile=1`
the kernel streams individual keys. Tiles of 2, 4, 8 or 16 need a
cooperative GPU warp with up to four features per lane on each side.
Two-key tiles on SM86 and SM120a accept up to 32 features per lane.
For example, width 100 takes four stripes of 32 lanes. The last stripe
uses four lanes. The warp keeps the query in registers and applies each
score once to all stripes. Unused lanes contribute zero and skip output
writes. The trace reports `score_passes`, `query_pad_lanes` and
`value_pad_lanes`. A tile
request can promote a short row to one warp. Incompatible pins raise
`ValueError`. The packed cursor uses `span(row)` for the half-open range
and `locate(row, position)` for the key and physical slot. Tail entries
and excluded keys contribute zero. Empty rows return zero.

At full warp width, CSR on SM86, SM89 and SM120a uses eight keys when the row estimate
reaches both 16 slots and eight per partition. Other packed layouts on
SM86 use four from 64 slots. For widths above one warp through four
warps, SM86 and SM120a use four keys from 128 slots. At the same
threshold on SM86 and SM120a, widths 129–1,024 normally use two keys. All stripes share a
maximum and denominator per partition. Warp zero combines the results
in shared memory.

### Schedules from a device's numbers

krn times nothing at run time. Before a launch it prices each way to cut
the call and takes the cheapest. The price counts what a launch asks of
any device: its blocks, the reads and instructions that wait for one
another, the instructions its warps issue and the bytes they read. The
costs of those steps were fitted once, over the sweeps of several
devices, and name none.

`krn.hw.pace` turns the counts into time with numbers measured once a
device: what a launch adds, how long an instruction and a read take, how
many instructions a unit issues, and the bandwidth of one unit and of all
of them by working set. A new device needs one run of
[`pace.py`](../tests/hardware/heuristics/pace.py). Until then it borrows
the numbers of its vendor's nearest generation.

The working set is that of the blocks that run at once. Heads run one
after another, so each byte of their keys comes from memory once and
later from the cache that holds the few heads in flight. Pricing all 16
heads of 10 MB as one working set made krn's tile look 2.3 times slower
than it is on an M5 Ultra.

Dense rows on every GPU of NVIDIA and Apple, and Apple's tiles, are cut
this way. So are NVIDIA's tiles and packed masks of up to 1,024 features,
where one kernel, `listed_rows`, takes every packed layout, mask
function, bias and score function. The lanes of a warp look up a window
of slots together, so a key that a filter rejects costs a lookup and no
load.

Four NVIDIA generations keep the measured rules below until their times
are checked against the price: SM86, SM89, SM120a and SM90a (RTX 30, 40
and 50, and A100 to GH200). So do AMD and Intel. A GPU nobody measured
gets the price and not another card's rules.

### Rows of a loop

A kernel that walks the rows of a tensor, as `for i in items(len(x))` with `x[i, :]` in its body, names no threads.
krn places each row by the threads the device runs at once (`target.thread_slots`) and by its pace:

- A row of up to 16 values belongs to one thread, and one of up to 8 a lane to a group of lanes. Where each unit has 16
  rows or more, those groups share blocks, and the shared memory of a block, on the devices that gain from it. Fewer rows
  would not divide evenly over the units. Folds of at most 256 bytes stay on a thread.
- A longer row is one block of as many threads as the device runs at once for each row, from one group to 512, while a
  thread keeps 16 to 256 values. A running sum keeps about eleven a thread, in at most `scan_threads`.
- A fold that makes several values, as attention does, shares them out over the groups of the block, or gives each thread
  one where it strides through memory or its lines are short (`lone_bytes`). Such a row takes an eighth of the threads
  that the device runs at once for each row, and at least 128. Threads with a value each are never more than the values
  while the rows fill a twelfth of the device. With fewer rows several share a value, one for every 16 elements read.
- It is cut over several blocks where one block would walk it for longer than the launches the cut adds. The walk is the
  larger of its bytes over a unit's bandwidth and its operations times the time each takes.
- A cut makes as many blocks of 128 threads as fill the device four times, so that its units end together.
- A row that is read more than once, as a softmax reads it, stays whole when the rows fill the device's units: it then
  comes from the cache the second time, where a cut row would come from memory again.
- Columns, and other lines that lie side by side in memory, go to threads that read their neighbours' values together. A
  long column is cut into about as many pieces as a piece has values, and a second launch folds their totals. krn prices
  the pieces, one thread a column and one block a column by the device's pace, and takes the cheapest.

A loop over single elements takes 256 threads a block, with one element a thread while the device has a thread for each
and eight beyond.

A long row that is read more than once stands in the block's shared memory. Where its length divides evenly, each thread
moves four neighbours there as one vector, so the lanes of a group do not wait for the same bank. `explain()` names the
line of a load or store that still waits.

[`choices.py`](../tests/hardware/heuristics/choices.py) checks these rules, and the facts of a target that shape the
code. It times ten small kernels as krn plans them, then with one choice at a time made another way, and prints what
krn's own choice loses to the best. Run it on a new device (`--arch` names one of several), and after a change of a rule.
Five more kernels (`UNSEEN`) serve no rule: no number was chosen on them, so what they lose is what a new kernel can
expect.

### Bounded score panels

On cooperative 32-lane GPUs, the automatic packed path can share
scores even when a query is too wide to preload. This option follows
the specialized register and matrix routes. It needs random access
to packed rows, more than 64 value features and at least 128 estimated
slots. Explicit `lanes` or `key_tile` requests keep their original behavior.

Eight warps share a 256-key tile. Each warp computes 32 scores. The
block stores the current indices and weights, reduces the peak and
mass, and rescales its FP32 accumulators as new keys arrive. Masking,
bias and the score function use the original coordinates. The last
tile may be short. A fully excluded row produces zeros.

Each lane holds at most 40 output columns. Above 10,240 columns the
block interleaves panels in groups of 256 features. Only the last
column per lane can cross the boundary. Query and value widths can differ.

If the estimated row fits four key tiles, one block keeps its weights
and key indices in shared memory across panels. It also saves the scale
between successive tiles so each panel uses the same running softmax.
The block checks the live row length. If the estimate was too short,
it recomputes the scores for each panel of that row. Larger estimates
use independent blocks from the start.

#### Sharing keys across queries

Sparse packing looks for equal ordered key sets in groups of eight
rows, then four. The number in `common_rows` is a hint. The kernel
checks the live columns before sharing them. BSR rows inside a single
block share indices by construction.

Use a diagnostic call to see how the same plan responds to changed rows.

```python
with krn.trace(branches=True) as run:
    result = krn.nn.attn(q, k, v, mask=rows)
for event in run.select(krn.Watch(kind="branch")).events:
    branch = event.branch
    if branch:
        for check in branch.checks:
            print(check.name, check.passed, check.tested)
```

Blocks that fell back record `shared_columns` and `full_first_span`.
If both passed, a stored zero forced the fallback.

`grouped_panels` streams keys and values once for adjacent queries.
It needs a compatible block size or a hint that neighboring rows share
keys. The query count must be divisible by the group size. The
estimated row must fit one key per thread, usually 256 keys.

On RTX 3090 and RTX 5080, a packed mask can share eight
queries when both widths are 769–1,024 and the row estimate reaches 128.
Each lane holds up to four value columns per query and streams four
features at a time. Score modifiers and bias still apply independently.
Causal attention, extra masks and explicit tile choices bypass this path.

For FP32 on SM86 and SM120a, 257–512 estimated slots use 16 warps
when the same eight-query checks pass. Each warp votes on the live
keys of its queries and streams four keys at a time. A group of four
is skipped only when all eight queries reject all four keys. The GPU
checks final scores separately before loading values. Inspect
`panel_slots`, `shared_keys`, `key_filter` and `score_cache_slots`.
The decision describes these tests. Individual votes stay on the GPU.

If queries cannot share a panel, wide unmasked FP32 BSR can skip
empty strips before the dot product. Inspect `constraints()["empty_strips"]`.
On SM86, at least 40% empty strips selects two warps checking two
keys at a time. On SM120a, at least 33% selects eight warps checking
one key each. A changed mask can invalidate the estimate. The GPU
always tests live values. ELL and less padded BSR share weights
between two warps.

The reflected `score_reduction` names the collective used to combine
dot products and softmax masses. `warp.sum` can use the Metal SIMD
sum with native reproducibility. Other targets can use shuffles.

Inspect `dot_keys` for the number of keys using the same query feature.
At these widths the eight-warp NVIDIA tile streams one key and accumulates two
values per iteration. The sixteen-warp tile accumulates one value at a time.
Above 1,024 features Apple's tile streams eight keys and accumulates one
value per iteration. Each lane keeps its own mask slot and broadcasts the
column with `warp.shfl`. The lane applies bias and the score modifier to
its key for each query after reducing the dot product. Tail lanes discard
their dot products before the group reduces the maximum.

Inspect `score_owner`, `key_exchange` and `value_guard` for these choices.
With multiple keys per step, a block skips per-value guards only if every slot exists and
every final score differs from negative infinity. A single rejected
score keeps the guards for the entire block. This prevents a masked
NaN from reaching a query that excluded its key. Reflection reports
the condition. The vote stays on the GPU.

When both widths exceed 1,024, inspect
`plan.constraints()["multi_key_peers"]` for the available and required
group sizes. The planner uses the larger of the BSR side and the hint
for matching rows. It still checks group alignment and the query tail.

| GPU | Queries per block | Keys per step |
|---|---:|---:|
| RTX 3090 | 4 | 4 |
| Thor and RTX 5080 | 8 | 4 |
| M4 Pro and R9700 | 8 | 8 |

Each step streams four query features. Each lane accumulates up to eight
value columns per query. With 256 threads, width 10,000 takes five
panels and width 100,000 takes 49. The block retains scores across panels.

On RTX 3090, `multi_key_width` limits this path to 10,240 features on
both axes. Beyond that limit it streams one key at a time. At width
100,000 this uses 40 panels.

With a causal mask or a predicate, a multi-key group checks visibility
before reading features. Each lane holds one bit per query for its key.
A warp ballot combines the lanes. When no query accepts any key in a
step, the warp skips its dot products. Otherwise the group shares the
features and applies each query’s own mask, bias and score function.
A value whose final scores are all negative infinity is skipped across
all panels. A value visible to just one query still participates in that
query’s result.

Use `run.select(krn.Watch.parameter("key_filter", "peer ballot"))`
to find these decisions. `dot_guard` names the test, `skip_empty_keys`
gives the number of keys per step and `value_skip` describes the later
check. These fields report the compiled policy. The votes and the
number of skipped steps stay on the device.

For smaller groups the planner also tries one key at a time. On RTX 3090
and R9700 it can share four or two queries with ten columns per lane.
R9700 increases this to 20 for FP32 above 10,240 on both axes. Thor, M4
and RTX 5080 share two queries with 20 columns per lane. RTX 5080
streams 16 features at a time above 10,240 query features.

The block checks that the live keys fit and the rows have equal lengths
and identical keys in the same order. Rows within a BSR block share
keys by construction. Each query keeps its own mask, score modifiers,
peak and mass. A masked value cannot introduce a NaN into a peer's
output. If the checks fail, the same block processes each row separately
with `score_panels`. An oversized row recomputes scores for each panel.

Inspect `rows_per_block`, `key_check`, `fallback` and `shared_bytes` in
the attention decision. On the single-key GFX1201 path, `wide_group`
records the FP32 feature threshold. Use `krn.trace(branches=True)` to
record the path each block took.

For `grouped_panels`, `mass_reduction` describes how the softmax
denominator is summed. Each warp publishes one FP32 sum per query.
Adjacent sums merge in pairs, with an unpaired sum carried forward.
For twelve warps, `mass_levels` is four (12 → 6 → 3 → 2 → 1).
`value_reduction` describes the separate sequence of fused
multiply-adds for each output feature. On fallback, `score_panels`
processes one row at a time and adds warp sums in order.

#### Independent query panels

When the estimate fits one key tile, the automatic schedule can reduce
the number of live accumulators per lane. Each row in the table applies
above the stated value width. Explicit lanes and key tiles bypass it.

| Target | Type | Above | Columns per lane | Keys per step | Query features per step |
|---|---|---:|---:|---:|---|
| GFX1201 | FP16, BF16 | 2,560 | 10 | 2 | 8 |
| SM86 | FP16, BF16 | 5,120 | 20 | 1 | 4 |
| SM120a | FP16, BF16 | 10,240 | 20 | 2 | 16 for CSR and ordered COO, 8 otherwise |
| SM120a | FP32 | 10,240 | 20 | 2 | 16 |

Inspect `wide_values` and either `paired_value_tiles` or `resident_tiles`
for the width and tile checks. `single_panel` gives the chosen capacity.
`value_unroll` and `value_columns_per_lane` describe the actual work.
Preloaded queries skip the streaming loop. A row that needs more
space still takes the checked overflow path.

```python
with krn.trace() as run:
    result = krn.nn.attn(q, k, v, mask=pattern)
choice = run.decision("attention")
facts = dict(choice.parameters)
passes = facts["score_passes"]
limits = choice.constraints()
```

For this route, `query_registers` tests whether the query fits four
features per lane. Otherwise `query_stream` is 1 and `query_unroll`
counts the number of features each lane processes per full loop step.
The final step handles the tail in the same reduction order.
`value_panels` counts output panels. `score_passes` gives the planned
number of score evaluations per key. `score_cache_slots` is the row
capacity and `score_cache_check` describes the guard. A row that
overflows takes `overflow_score_passes`. Reflection reports both paths
without reading back a device counter. `value_pad_lanes` counts unused
output positions and `shared_bytes` includes alignment.
`key_index_preload` records whether lanes broadcast validated key indices.

### Short attention vectors

For packed masks with query and value widths up to 16 and a row
estimate of at least 128 slots, `lane_keys` distributes keys across lanes.
Each lane keeps its own FP32 vector, running maximum and softmax mass.
After reducing the maximum, the warp rescales the vectors and masses.
Every lane needs the total mass. Only one lane needs each output column.
`reduce_scatter_sum` pairs lanes by XOR, exchanging complementary
columns at each step. The ten-column case on a 32-lane warp uses
5 + 3 + 2 + 1 + 1 vector shuffles instead of 50. The maximum and
mass reductions are separate. For odd widths, only lanes assigned a
real column write a result. Inspect `reduction` and `result_lanes`
with `krn.trace()`.
The estimate uses the larger of the declared longest row and the mean
physical row length. Empty rows still return zero.

| Device | ELL rows per block, up to | Other packed layouts |
|---|---:|---|
| Radeon R9700 | 16 | Up to 16 independent queries |
| RTX 3090 | 2 | Two warps from 256 slots |
| RTX 4090 | 8 | Two warps from 256 slots |
| RTX 5080 | 16 | Two warps from 256 slots |

Independent queries use one warp each. The block height falls to a
power of two that divides the query count. In a split row, each warp
visits a disjoint set of keys. The block stores the two partial vectors,
peaks and masses in one aligned shared array. Each output thread
combines the partials relative to their joint maximum. This preserves
the original score and mask callbacks without storing a score matrix.

```python
from krn.profile import Profiler

split = krn.Watch.constraint("vector_split", passed=True)
with krn.trace() as run:
    output, profile = Profiler.capture(lambda: krn.nn.attn(q, k, v, mask=pattern))

selected = run.select(split)
decisions = selected.decisions("attention")
work = selected.work(profile)
```

Inspect `decision.constraints()` for `vector_features`, `row_work`
and either `vector_split` or `row_group`. The latter compares the
largest power of two dividing the query count with the preferred
block height. Look up `grid_blocks`, `threads_per_block`, `parts`,
`rows_per_block`, `merge`, `shared_bytes` and `shared_padding_bytes`
in `dict(decision.parameters)`. A split reports `merge=shared_vectors`.
Explicit `lanes` or `key_tile` requests bypass this policy.

### Eight shared queries

On SM86, SM89 and SM120a, automatic FP16 and BF16 attention
first considers eight shared queries.
Query and value widths must each be even, from 64 to 128 on SM89 and
SM120a and from 66 to 128 on SM86. The schedule needs at
least 256 estimated key slots and groups of eight rows with common columns.
For ELL and BSR, inspect `empty_strips_percent` and `panel_guard`.
On SM86, SM89 and SM120a the matrix schedule normally uses a warp vote
at 33–49% empty strips. Inspect `panel_guard_reason` for the exception.
On SM86, FP16 ELL with seven query and seven value panels (both widths
98–112) avoids the vote to limit local memory. At 50% or more the
scheduler prefers key windows.
These thresholds apply to packed values alone. Adding a causal rule or
mask predicate enables a vote on visible keys. Every lane tests two
queries against two keys, including the tail bounds and current mask values.
If all 128 pairs fail, the warp skips both matrix products for the panel.
Otherwise the score callback runs only for accepted pairs. The same tests
run on replay. A score callback can still return negative infinity, so the
vote cannot predict every empty result.

```python
voted = krn.Watch.parameter("panel_guard", "warp vote on visible keys")
preloaded = krn.Watch.parameter("key_filter", "preload")
with krn.trace(where=voted | preloaded) as run:
    out = krn.nn.attn(q, k, v, mask=pattern, causal=True, mask_mod=predicate)
for choice in run.decisions("attention"):
    print(choice.implementation, choice.schedule_id)
```
A `lanes` or `key_tile` pin also bypasses the matrix route.

```python
matrix = krn.Watch.parameter("matrix", "mma.sync.m16n8k16")
with krn.trace() as run:
    output = krn.nn.attn(q, k, v, mask=pattern, score_mod=adjust)

plans = run.select(matrix).decisions("attention")
reasons = dict(run.decision("attention").refused)
```

Each warp processes 16 keys at a time and keeps per-query FP32
softmax statistics. Eight warps merge their output panels in shared
memory. Inspect `query_panels`, `value_panels`, `weight_terms`,
`shared_bytes` and `fallback_when`. If a group fails the column check
or has a nonfinite partial result, its warps recompute the eight
queries independently. The decision describes that condition.
The device evaluates it without sending a per-block result to Python.

### Window and row schedules

A `key_filter` of `live ballot` means each lane tests one packed slot
and the warp combines those votes into a 32-bit mask. The warp reads
K and V only for the set bits. It takes the lowest remaining lane each
time and shares its key across the warp. An empty vote skips up to 32
key vectors and their dot products. The loop limit comes from the number
of set bits, so no host scan or intermediate key list is needed.

For packed CSR, ordered COO, ELL or BSR with a causal flag, tensor mask
or mask function, this route applies when both feature widths are
769–1,024 and the estimated row length reaches 256 slots. On SM86, SM89
and SM120a it uses four warps for FP16 or BF16. SM89 also uses
four warps on wide FP32. For ordered COO on SM120a, four warps read
aligned 64-bit words. Unaligned rows use
eight warps and scalar loads instead.

An explicit `key_tile` or `lanes` setting bypasses this choice.

The maximum of the mean and longest declared row length selects
the schedule. The loop reads the actual row bounds on every replay.

```python
with krn.trace() as run:
    y = krn.nn.attn(q, k, v, mask=pattern, mask_mod=lambda b, h, i, j: j <= i)
choice = run.decision("attention")
bounds = choice.constraints()
facts = dict(choice.parameters)
if facts.get("key_filter") == "live ballot":
    print(bounds["filter_slots"], facts["ballot_slots"], facts["ballot_order"])
    print(facts["parts"], facts["merge_columns"], facts["shared_bytes"])
```

The trace records the selection and vote width. Counting individual
votes would require instrumentation on the GPU. Explicit `lanes` or
`key_tile` takes precedence over automatic filtering.

In `key_tiles`, a window with `key_filter="preload"` evaluates the
predicate once for each candidate key before sharing indices across lanes.
A warp can skip an entire rejected group. A partly visible group can still
load a substitute key for inactive lanes. The FP32 index preload in
`score_panels` filters individual indices without a group vote.

On SM86 and SM120a, FP16 and BF16 attention can reuse K and V when
both feature widths are 65–128 and the estimate reaches 128 slots.
Within BSR blocks of side 2, 4, 8 or 16, `row_group` can process
2, 4, 8 or 8 queries respectively without checking the column indices.
From 256 estimated slots, SM86 splits each warp into four groups
and SM120a into two for independent windows. The scalar schedule uses
two warps per query and two keys per group. SM120a keeps row sharing
for ELL with common keys and fewer than 33% empty strips.

In these windows a lane can read four consecutive K or V features
in one aligned 64-bit word. Both tensors need contiguous row-major
storage, 8-byte alignment, complete words and 32-bit word offsets.
SM86 allows all seven layouts. SM120a uses eight keys per group and
two warps for CSR, or four keys and four warps for ELL. When both widths
are below 96, SM86 ELL and SM120a CSR keep scalar reads.

Inspect `kv_load_bytes`, `kv_access` and `kv_tail` for the width,
selection reason and handling of the final stripe. For example,
`K: strided rows` explains a scalar read after a transpose. A masked
value contributes zero even when the stored value is NaN. A word
schedule records `kv_offset_bits=32`. At 1,000 features a full warp
reads seven complete stripes of 128 features. On the last stripe,
26 lanes read one word each and six use zero.

For CSR, ordered COO, ELL and smaller BSR blocks, the packer looks for
equal physical row lengths and identical ordered keys in each aligned
group of eight. Different groups may have different lengths, including
zero. A single nonmatching group disables the eight-row hint at
packing time. The trace flag `uneven_rows` compares the longest physical
row with the average, so padded ELL always reports zero.

When `row_group` uses the `common_rows=8` hint, SM86 uses eight queries
and four warps. SM120a uses four queries and four warps for CSR and
ordered COO, eight of each for ELL and BSR. On SM120a, uneven BSR2
keeps reuse inside each two-row tile. Inspect `key_tile_policy`.

Before sharing loads across independent rows, the block votes on their
current lengths and keys. For ordered COO it locates the first row,
projects the neighboring spans and verifies both endpoints directly
against sorted row indices. This avoids extra binary searches.
A mismatch sends just that group through `key_tiles`. In `row_group`
the warps cooperate on each fallback row in turn.
Each query retains its own mask values, modifiers and FP32 softmax state.
Warps merge separate rows in parallel.

Inspect `rows_per_block`, `parts`, `key_check`, `fallback` and
`fallback_key_tile` for the policy. The trace records the conditional
schedule without reading back each block's vote. `shared_bytes` counts
both merge buffers. Pin `lanes` or `key_tile` for a single-query control.

For `a @ b` with FP16 or BF16 CSR, ordered COO or ELL on SM86 or SM120a,
`spmm_group` uses the same packing hint and block vote when the warp
matrix route above does not apply. It needs 65–128
output columns and an estimate of at least 128 slots. Eight warps
split the slots of eight rows and reuse one panel of B. Each warp
then sums one row across all eight partial results in FP32. If either
the columns or the lengths disagree, each warp traverses one row
independently. The decision reports `merge=parallel_rows`,
`shared_bytes=32768` and `fallback=one warp per row`.

On SM120a, independent FP16 and BF16 products at widths 65–128
with at least 256 estimated slots try the word reads described above.
On the scalar path, CSR and ELL use two warps and ordered COO uses
eight, all with four columns per lane.

### Splitting a warp across keys

For FP32 attention with both widths 65–128 and at least 256 estimated
slots, a packed mask without additional filtering uses two warps per
query on SM86 and SM120a. Each warp has four groups of eight lanes
on SM86 or two groups of sixteen on SM120a. Each group combines two
keys before rescaling its partial sum. Explicit lanes or key tiles
bypass this choice. With extra masking, the separate filter policy
can use a different split.

For FP16 and BF16 attention with both widths 65–128, an estimate of
at least 256 slots can select two warps per query or four on SM120a ELL. This applies to
independent CSR, ordered COO and ELL rows, to uneven packed lengths,
and to ELL or BSR with at least 33% empty strips. An ELL strip is one
slot. A BSR strip is one horizontal row within a retained block.
The packer counts zeros after dtype conversion. The whole percentage
`empty_strips_percent` is a scheduling hint. It can become stale.

Each warp checks 32 upcoming slots in parallel. It votes using the
actual row boundary and current nonzero values. If the next group of
keys is entirely absent, the warp skips its K/V loads. Present keys
still go through the mask and score functions. Each lane group reduces
a dot product and updates its online softmax over two, four or eight keys at a time.
The block writes partial results to shared memory, then distributes
the final merge across output columns.

| Target | `score_lanes` | `groups_per_warp` | `skip_empty_keys` |
|---|---:|---:|---:|
| SM86 | 8 | 4 | 8 |
| SM89, SM120a scalar | 16 | 2 | 4 |
| SM120a aligned ELL | 16 | 2 | 8 |
| SM120a aligned CSR | 16 | 2 | 16 |

Inspect `merge=parallel_columns`, `shared_bytes` and `key_index_preload`.
Here `parts` counts warps. Multiply by `groups_per_warp` for the number
of partial states. Pin `lanes` or `key_tile` to bypass the automatic
split. The trace describes the skip condition without counting runtime
votes.

### Wide score panels

When both FP32 widths are 769–1,024 and the estimate reaches 128 slots,
SM86 and SM120a can use `score_panels` for independent packed
rows without extra filters. [Shared queries](#sharing-keys-across-queries)
take priority when eligible.

For BSR the scheduler checks `empty_strips`. From 40% empty strips on
SM86, two warps check two keys per update. From 33% on SM120a,
eight warps check one key each. Both paths use `key_tiles`. They read
the live support even if the padding estimate has changed.

In `score_panels`, two warps share 64 weights and column indices.
The row length, maxima, masses and these arrays use 536 bytes plus
24 bytes of alignment padding. Each lane accumulates its own value
columns. Later panels rescale the running sum and mass.
The actual row span controls iteration, even if the estimate is stale.
The trace reports `key_tile=64` for the whole block, `merge_columns=0`,
`value_unroll=4` and `value_columns_per_lane`. For CSR, ordered COO and
ELL on SM86, each lane preloads one validated index. A warp shuffle
broadcasts each key in turn (`key_index_preload=1`). Pinning `lanes` or
`key_tile` keeps the warp-local schedule.

### Packed sequences

Pack tokens along the first axis of `[tokens, heads, features]` tensors.
Build the schedule once on the same device. Offsets are cumulative host
integers starting at zero. Repeat a boundary for an empty sequence.

```python
# Three query segments of lengths 2, 1 and 3 against 5, 0 and 7 keys.
plan = krn.nn.segments([0, 2, 3, 6], [0, 5, 5, 12], device=q.device)
with krn.trace() as run:
    y = krn.nn.attn(q, k, v, segments=plan)
```

The result has six rows in query order. Row 2 is zero. For self-attention
omit the second offset list. For shared queries pass `[0, len_q]` as the
first list and set `broadcast_q=True` on `segments`. Store Q once. Each
KV segment produces `len_q` rows. Rebuild the plan when boundaries change
and leave its device tables unchanged.

Head grouping, custom scale, `lanes`, `score_mod`, `mask_mod` and causal
attention compose. The callbacks receive the segment number as `b`
and local positions as `i` and `j`. Causality means `j <= i` within
each segment. Express a sliding window with a predicate. Tensor masks,
packed matrix masks, bias tables and explicit `key_tile` are currently
rejected for this path. The API covers the forward pass.

Inspect `ordering`, `slots`, `longest`, `metadata_bytes`, `broadcast_q`,
`query_preload` and `value_tail` in the attention decision. Slots count
query-key pairs before masking per head. 
On Thor, contiguous input-order FP16 and BF16 sequences with equal heads
and 64 query and value features can use `score_tiles`. Each KV segment
must have keys. The automatic route requires default scale, full support
and automatic lanes. Explicit lanes, score or mask callbacks and causal
attention keep the `segmented` row kernel. Multiply the output row count by the query head count.
The pipeline needs a product of at least 256, or 512 when the longest
sequence has at most 32 keys. Repeated calls can replay either schedule with new values.

For long key ranges, the pipeline can split a query block across two, four or
eight independent blocks. Each writes an FP32 peak, mass and weighted values.
A final reduction rescales these at the largest peak. Inspect `unsplit_blocks`,
`shortest_keys`, `parts`, `partition_policy`, `merge` and `workspace_bytes`
to explain the extra launch.

The pipelined kernel can move eight FP16 or BF16 elements per lane into
shared memory with `cp.async`. This requires 16-byte aligned rows of 64
contiguous elements and value panels of at least 32 columns. Short
partitions can keep scalar staging. Inspect `panel_load`, `panel_policy`,
`vector_eligible` and `value_major`. Both paths sum the 32 weights as
two 16-element trees and retain the weight residual for the value product.

At the instruction level, `krn.lang.nv.tcgen05.instruction(m, n, dtype,
transpose_b=True)` selects N-major storage for B. A remains K-major.
The SMEM descriptor must match the physical layout. For the unswizzled
8 by 8 cores in `stage_vectors`, each 16-key group uses a leading offset
of `16 * n` bytes and a stride of 128 bytes. See the
[NVIDIA PTX instruction and matrix descriptors](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).

```python
choice = run.decision("attention")
details = dict(choice.parameters)
if choice.implementation == "score_tiles":
    padding = details["padded_queries"], details["padded_pairs"]
    resources = details["shared_bytes"], details["tmem_columns"]
else:
    reason = dict(choice.refused)["score_tiles"]
```

`row_heads` and `minimum_row_heads` expose the comparison. A zero
threshold on another device means the Thor rule is inactive.
`query_column` selects the local row (1) for shared Q or the global
destination row (2) for distinct queries. `bounded_tiles` marks
partial query or key tiles. `padded_queries`
counts unused query rows before multiplying by heads. `padded_pairs`
counts extra physical score evaluations across heads and value panels.
Both are excluded from logical `slots`.

### Local specialization

To try a target-specific schedule, wrap the specialized call in a local
`General`. Here Apple and NVIDIA try a single warp per query. The portable
body leaves scheduling to krn. The registration only affects `windowed`.

```python
from krn.facts.targets import Apple, NV
from krn.ops import General


@General
def windowed(q: krn.Tensor, k: krn.Tensor, v: krn.Tensor) -> krn.Tensor:
    return local(q, k, v)


@windowed.on(Apple | NV, label="one_warp")
def one_warp(q: krn.Tensor, k: krn.Tensor, v: krn.Tensor) -> krn.Tensor:
    return local(q, k, v, lanes=q.device.target.warp_size)
```

Inspect `windowed.labels_for(q, k, v)` for candidate order. Wrap the call
in `krn.trace()` to see which body ran and the online schedule it selected.

For full and causal FP16 or BF16 calls on Thor, equal query and key lengths
from 128 through 256 and query and value widths of 64 select one register
partition. The trace reports the policy and `parts=1`. This path uses
`mma.sync` and allocates no split workspace.

On NVIDIA GPUs supporting the register kernel, full and causal attention
can split keys across warps for FP16 or BF16 with 64 query and value
features. Automatic partitioning requires at least 256 queries and 512
reachable keys. It stops at eight partitions or 16 MiB of FP32 scratch space.
The final pass normalizes the partial states. For causal masks it also
recomputes NaN results using only visible values, since a zero weight times
a future NaN can contaminate the diagonal matrix product.

Read `event.decision` on selection and plan events. The register schedule
records tile dimensions, partition count, workspace, load strategy, shared bytes
and kernel names. On Thor (sm_110a), split full and causal attention share
16 × 64 key and value panels across four warps when rows are contiguous
and aligned to 16 bytes. A separate reduction merges four rows per block
when the grid fits.

For equal lengths and aligned K/V, an initial eight-part split may
merge in one block.
This requires at most 1,024 keys and one to two 16-query tiles per
compute unit across batches and heads. SM86 uses four warps for full
and causal attention. SM120a uses eight for full attention and keeps
the separate reduction for causal attention. Every warp stages its own
keys and values. Inspect `decision.constraints()` for the row count,
alignment, key limit, shared bytes and causal check. Use
`krn.Watch.constraint("private_row_tiles")` to catch a grid outside
the measured range. The shared-panel path remains available when the
grid misses these limits. A changed CUDA import alignment invalidates
the held schedule, even when shape and strides match. A warm
call can replay the recorded plan without rerunning the host selector.

Repeated `packed @ right` and packed `attn` or `flex_attention` calls can replay
launches for the same frozen descriptor and compatible tensor views.
A repeated `attn` call can replay input normalization along with the
launch. Changing the descriptor, modifiers or lane count requires a new match.
Each call allocates a fresh result. The online decision records head grouping,
scale, mask and bias presence, callback names and lane count. Read `selection` or `plan` for the
decision and `replay` for the launches. Raw COO still checks indices
on every attention call. Explicit prepared matmul plans reuse one output.

HIP can pin a nonempty launch with aligned inputs. It keeps a private
argument table for each pinned launch. New tensor addresses replace the
direct pointer slots. Stream ownership and argument lifetimes still apply.
HIP device-side exceptions and graph replay remain separate limitations.

For FP32 BSR matrix products at block sides 2, 4, 8 and 16, the krn route
reuses one right-hand load for two output rows. Inspect `block` and
`rows_per_thread` on the decision of a direct or prepared product.

## Inspection and replay

To see what the compiler did to a kernel, use `krn.configure(**{"debug.keep": frozenset({"steps"}), "debug.dump_dir": "artifacts"})`: each step of the pipeline that changed the kernel writes its IL as `NN-<step>.il` under `<kernel>.steps/`, and `steps.txt` lists every step with its time, whether it changed anything, and the refusal that ended the pipeline when one did.
To see what bounds a kernel on an NVIDIA card, `krn.profile.providers.nv.nsight.counters(sys.executable, "probe.py")` runs a program under Nsight Compute and returns each launch's duration, executed instructions, warp cycles an instruction, cache hit rates and occupancy.

A parameter annotated `float` is a runtime scalar on every device: a double where the device has one, a float32 on an Apple GPU. A stream periodically marks the work that holds launch arguments. Completed markers let the runtime release those holds. The usual limits are 256 launches or 256 MiB of allocations. The default CUDA stream uses a 16 MiB window for new pool buffers.

An integer `//` or `%` raises `ZeroDivisionError` on a zero divisor and `OverflowError` on the lowest value over -1.
A check the kernel's own statements rule out is not compiled: after `divisor = where(b[i] == 0, 1, b[i])`, `a[i] // divisor` cannot divide by zero, so that kernel has no failure path and launches as one that cannot fail.
The proof reads the assignments that run before the operation in the same pass of a loop, and a store or a reassignment between the guard and the operation keeps the check.
A check at the start of a kernel that reads only lengths and integer arguments, as `assert a.shape[1] == b.shape[0]` or an `if` around a `raise`, is made by the host before the launch: nothing has been stored when it fails, and it costs the device nothing.

A `@struct` of device tensors and numbers is an argument like a tensor: a call with the same struct object takes the launch kept from the last one, and another struct is encoded for its own tensors.
A `functools.partial` of a kernel that binds device tensors is kept the same way, by its kernel and the tensors and numbers it binds, so a partial written again at each call launches without a new plan.
On an NVIDIA device a launch passes every tensor pointer on a multiple of 16 bytes: memory krn allocates starts on one, and imported memory that does not is passed from the multiple below it, with the difference in its offset.
A tile store or a fold along a row therefore moves each run of 16 bytes in one access, 16 fp8 values, 8 halves or 4 f32 at a time, where it moved one element an access before.
On an Apple GPU the library calls take Apple's own libraries where they read krn's tensors in place: `la.matmul` is the MPS product (operands held transposed included) and a bfloat16 product is an MPSGraph one, a float16 product pinned to the Neural Engine reads the tensors' pages in place through an IOSurface that wraps them (`krn.lang.apple.npu`, a private framework), and `krn.ops.convolution.Conv`, the host reductions `x.sum`, `x.mean`, `x.max` and `x.min` over an axis, and `x.cumsum` and `x.cumprod` along any axis are MPSGraph operations over float32 and float16 tensors that are dense and start their buffer (the `apple` extra installs the binding); any other tensor, and the positions `x.argmax` and `x.argmin`, run krn's own kernels.

`Conv(stride=(2, 1, 3), groups=2)(x, w)` applies a grouped 3-D convolution. The same call accepts per-axis padding and dilation, and `transposed=True` selects transposed convolution. KRN’s strided kernel reads permuted inputs and filters directly for ranks one through three. A zero-sized output keeps its shape and device. If padding or a transposed filter gives an empty input a nonempty output, every output element is zero.

A device tensor reduces, scans and compares on the host: `x.sum()`, `x.mean(axis)`, `x.max(axis)` and `x.argmax(axis)` are declared reductions the compiler cuts into chunks; `x.cumsum(axis, exclusive=, reverse=, where=)` and `x.cumprod(axis)` scan, with every option of `cumsum` combined along the rows of a matrix or along a vector; and `x < y`, `x <= 0.5`, `x > y` and `x >= y` give a bool tensor.
On an NVIDIA device the running sum of a float32, float64 or 32 or 64 bit integer vector runs the device scan of CUDA-Python's parallel algorithms where that wheel is installed, and a convolution runs cuDNN's measured algorithm where its wheel is. `grid.sync()` in a kernel ends its launch: what follows it is the next launch.

`with krn.record() as receipt:` keeps, for each launch in the block, what decided its bits and no values: the kernel's source digest, its target and specialization, the order of each reduction the compiler built in closed form (`chain`, `halving`, `blocks`, `strides`, the trees of `krn.trees`, which `explain().trees` also names) and the digests of what the kernel read and wrote. `receipt.save(path)` writes one JSON file, and `with krn.replay(receipt):` runs the launches again against it, the whole receipt or any part, on the recorded device or another: there a kernel is built to fold each reduction in the recorded order on one thread, so it gives the recorded bits where the device's own order would not, and `ReplayMismatch` names the first launch that differs.
Reductions the compiler builds from tiles replay across devices today; a matrix product, an atomic accumulation and a vendor library call do not yet. `krn.la.normalize(x, axes, center=, scale=)` subtracts a center and divides by a scale along any run of axes, or along the two runs around one kept run, which covers layer, instance, group, RMS, batch, L1, L2 and Frobenius normalization.

## Execution tracing

Use a context for one investigation or decorate a synchronous host function.
The decorator preserves the return value. Each call gets its own trace.

```python
import krn

events = []


@krn.trace(on_event=events.append)
def project(x, w):
    return krn.nn.softmax(krn.la.matmul(x, w))


refused = krn.Watch(outcome="declined")

with krn.trace(break_when=refused) as run:
    y = project(x, w)
```

The standard Python `breakpoint()` runs in the host process with `event` in scope.
Use `up` to inspect the calling frames. `PYTHONBREAKPOINT` controls the debugger.
Inside a device kernel, breakpoint support depends on the backend. This host tool
does not enable a device debugger.

Events finish from the inside out. Each records a name, target, kind, optional route,
outcome, reason and inclusive host time. A launch can include compilation. A replay
reuses previous work. A successful return means the host returned. Synchronize if you
need to observe completion or asynchronous errors. Never sum nested host durations
to estimate GPU time. Timing runs leave tracing off.

Nested scopes receive the same events. Callbacks run outside tracing. The context
follows Python context variables. Use a with block around an awaited call. A new
thread needs an explicit context. Keep scope lifetimes bounded because each event
remains in memory until the trace is released.

### Inspecting a live worker

Keep a short history before a failure and attach when you need to inspect it.
[Example 930](../examples/working/930_debugging_attach_to_a_running_process.py)
starts a worker, checks the window and requests a snapshot from its parent.

```python
from functools import partial
import krn

history = krn.debug.Recorder("worker", limit=32)
interesting = krn.Watch(kind="selection") | krn.Watch(outcome="declined")
record = partial(history.trace, where=interesting)


@record("projection")
def project(weight, x):
    return weight @ x


with record("attention", where=krn.Watch(operation="attention")):
    result = krn.nn.attn(q, k, v)
```

Each invocation gets a fresh scope. The two scopes share one window.
The second `where=` replaces the default for that block alone.
This follows [Tenacity's approach to callbacks and per-call overrides](https://tenacity.readthedocs.io/en/latest/#changing-arguments-at-run-time).
Recording never retries a launch. Use a context around awaited work.
Decorators cover synchronous calls.

`history.events` returns the latest matching host events in callback order.
The limit counts events across scopes, so the oldest call can be partial.
Use a separate recorder per worker when you need independent histories.
`break_when=` runs after filtering and recording. An enclosing `krn.trace()`
still collects its own full history. For a short capture you can also use
`krn.trace(on_event=history)` to keep both. Leave tracing off for benchmarks.

From another process with permission to debug your worker, use the same
CPython major and minor version and a compatible build.

```python
snapshot = krn.debug.attach(pid, timeout=5)
windows = [obj for obj in snapshot.objects if obj.get("type") == "Recorder"]
```

Recorders register weakly. Keep a reference while you want to inspect one.
The snapshot includes dispatch summaries with call paths, host durations,
schedule IDs and failed bounds when available. It omits tensor values and
exception messages from the summaries. Treat the snapshot as private because
its other sections include thread stacks and process arguments.
A worker without a recorder still exposes its current state. Attachment
cannot reconstruct earlier calls.

| Question | Tool |
|---|---|
| Which Python frame is running? | [`python -m pdb -p PID`](https://docs.python.org/3.14/library/pdb.html#cmdoption-pdb-p) |
| What is an async task waiting for? | [`python -m asyncio pstree PID`](https://docs.python.org/3.14/whatsnew/3.14.html#asyncio) |
| Which dispatches preceded the stall? | `krn.debug.snapshot()` locally or `krn.debug.attach(pid)` remotely |
| How long did a kernel run on the GPU? | `krn.profile.Profiler.capture` with device activity |

Live attachment uses [CPython remote debugging](https://docs.python.org/3.14/howto/remote_debugging.html).
A native wait can delay a snapshot past its timeout. In example 930,
a Linux worker on the RTX 5080 returned the four recorded schedules.
macOS denied access to the M4 worker's task port. The stack dump
worked on both systems. For a stack dump, install `krn.debug.install()` in advance
and send SIGUSR1 only to that prepared worker. The handler writes thread
stacks and cannot report the recorder's history.

### Sharing CUDA results

A CUDA matmul or attention call returns a fresh result on every replay.
Use [DLPack](https://dmlc.github.io/dlpack/latest/python_spec.html)
to share that result with a consumer on the same device. For example,
given a CUDA sparse matrix and a compatible dense tensor, use Torch
on the same GPU.

```python
import torch

with torch.cuda.device(x.device.ordinal):
    shared = torch.from_dlpack(matrix @ x)
    next_result = matrix @ other
```

The export holds the original tensor, including its pool lease, even
when the consumer sees a transposed view. krn orders the consumer's
stream after the last writer using a device event when needed.
The [array API stream convention](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack__.html)
uses `None` or `1` for the legacy default stream, `2` for the
per-thread default and `-1` to request no synchronization. Keep the
consumer alive through its asynchronous reads. Mutations through a
shared view affect the same memory.

To inspect reuse without collecting tensor values, read the default
stream's pool in a local or attached snapshot.

```python
for obj in krn.debug.snapshot().objects:
    if obj.get("type") == "CUDAStream" and "pool" in obj:
        print(obj["pool"])
```

Compare snapshots before and after a batch. `requested_bytes` counts
all tensor requests through the output allocator. `acquired_bytes`
counts just the bytes it requested from the driver pool after a cache
miss. Both are cumulative. `idle_buffers` maps byte sizes to the number
of reusable buffers and `idle_bytes` sums their sizes. Use the device
profiler for peak memory.

Only the default CUDA stream caches buffers by size. After a pinned
launch with one output, that stream can reuse its own discarded output
in submission order. Views and DLPack consumers keep the allocation
alive. Reads, writes on other streams and graph captures retain their
arguments. Reusing idle storage does not advance the allocation window.

At interpreter shutdown, outstanding consumers keep their leases until
process exit. Their native deleters can no longer call Python.

A fresh result requests storage every time. Only a cache miss needs the
driver pool. Use [`pstats.Stats.print_callers`](https://docs.python.org/3.14/library/profile.html#pstats.Stats.print_callers)
to see which Python functions made those requests. Run throughput
measurements separately.

### Inspecting a repeated method

Name a host call to keep its decisions, attempts and launches together.
A class can own a reusable layout while the caller supplies fresh tensors.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Layer:
    mask: krn.la.sparse.Csr

    @krn.trace("layer")
    def __call__(self, q, k, v):
        return krn.nn.attn(q, k, v, mask=self.mask)


def refused(event):
    return event.in_call("layer") and event.outcome == "declined"


layer = Layer(mask)
with krn.trace(break_when=refused) as run:
    y = layer(q, k, v)
    z = layer(q, k, other_v)

first, second = run.calls("layer")
changes = first.diff(second)
declines = run.select(refused)
replayed = second.select(lambda e: e.kind == "replay")
```

Use a CSR mask matching the query and key lengths. A `with krn.trace("layer")`
block gives the same grouping. Each `event.path` holds the enclosing
(label, invocation number) pairs. Numbers are process-local. Each call
snapshot includes nested work and only the events retained by the trace
you queried. An invocation with no retained events has no snapshot.
Calls are in entry order and events in completion order. A method decorated
with `trace` collects events every time it runs. Remove tracing when timing it.

### Comparing a whole step

A host object can own the packed layout. Give each operation fresh inputs
and let the scheduler use the layout. This example takes 2D tensors.
The mask has one row per query and one column per key. Values have
one row per key. The product uses the stored weights and attention
uses their nonzero support.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    mask: krn.la.sparse.Csr

    @krn.trace("step")
    def __call__(self, q, k, v):
        return self.mask @ v, krn.nn.attn(q, k, v, mask=self.mask)


with krn.trace() as run:
    first_result = Step(mask)(q, k, v)
    next_result = Step(other_mask)(q, k, v)

first, second = run.calls("step")
for change in first.diff(second):
    if change.before is None or change.after is None:
        breakpoint()
    elif "implementation" in change.changes or "parameters.parts" in change.changes:
        breakpoint()
```

At the prompt, inspect `change.operation`, `change.index` and
`change.changes`. Each present side is a `TraceEvent` with the call
site, route and decision. A missing side means an added or removed
decision, with no paired fields to compare.

`Trace.diff` compares decisions by operation and zero-based occurrence
in completion order. It ignores host timing, event kind, source location
and invocation IDs. Unchanged decisions disappear. Baseline entries
come first, then additions. An insertion can shift subsequent occurrences
of the same operation. For refusals, failures or a change from selection
to replay, inspect the events directly.

### Watching one instance of a shared method

Use `Trace.method` when several objects inherit the same code. Give each
object a stable label within its parent. This lets you compare the same
layer across runs even if it was reconstructed or its siblings moved.

```python
from dataclasses import dataclass

import krn
import numpy as np


@dataclass(frozen=True)
class Projection:
    name: str
    weight: krn.Matrix | krn.la.sparse.Csr

    @krn.Trace.method(lambda self: self.name)
    def __call__(self, x):
        return self.weight @ x


device = krn.device()
wq = krn.tensor(np.eye(256, dtype=np.float32), device=device)
weights = np.tri(256, dtype=np.float32)
wv = krn.la.sparse.csr(device, weights)
x = krn.tensor(np.ones((256, 10), dtype=np.float32), device=device)
next_x = krn.tensor(np.ones((256, 17), dtype=np.float32), device=device)
query = Projection("query", wq)
value = Projection("value", wv)
watch = krn.Watch(call="value", kind="selection")

with krn.trace() as before:
    query(x)
    value(x)

baseline = before.select(watch).decision()
changed = krn.Watch(changed_from=baseline, fields=("implementation",))
with krn.trace(break_when=watch & changed) as after:
    value(next_x)
    query(next_x)

changes = before.diff(after, by_call=True)
```

This changes the output width from 10 to 17. If the selected implementation
changes, inspect `event.decision` and `event.site` at the breakpoint. Drop
`fields=` to catch any change in a decision for that operation.
Use `Watch.within("decoder", "value")` to qualify a reused name.
`Watch.caller(value)` matches the source shared by both objects.
With a profiler capture inside the trace, pass `after.calls("value")[0]`
to `profile.for_call` to isolate its device work.

Only an open trace evaluates the label function. It must return a nonempty
string. Keep it cheap and free of device work. Each call records its label
and a fresh call ID without retaining the receiver. The decorator supports
synchronous methods. Wrap an awaited call or generator consumption in
`with krn.trace(name)` to cover the work as it runs.

### Comparing nested layers

Give each stage a name at its call site. A shared component can then
retain a single implementation. Here each weight is a matrix with
the same number of columns as the leading dimension of `x`.

```python
class Projection:
    @krn.trace("project")
    def __call__(self, weight, x):
        return weight @ x


project = Projection()


@krn.trace("step")
def evaluate(weights, x):
    results = {}
    for name, weight in weights.items():
        with krn.trace(name):
            results[name] = project(weight, x)
    return results


with krn.trace() as run:
    before = evaluate({"query": q, "value": v}, x)
    after = evaluate({"key": k, "value": new_v, "query": q}, x)

first, second = run.children()
changes = first.diff(second, by_call=True)
value = krn.Watch.within("value", "project")
events = second.select(value).events
```

`children()` returns direct named calls in entry order. Each includes
its descendants and works with `profile.for_call(child)` from the same
capture. `calls("project")` finds that label at any depth.

With `by_call=True`, a change in the value projection has
`change.call_path == (("value", 0), ("project", 0))`. The new key
projection has no `before`. Reordering distinct siblings leaves their
matches intact. Each index counts retained siblings of that name
from zero, relative to the compared scope. Inserting a sibling with
the same name or filtering out a whole call can shift those indices.

`Watch.within` matches consecutive labels anywhere in the call stack,
including work below them. Use `break_when=value & krn.Watch(outcome="declined")`
on a subsequent trace to inspect a fallback inside this projection.
At the Python prompt, read `event.reason`, `event.site` and `event.path`.

`run.select(predicate)` returns a closed snapshot of retained events,
including their original paths. It performs no new kernel calls and
does not invoke the original callbacks. Use the same callable with
`where=` for live filtering or `break_when=` to stop in Python.
Keep operation specializations on a `General` and pass a callable policy
to the trace. A host class needs no krn base class.

### Python inspection and debugging

Start with the Python 3.14 standard library. Inspect the declaration before
running the call, then use the device tools to check what actually happened.

| Question | Python tool | krn evidence |
|---|---|---|
| What can I call? | [`inspect.signature`, `Signature.bind`](https://docs.python.org/3.14/library/inspect.html#introspecting-callables-with-the-signature-object) | Bracketed sizes and bound receivers |
| Which arguments did I bind? | [`functools.partial`](https://docs.python.org/3.14/library/functools.html#functools.partial), `inspect.signature` | [Attention callback slots and values](#flexible-attention) |
| Which descriptor did this class declare? | [`inspect.getattr_static`](https://docs.python.org/3.14/library/inspect.html#inspect.getattr_static) | Unbound kernel, without binding a receiver |
| What code did the author write? | `inspect.getdoc`, `inspect.getsource`, `inspect.unwrap` | Portable declaration, before dispatch |
| What instructions were generated? | [`dis.get_instructions`](https://docs.python.org/3.14/library/dis.html#dis.get_instructions) for Python bytecode | `debug.capture` and `debug.inspect_kernel` for device IR and code |
| Where did execution stop? | [`breakpoint()`, `pdb`](https://docs.python.org/3.14/library/pdb.html), [`bdb`](https://docs.python.org/3.14/library/bdb.html) for custom debuggers | `break_when=` stops with a completed host event in scope |
| Which Python calls led here? | [`traceback.StackSummary`](https://docs.python.org/3.14/library/traceback.html#traceback.StackSummary) | [`event.stack`](#following-calls-through-helpers) and `Watch.caller` |
| What ran? | [`trace.Trace.runfunc`](https://docs.python.org/3.14/library/trace.html#trace.Trace.runfunc) for Python statements | `krn.trace()` for selections, attempts, launches and replays |
| Where did time go? | [`cProfile` and `pstats`](https://docs.python.org/3.14/library/profile.html) for Python calls | `krn.profile.Profiler.capture` for attributable device work |

Use the narrowest extension point that answers the question.

- To list declarations without binding methods, start with
  [`inspect.getmembers_static`](https://docs.python.org/3.14/library/inspect.html#inspect.getmembers_static).
  Use `inspect.signature` on the bound callable for the arguments a caller supplies.
- For a custom Python debugger, subclass
  [`bdb.Bdb`](https://docs.python.org/3.14/library/bdb.html#bdb.Bdb),
  use `backend="monitoring"` and implement `user_line`. An interactive session
  can use [`pdb`](https://docs.python.org/3.14/library/pdb.html) directly.
- For scheduling decisions, give `where`, `on_event` or `break_when` a callable
  accepting one `TraceEvent`. The same predicate works on a saved trace.
  A decision trace leaves Python's tracing hook and monitoring IDs free.

The timing profiler uses Python's [monitoring IDs](https://docs.python.org/3.14/library/sys.monitoring.html#tool-identifiers)
in separate passes. `profile_call` uses `cProfile.Profile.runcall` for host
costs. To identify a replay it reserves ID 3 or 4 for one observation,
then releases it before timing. Keep one of those IDs available and
leave the profiler ID free for `cProfile`. A debugger using
`bdb.Bdb(backend="monitoring")` can start during replay detection.
Breakpoints pause the host and can distort timings.

For a kernel with a trailing integer default, `kernel[4]` supplies that
size. Given a struct instance `scale` with a `prefix(x, out, count=1)`
kernel, these checks need no launch.

```python
import inspect
from annotationlib import Format, get_annotations

raw = inspect.getattr_static(scale, "prefix")
placed = scale.prefix[4]
assert inspect.unwrap(placed) is inspect.unwrap(raw)
assert inspect.getsource(placed) == inspect.getsource(raw)

args = inspect.signature(placed).bind(x, out)
args.apply_defaults()
assert args.arguments["count"] == 4
assert inspect.signature(raw).parameters["count"].default == 1
annotations = get_annotations(placed, format=Format.STRING)
```

The effective signature shows sizes as defaults so tools can display them.
krn rejects a size supplied both in brackets and in a call. Python argument
binding alone cannot validate this constraint or device compatibility.
Use [`annotationlib`](https://docs.python.org/3.14/library/annotationlib.html)
on trusted declarations for the original annotation text. A custom
`__signature__` can already contain resolved types.

### Tracing a Python call

Follow [Python's `trace.Trace.runfunc`](https://docs.python.org/3.14/library/trace.html#trace.Trace.runfunc)
calling convention to record a synchronous call and get its result back.
[Example 935](../examples/working/935_debugging_follow_a_python_method.py) follows a
bound method from its Python arguments to a sparse matrix product.

```python
run = krn.Trace(where=krn.Watch.caller(layer.apply))
out = run.runfunc(layer.apply, x)
again = run.runfunc(layer.apply, other)
for event in run.select(krn.Watch(kind="replay")).events:
    print(event.name, event.binding, event.site)
```

A standalone `krn.Trace()` accumulates events across calls. With
`krn.Trace(label="step")`, each outer `runfunc` starts a new named scope.
Use `run.calls("step")` to separate the calls that retained events.
Calling `run.runfunc` inside itself records each event once. Exceptions propagate
and events already delivered remain available. A closed context or a
snapshot from `select` rejects new calls. For asynchronous tasks, put a
`with krn.trace()` block around the await.

Held replay events report how the runtime bound the launch arguments.

| `event.binding` | What the runtime did |
|---|---|
| `direct` | Passed the original operands in order, one fresh output and any trailing constants. |
| `prefix` | Passed the leading tensors and fixed records, a fresh output and the recorded tail. Trailing host options still have to match. |
| `template` | Rebuilt the launch arguments from recorded slots and views. |
| `workspace` | Reused private temporary buffers on the recorded stream and allocated a fresh result. |

For example, a packed attention call can pass Q, K, V and the mask
directly to a launch that reads their buffer addresses. If the kernel
uses four axes and the caller uses two, the runtime can allocate the
returned shape when it covers the entire contiguous output. A bias
that changes the operand order requires the template. Launch profiling
also uses the template when it needs the original views.

A recording keeps weak references to its input tensors. Reusing the
same objects preserves their views and storage sharing. An in-place
write changes the values read by the next replay. A replacement
tensor must match the recorded view and device, and the arguments
must still share storage in the same pattern. For example, a call
with three distinct tensors cannot reuse a recording that used one
tensor as Q, K and V.

For a held replay, `event.rebound` gives zero-based tensor positions in
the recorded host call, before any kernel argument reordering. An empty
tuple means the original tensors are still live. A tensor written in place
retains its identity. Other events report `None`. The positions refer
to the recording that matched, even when several input sets rotate.

```python
# After warming pattern @ x, supply another right operand with the same layout.
with krn.trace() as run:
    y = pattern @ replacement

for event in run.select(krn.Watch(binding="direct", rebound=(1,))).events:
    print(event.name, event.schedule_id)
```

For a breakpoint on any replacement, use
`krn.trace(break_when=lambda event: bool(event.rebound))`. A recorder
also includes these positions in its snapshot. The schedule ID stays
independent of tensor identity.

Fixed sparse descriptors, host options, stream and launch requirements
still have to match. A CUDA launch checks all moving addresses before
writing any pointer slots. Other events leave `binding` unset.

To stop when a warmed projection replays, use Python's usual debugger.
With the bound method from example 935, run the following after warmup.

```python
run = krn.Trace(break_when=krn.Watch(kind="replay"))
out = run.runfunc(layer.apply, x)
```

At the host breakpoint, inspect the call site, the selected schedule
and the alternatives the runtime rejected. A direct replay on M4 gave
the following result.

```text
(Pdb) p event.binding, event.name
('direct', 'spmm')
(Pdb) p event.site
Span(file='examples/working/935_debugging_follow_a_python_method.py', line=30, col=16)
(Pdb) continue
```

When `event.invocation` is present, use `p event.invocation.decision.parameters`
and `p event.invocation.decision.refused`. To stop only on a particular
binding, use `break_when=krn.Watch(binding="template")`.

The same watch works on [the S5 attention entry](../tests/bench/S5_attn/_krn.py).
With an identity CSR mask and 37 × 13 FP32 inputs on M4, Python's
`trace.Trace` counted one execution of the return line. The krn trace
recorded a plan and a replay. At the replay breakpoint, the debugger
linked the generated launch back to that line.

```text
(Pdb) p event.invocation.decision.operation, event.name, event.binding
('attention', 'online', 'template')
(Pdb) p event.site.line
10
(Pdb) continue
```

A different shape or device can change the binding.

### Monitoring one host function

[Python monitoring](https://docs.python.org/3.14/library/sys.monitoring.html)
can observe one code object while a krn watch follows its device calls.
The example uses tool ID 3 in a standalone process. If it is occupied,
`use_tool_id` raises before the cleanup block. Python 3.14 clears the
callbacks and local events when releasing the ID.

```python
import inspect
import sys
import krn
import numpy as np


def project(a, b):
    return a @ b


device = krn.device()
x = krn.tensor(np.eye(16, dtype=np.float32), device=device)
code = inspect.unwrap(project).__code__
monitor = sys.monitoring
starts = []
tool = 3
monitor.use_tool_id(tool, "krn-guide")
try:
    monitor.register_callback(tool, monitor.events.PY_START, lambda code, offset: starts.append(code.co_name))
    monitor.set_local_events(tool, code, monitor.events.PY_START)
    with krn.trace(where=krn.Watch.caller(project)) as run:
        result = project(x, x)
finally:
    monitor.free_tool_id(tool)

assert starts == ["project"]
choice = run.decision(kind="selection")
assert choice.operation == "matmul"
np.testing.assert_array_equal(result.numpy(), np.eye(16))
```

The single Python call may produce several trace events. A Python
`PY_START` event counts entry to `project`. It cannot count GPU launches
or measure their duration. Disable both observers when benchmarking.

For Python line counts and function times, pass the same call to
[`trace.Trace.runfunc`](https://docs.python.org/3.14/library/trace.html#trace.Trace.runfunc)
and [`cProfile.Profile.runcall`](https://docs.python.org/3.14/library/profile.html#profile.Profile.runcall)
in separate runs. Each call below executes the product once.

```python
import cProfile
import pstats
import trace

calls = krn.Trace(label="step", where=krn.Watch.caller(project))
lines = trace.Trace(trace=0, count=1)
first = lines.runfunc(calls.runfunc, project, x, x)
counts = lines.results().counts
profile = cProfile.Profile()
second = profile.runcall(calls.runfunc, project, x, x)
pstats.Stats(profile).strip_dirs().sort_stats("cumulative").print_stats(r"\(project\)$")
traced, profiled = calls.calls("step")
assert traced.decision(kind="selection").operation == profiled.decision(kind="selection").operation
```

`counts` maps Python filenames and line numbers to execution counts.
Use the [device profiler](#timing-submission-and-completion) for GPU time.

### Following a Python call

For a `@krn.kernel` or `@General` operation, `inspect.signature(op)`
shows the declared arguments. Use `inspect.getsource(op)` for the
Python definition. On a `General` this is the portable body.
For a kernel, `krn.debug.capture(op, *samples, target=device)` accepts
samples in declaration order, including kernel callbacks, and fills omitted trailing defaults.
For a bracketed kernel, capture uses its declared sizes. Launch geometry
is separate and can be passed to `debug.emit` when emitting device code.
Use `op.explain(*args)` for a launch plan without execution.
A [struct method](../examples/working/668_dense_call_a_kernel_method_on_a_struct.py) keeps its receiver
when you inspect it, specify a launch or prepare a replay.

```python
apply = scale.apply
plan = apply.explain(x, out)
captured = krn.debug.capture(apply, x, out, target=device)
replay = apply.bind(x, out)
replay()
replay.rebind(other_x, out)
replay()
```

The first two inspections leave `out` untouched. The second replay uses
`other_x` and the original `scale`. Use `Scale.apply.explain(scale, x, out)`
for the equivalent unbound form. A bound kernel is a callable wrapper.
`inspect.signature(apply)` omits `self`, and `inspect.unwrap(apply)` returns
the original function. `inspect.ismethod(apply)` is false. A bound kernel
method is still unsupported as a device callback.

### Code a checker refuses

A kernel that krn must refuse is often one a linter or a type checker
refuses too: an undefined name in an annotation, a keyword a function does
not take, a dict pattern. Hold that code as text and import it with
`krn.debug.from_text`, so the capture reads it as it reads a file and the
checkers never see it.

```python
REFUSED = krn.debug.from_text(
    """
    from krn import chunks, empty_like, kernel
    from krn import types as T


    @kernel
    def staged_chunks(x: T.vf32) -> T.vf32:
        out = empty_like(x)
        for cs in chunks(x.shape[0], 4, stages=2):
            out[cs] = x[cs] + 1.0
        return out
    """,
    "refused_chunks",
)
REFUSED.staged_chunks(x)
```

The text is a whole module with its own imports and structs. It is written
as `<name>.py` in a folder that lasts as long as the process, and a refusal
names that file with the text's own line and column. The same text gives
the same module each time, and another text under a name already imported
is a `ValueError`. Omit the name and the module is named after the text's
digest.

The plan's `to_json()` includes the buffer paths in `reads` and `writes` and the
reduction order in `trees`. Use a device profiler to measure actual traffic.
With no samples it still uses the source and explicit type information.
Use `op.labels_for(*args)` on a `General` to see the proposed order and a trace to
find which attempt returned. A specialized body can decline a call.

`event.site` identifies the nearest Python caller outside krn and
contextlib. It holds a filename, line and one-based column without
keeping the frame alive. The site can be absent. Missing column
information defaults to one. A call inside a user-defined helper
points to that helper. Remove local file paths before sharing events.

Use the same source filter live and after the call. For example, stop when
a candidate declines work requested directly by a host method.

```python
forward = krn.Watch.caller(layer.forward)
declined = forward & krn.Watch(outcome="declined")
with krn.trace(break_when=declined) as run:
    result = layer.forward(x)
attempts = run.select(forward)
```

For a callable layer with a Python `__call__(self, pattern, x)`, bind
the pattern once. Inspect the remaining arguments and watch the same
callable as it dispatches a sparse product and attention.

```python
import inspect
from functools import partial

apply = partial(layer, pattern)
bound = inspect.signature(apply).bind(x)
run = krn.Trace(where=krn.Watch.caller(apply))
outputs = run.runfunc(apply, *bound.args, **bound.kwargs)
for decision in run.decisions():
    print(decision.operation, decision.implementation)
```

`caller` follows `__wrapped__` and `partial.func`. For callable instances
it looks up the class's `__call__` with `inspect.getattr_static`.
The filter stores source positions only. Layers and partials sharing
that body match the same positions, even after the receiver is gone.
To follow an individual call through helpers, use a named
`with krn.trace("layer"):` scope and `run.calls("layer")`. To follow everything
a schedule launches, use [`Watch.under`](#following-nested-schedules).

### Following calls through helpers

A helper can run inside `forward` or on its own. A breakpoint in the
helper stops for both. Capture two frames to follow one entry point. Here
`pattern` is a square CSR tensor and `x` has one row per query.

```python
class Layer:
    def forward(self, pattern, x):
        return self.compute(pattern, x)

    def compute(self, pattern, x):
        return pattern @ x, krn.nn.attn(x, x, x, mask=pattern)


layer = Layer()
through = krn.Watch.caller(layer.forward, nested=True)
select = krn.Watch(kind="selection")
with krn.Trace(stack_limit=2, where=through & select) as run:
    product, output = layer.forward(pattern, x)
    layer.compute(pattern, x)  # Direct calls bypass forward.

for event in run.events:
    print(event.decision.operation, event.decision.implementation)
    print("".join(event.stack.format()))
```

Use `break_when=through & select & krn.Watch(operation="attention")`
to inspect the selection in Python. At the breakpoint on M4, Python 3.14
identified the attention expression separately from the product on the same line.
A `bdb` line breakpoint reported the same line for the helper. The two krn
selections covered columns 15–26 and 28–62, with the end column excluded.

```text
(Pdb) p event.decision.operation, event.decision.implementation
('attention', 'online')
(Pdb) p [frame.name for frame in event.stack]
['forward', 'compute']
(Pdb) p event.stack[-1].colno, event.stack[-1].end_colno
(28, 62)
```

Use `stack_limit` on `krn.Trace` or `Recorder.trace`. A `with krn.Trace(...)`
block closes the collector on exit. For repeated calls use `run.runfunc`
without a block. The default, including `@krn.trace(...)`, keeps the nearest
external frame. Zero omits both the stack and `event.site`. Use
`event.limit_stack(0)` on a saved event to drop those host positions
while preserving the original. Nested traces respect their own limits. A watch can
only match a captured frame. Increase the limit for deeper call chains.

Each access to `event.stack` returns a fresh
[`traceback.StackSummary`](https://docs.python.org/3.14/library/traceback.html#traceback.StackSummary)
in caller-to-callee order. Its columns are zero-based when available.
For krn positions, `event.callers` starts with `event.site` and goes outward.
The trace stores positions without live frames or locals. Formatting
can read current source lines from disk. Review paths and code before
sharing output. The stack follows synchronous Python calls.
Use `event.invocation` for schedule ancestry and the device profiler for timing.

### Compiler warnings

Let typed arguments and stores supply the conversion when the language
allows it. Keep an explicit conversion for a change of meaning, such as
an integer code entering floating-point arithmetic or a value rounded
before reuse. For a scale exponent use `T.info(dtype).emax`. It gives
the binary exponent of the largest finite value at capture time.

Set limits around the first specialization. Here `op` is a kernel and
`x` and `out` are device tensors.

```python
limits = krn.Warn(max_casts=32, max_registers_per_thread=96)
with krn.configure(warn=limits), krn.trace(specializations=True) as run:
    op(x, out, launch=krn.Items(x.shape[0]))

events = run.select(krn.Watch.compiler("casts")).events
```

For GPU builds that use legal IL, `plan.compiler_choices` includes a
`casts` entry when conversions remain. Its value is the static count
as a string. Its reason groups conversions by source and destination
type. The location points to the first occurrence of the most frequent
pair. Each operation counts once across launch phases, including unrolled
copies. Loop trip counts and vector widths do not multiply the count.
Bitcasts, unchanged types, equal-width integer conversions and direct
constant operands are excluded. Lowering may introduce conversions for
addressing or packing. The machine compiler may eliminate them. Check
device timings before changing a fast path.

The default warning threshold is 64 casts. CUDA checks the loaded
function against 128 registers per thread and 25% theoretical occupancy
after setting its dynamic shared memory limit. Metal checks whether
the compiled pipeline allows at least 64 threads per group. Hard limits
still raise errors. Local memory can include stack space, so its size
alone cannot identify spills.

Warnings use Python's filters. To fail a fresh build on a performance
warning, including a software fallback, use the following scope.

```python
import warnings

with warnings.catch_warnings(), krn.configure(warn=krn.Warn(max_casts=0)):
    warnings.simplefilter("error", krn.PerformanceWarning)
    op(x, out, launch=krn.Items(x.shape[0]))
```

A warning already issued for that source, category of issue and target
is suppressed on later builds. A cached replay does no diagnostic scan.

### Inspecting a specialization

A schedule describes a choice such as dividing keys across eight warps.
A build identifies the lowered program. Two schedules can share a build,
and the same schedule can lead to several builds. Use a trace to see
which plans a host method resolves. This example takes device tensors
and a packed mask.

```python
from dataclasses import dataclass
import krn


@dataclass(frozen=True)
class AboveLimit:
    operation: str
    limit: int

    def __call__(self, event: krn.TraceEvent) -> bool:
        plan = event.source_map
        return plan is not None and plan.count(self.operation) > self.limit


class Layer:
    @krn.trace("layer")
    def __call__(self, q, k, v, mask):
        return krn.nn.attn(q, k, v, mask=mask)


guarded = krn.Watch(kind="specialization") & AboveLimit("raise", 0)
with krn.trace(specializations=True) as run:
    output = Layer()(q, k, v, mask)

(step,) = run.calls("layer")
choice = step.decision("attention")
checks = step.for_schedule(choice).select(guarded)
for event in checks.events:
    sites = event.source_map.ranked("raise")
    locations = [(site.span, site.expression, site.count("raise")) for site in sites]
```

Use the same callable as `break_when=guarded` to stop in Python when
a matching plan resolves. Inspect `event.site` for the host call and
`event.source_map` for the kernel expressions. The callback runs outside
the plan cache lock. A specialization event records a successful plan
lookup, including an explicit `explain()`. Its route is `built` or
`cached` in the launcher. A built plan may reuse a backend binary.
Replay can skip lookup entirely. An empty selection alone says nothing
about the checks in a replayed kernel.

`kernel.explain(...)` and `krn.debug.inspect_kernel(...)` expose the
same interface. Compare `build_id` for lowered identity. Inspect the
top-level map for a split program. A missing map means no usable IL
plan was available. A site without a span groups unattributed operations.
`expression` reads the current file on demand. Remove local paths from
exported plans before sharing them.

`plan.to_json()` follows the field layout of `dataclasses.asdict(plan)`.
When present, `plan.to_json()["source_map"]["sites"]` contains ordered
sites. Each site's `operations` is a list of mnemonic and count pairs.
Use `dict(site["operations"])` for lookup. Older development exports
put the list directly under `source_map` and stored counts as an object.

`source_map.ranked()` sorts Python locations by static operation count.
`before.source_map.diff(after.source_map)` shows changed totals by mnemonic.
A loop body counts once and unrolled copies count separately. A retained
`raise` can require launch-time error handling even if every input succeeds.
Use the profiler for execution counts and device time.

#### Watch a compiler choice

A host schedule selects a kernel. Compiler passes can make further
choices inside that kernel. Use the same watch for live callbacks,
Python breakpoints and queries over a saved trace.

```python
narrow = krn.Watch.compiler("offsets", value="u32")
watch = krn.Watch.within("layer") & narrow
with krn.trace(specializations=True, break_when=watch) as run:
    output = Layer()(q, k, v, mask)

for event in run.select(watch).events:
    offsets = [item for item in event.compiler_choices if item.pass_name == "offsets"]
    reasons = [(item.what, item.why, item.span) for item in offsets]
```

To catch a retained check on any backend using the IL, use
`krn.Watch.compiler("raises", value="kept")`. At the Python breakpoint,
inspect `event.compiler_choices` for the kernel location and reason.
This stops during plan resolution, before a lane could fail the check.
Use `value="removed"` to inspect checks eliminated during compilation.

A watch matches a whole specialization once even if several operands
qualify. Omit `value` to see every choice by a pass, for example
`Watch.compiler("matrix")`. A choice can lack a source span or
have an empty value. `compiler_choices` on the event, explanation
and top-level inspection describes the IL plan used for that build.
It is empty for a fallback. The full explanation can also include
diagnostics from abandoned plans. The choices describe planned work,
so use a profile to check which launches ran.

For NVIDIA kernels, the offsets pass can narrow the final element
index of a direct, unpacked device vector to u32 when its layout
bounds the entire view. The calculation includes the view offset
and pointer alignment. The device pointer stays 64-bit.

### Following a schedule

A decision's `schedule_id` is a fingerprint of its reflected facts.
Use it to follow one schedule through a larger trace, including
candidate attempts and the kernels that merge partial results.
This example assumes a compressed matrix and compatible dense RHS.

```python
from krn.profile import Profiler

with krn.trace() as run:
    result, profile = Profiler.capture(lambda: a @ b)

choice = run.decision("spmm")
attempts = run.for_schedule(choice)
work = profile.for_schedule(choice)
kernel_ns = work.kernel_ns
timeline = work.timeline()
busy_ns = timeline.busy_ns if timeline.activities else None
```

Read a saved decision without loading its operands. For an audited
progress report, each paired
cell lists a source and one schedule per checked input. Its `stability`
field identifies which runners missed a timing limit. Each draw in `timings`
retains the final `warm_samples_ns`, raw `steady_batch_ns` and the number
of calls in each batch (`steady_batch_calls`).

```python
import json
from pathlib import Path

report = json.loads(Path("progress.json").read_text())
cell = report["problems"]["S4_spmm"]["cells"]["thor/1000/float32/ell"]
source = report["sources"][cell["source"]]
key = cell["schedules"][0]["schedule_id"]
saved = krn.Decision.from_dict(source["decisions"][key], schedule_id=key)
print(saved.constraints(), saved.launch_order())
```

Passing `schedule_id` checks the fingerprint. Use `saved.diff(choice)`
to compare the recorded choice to a new one, or pass the restored
decision to `run.for_schedule`. Restoring the choice does not run it.

Collect the profile inside the trace on a device with an activity
collector. Both methods also accept a saved schedule ID. A profile
joins kernels, copies and memsets by nonzero external ID within the
capture. `kernel_ns` sums observed kernel durations, including overlaps.
It returns `None` without kernel records. The timeline counts overlapping
activity once and includes transfers. Kernels without timestamps
contribute to `timeline.unpositioned`. Check `profile.device_evidence`
and `profile.activity_gap` for incomplete coverage. Perfetto launch
events carry the schedule ID.

Multiple calls can share a schedule.
Use `run.calls` to separate named invocations. A declined attempt can
carry the same ID as a fallback. Inspect its outcome, route and name.
The innermost selection owns a launch. Tracing also tags launches in
`krn.record()` receipts. Replay still checks specialization, reduction
order and bits independently. Unscoped work can have a null ID.

The ID is `krn-v1-` plus SHA-256 of the decision as compact JSON with
sorted object keys, ASCII escapes and arrays in declaration order.
Equal IDs describe equal recorded facts. They cannot distinguish
unrecorded details such as two callback bodies with the same name.
Keep the source digest and specialization key for compiled identity.
Leave tracing off while timing.

### Profiling a single invocation

A layer can run twice with identical scheduling decisions. Separate
the device work of those calls by their enclosing Python methods.
This uses the `Step` class above and a profiler with device activity.

```python
from krn.profile import Profiler

step = Step(mask)
with krn.trace() as run:
    outputs, profile = Profiler.capture(lambda: (step(q, k, v), step(q, k, v)))

first, second = run.calls("step")
choice = second.decision("attention")
work = profile.for_call(second).for_schedule(choice)
previous = profile.for_call(first).for_schedule(choice)
durations = previous.kernel_ns, work.kernel_ns
failed = profile.for_call(second).select(lambda span: span.failed)
```

`for_call` accepts one named scope or a snapshot from `calls`. It
includes nested launches even if a host event filter omitted them.
`for_schedule` and `for_call` work in either order. If the first call
used another schedule, `previous.kernel_ns` is `None`. Inspect
`first.diff(second)` to see which decisions changed. Use
`profile.select` with a launch predicate and `run.select` with a host
event predicate. Neither query executes the layer again.

### Separating repeated executions

When two products run in the same method with the same schedule,
select them by execution. No labels or extra synchronization are needed.
Here `a` is CSR and `b` is a compatible matrix.

```python
from krn.profile import Profiler

with krn.trace(specializations=True) as run:
    outputs, profile = Profiler.capture(lambda: (a @ b, a @ b))

first, second = run.invocations("spmm")
before = profile.for_invocation(first)
after = profile.for_invocation(second)
choices = first.decision.diff(second.decision)
replayed = run.select(krn.Watch(invocation_id=second.id, kind="replay"))
```

A `krn.Invocation` identifies one execution of a decision. A held
plan gets fresh IDs on replay. Several launches can share one ID.
For example, register attention can split the keys and then merge
partial results. Both kernels belong to the register schedule inside
the enclosing attention call. `run.invocations("attention")` returns
both decisions in entry order. Select top-level calls with
`[item for item in run.invocations() if not item.ancestors]`.

`for_invocation` accepts the object or its integer ID on traces,
profiles and filtered device work. It includes nested schedules.
Use `nested=False` to keep only work owned directly by this decision.
A watch matches the direct owner. A trace can recover an invocation
from retained child events even if the decision event was filtered out.
A launch outside a scheduled region has no invocation ID.

For a layer decorated with `@krn.trace("step")`, narrow the search
to a method call first. For example, `run.calls("step")[0].invocations()`
lists the schedules used by the first step. Use the same invocation
to query the saved profile or examine `event.invocation` at a
host breakpoint.

On NVIDIA, the collector uses both CUDA driver and runtime correlation
to identify launches. This includes cuBLASLt calls and prepared replays.
The RTX 3090 check (job 361) linked all 27 FP32 products,
including 14 cuBLASLt launches, across automatic, krn and vendor
dispatch at sizes 32, 256 and 1,024.
A vendor host decision alone cannot establish GPU time. Check for
kernel records before comparing other libraries or graph replays.

Profile schema 9 adds the innermost `call_id` to launches and Perfetto.
For repeated measurements use `with profiler.measure("step") as step:`
and read `profiler.result().for_measurement(step)` after the session.
This selects direct work even when names repeat, without recording a
Python dispatch trace. Schema 8 added `invocation_path` alongside the named
`call_path` added in schema 7. Perfetto exposes both and the direct
`invocation_id`. A recorded launch also keeps its direct ID in the
receipt. IDs only identify work in the original run. Older profiles
return empty selections for paths they did not store. Use the schedule
ID to compare the same choices across runs.

### Following nested schedules

Use `run.calls("layer")` to find a Python method. `run.executions()`
returns its root schedules. `run.executions(nested=True)` lists every
schedule in entry order, including children. Each child appears once
in the list and is the same object in its parent's `children` tuple.

```python
from krn.profile import Profiler

with krn.trace() as run:
    outputs, profile = Profiler.capture(lambda: (layer(q, k, v), layer(q, k, other_v)))

first, second = run.calls("layer")
(before,) = first.executions()
(after,) = second.executions()
changes = before.decision.diff(after.decision)
inner = [child.decision.implementation for child in after.children]
total = after.work(profile).kernel_ns
direct = after.work(profile, nested=False).kernel_ns
```

Here `layer` is the [decorated method](#inspecting-a-repeated-method) with one
top-level attention call. Each `krn.Execution` has the decision, its invocation,
directly owned events and children in entry order. In split attention the inner
schedule can own both the partial results and the merge. The parent then has
no direct kernel duration (`None`). Adding parent and child totals would count
those launches twice. Kernel durations can overlap. Use `after.work(profile).timeline()`
to measure busy time when the device reports positioned activities.

A filtered trace keeps the ancestry of each retained event, even if an
ancestor has no retained events of its own. The device query still selects
all matching launches from the supplied capture. Use a profile from the same
run. Events without a scheduling decision anywhere above them remain in
`run.events` and do not create a tree.

A callable object can describe the decisions of interest across operations.
For example, catch a refusal under any schedule with a CSR operand.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class UsesLayout:
    layout: str

    def __call__(self, choice: krn.Decision) -> bool:
        return any(operand.layout == self.layout for operand in choice.operands)


packed = krn.Watch.under(UsesLayout("Csr"))
refused = packed & krn.Watch(outcome="declined")
with krn.trace(break_when=refused) as run:
    product = a @ b
    output = layer(q, k, v)

affected = run.select(refused).executions()
```

`Watch.under("attention")` tests the operation of the direct owner and
each enclosing decision. At a Python breakpoint, use
`[call.decision.implementation for call in event.invocation.lineage()]`
to follow that chain from the inside out. For failures before any schedule
exists, use `Watch(outcome="failed")` or narrow it by a named Python call.

#### Measuring a selection

A host method can define a profiling boundary with `@krn.trace("layer")`.
To find the GPU cost of all matching calls, select the host events and
join them to the profile captured in that scope.

```python
from krn.profile import Profiler

split = krn.Watch.constraint("row_split", passed=True)
watch = krn.Watch(call="layer") & split
with krn.trace() as run:
    output, profile = Profiler.capture(step)

matches = run.select(watch)
work = matches.work(profile)
busy_ns = work.timeline().busy_ns
```

`row_split` checks the four-warp threshold for automatic attention
row partitions, including jagged sequences. A longer row may also
pass `row_eight_warps`. Read `dict(event.decision.parameters)["parts"]`
for the selected partition count. Explicit lane counts and other
schedules may have no such checks. They match neither outcome.

`work` selects the union of scheduled invocations behind the matching
events. Repeated events for a call and overlaps between parent and
child selections count each launch once. Pass `nested=False` for direct
owners only. Unscheduled events have no invocation to join. Use
`profile.for_call(layer_call)` to include all launches in a named scope.
A missing device duration is unknown. Capture the profile and trace in
the same run, since invocation IDs are local to the process. For a
portable capture use `with krn.trace(profile="auto") as run:` and call
`step()` inside it. Read `run.profile.activity_gap` before attributing
kernel time. On HIP the trace can time the stream while native kernel
collection requires an external profiler.

#### Inspecting numerical checks

A checked operation can report an error limit and the observed maximum
absolute error. For example, after [a checked SYRK](syrk.md#checking-a-tolerance),
select the measurements belonging to its schedule.

```python
decision = run.decision("syrk")
checks = run.select(krn.Watch(kind="verification", schedule_id=decision.schedule_id))
for event in checks.events:
    check = event.verification
    print(event.invocation_id, event.route, check.reference, check.initial, check.final)
```

`route="refined"` records a repair attempt. Use `check.passed` for the
outcome. A failed check remains in the trace after catching the exception.
The measurements belong to each invocation and leave the schedule ID unchanged.

#### Checking launch resources

A kernel's `explain(...).bodies` lists the planned device launches, including
each phase when the compiler splits a reduction. Match each body to
its grid in launch order, including grids inferred from kernel loops.

```python
plan = kernel.explain(*args)
for name, blocks, size in zip(plan.bodies, plan.grids, plan.shared_bytes, strict=True):
    print(name, dict(blocks.parameters()), size)
```

`shared_bytes` gives the compiler’s planned shared memory per block in bytes,
including alignment and dynamic allocations. `None` means the compiler did
not report a size. The driver may change the allocation. Compare the plan
with `execution.resources(profile)` on the device.

`workspace_bytes` counts the temporary storage those phases request,
counting a shared buffer once.

Use the same interface for a layer, a sparse product or attention.
A grid declared with `Blocks` exposes its fixed dimensions through
`parameters()`. Schedules can add storage estimates. Each execution
compares those declarations with its own profiled launch.

```python
from krn.profile import Profiler

with krn.trace() as run:
    result, profile = Profiler.capture(step)

for call in run.executions(nested=True):
    for name, check in call.resources(profile).items():
        if check.status == "mismatch":
            breakpoint()
```

Inspect `call.decision`, `name`, `check.expected` and `check.observed`.
For explicit block grids, check `grid_x`, `grid_y` and `grid_z` as well as
`grid_blocks`. A 48 × 2 × 1 launch and a 96 × 1 × 1 launch have the same
block count but map different work to each axis. The checks also cover
threads per block and static plus dynamic shared bytes. In a schedule with
multiple launches, declare a stage with a parameter like
`validation.kernel` and its resources with the same prefix, such as
`validation.grid_blocks`. The unprefixed resources describe the
main implementation. When a kernel appears more than once, declare
its stages in launch order. For example, `gram.0.kernel` and
`cross.0.kernel` may name the same kernel with different grids.
Use `decision.launch_order()` to read the mapping from resource prefixes
to kernel names in submission order. A single grid belongs to the main
implementation even if `bodies` lists inlined callbacks. In a multi-stage
schedule, inconsistent declarations raise `ValueError`.
Resource checks require the complete sequence of direct kernel names.
An extra, missing or reordered name makes the checks `unmeasured`
with observed value `None`. Identical names with identical resources
cannot distinguish two swapped submissions. An empty mapping means
there are no comparable declarations. Profile totals can also include
nested operations. Use `call.work(profile, nested=False)` for direct stages.

For CUDA, `kernel.block_fill_pct` measures threads per block relative to
1,024. This is the value stored in the benchmark receipt's
`profile_occupancy` field. Use `kernel.resident_blocks` and
`kernel.occupancy_pct` from the linked profile for the launch's
theoretical residency when available. Neither measures achieved occupancy.

Follow `call.children` to inspect nested work. Captures can be saved
and reloaded while the corresponding trace is available.

### Finding expensive build stages

Use a separate diagnostic run for compilation. Enable specialization
events before the first call. For example, stop when an individual
compiler capture takes more than one millisecond.

```python
slow = krn.Watch.slower_than(1_000_000, stage="capture")
with krn.trace(specializations=True, break_when=slow) as run:
    result = a @ b
expensive = run.select(slow)
```

Without `stage`, the watch compares the whole host event, including
nested operations. With a stage name, a cached plan with no recorded
stages never matches. Neither measurement gives GPU execution time.

To inspect the first scheduled product in that trace, use

```python
first = run.invocations()[0]
builds = run.for_invocation(first).select(krn.Watch(kind="specialization"))
times = [(event.name, item.stage, item.host_ns / 1e6) for event in builds.events for item in event.build_times]
slowest_ms = sorted(times, key=lambda row: row[2], reverse=True)
```

`build_times` lists attempted stages in order. It covers capture,
backend admission, the IL bridge and passes, plan verification, legal
lowering, emission and backend compilation. A refused pass can be
followed by fallback. Repeated stages remain separate. Cached lookups
have no new stage timings. A replay can skip lookup entirely.

Stage times measure elapsed host time, including pauses. They exclude
some setup and cache work. The enclosing specialization's `host_ns`
includes those costs. Avoid adding it to the stage times or treating
either as GPU time. Disable tracing and profiling for leaderboard runs.

To profile a leaderboard example from the workspace root, run

```sh
mb run --timeout 180 --env krn sh -c '
  cd krn/krn.py || exit 1
  export PYTHONPATH=tests/bench/harness/src:tests/bench/common/py:src:.
  BUILDS=1 SPARSITY=bsr4 python tests/hardware/profile_cell.py \
    tests/bench/S5_attn/_krn.py set:n=100 float16 gpu 12 S5_attn
'
```

Use `csr`, `coo`, `ell`, `bsr2`, `bsr4`, `bsr8` or `bsr16` for a
compressed workload. The default is CSR. Dense workloads keep their
declared storage. The tool enters the benchmark check scope once and
profiles warm calls outside it.

### Profiling a GPU trace

`krn.trace()` records dispatch decisions and launch events without a
device barrier. At an ordinary Python `breakpoint()` in that scope,
inspect `krn.Trace.current().last`, `.events` or `.decisions()`. A
conditional stop uses `break_when=krn.Watch(kind="selection")`. In that
debugger frame `event` is the event just recorded. No separate recorder
or breakpoint hook is required. `stack_limit=0` skips Python caller
positions. Reading a schedule ID computes it once per invocation.

For long loops, use one bounded event history. The debugger and the
trace share it. For a one-frame stack, repeated calls at the same instruction reuse
the source location. The trace keeps no reference to the frame.
The limit counts matching events in completion order.
Older events expire, so a retained invocation can have missing children.

```python
with krn.trace("layer", limit=32, stack_limit=0) as run:
    y = krn.nn.attn(q, k, v, mask=lambda b, h, i, j: j <= i)
    breakpoint()
```

Inspect `run.last` in Python or find the named recorder in
`krn.debug.snapshot().objects`. Only an explicit snapshot copies the
history. Callbacks can read `krn.Trace.current()` while recording is
suspended to avoid tracing the debugger itself.

```python
with q.device, krn.trace("layer", profile=True) as run:
    y = krn.nn.attn(q, k, v, causal=True)
print(run.profile.report())
```

The current GPU supplies its own stream, architecture and ordinal.
Keep warmup and the profile inside the same device scope so the call
can reuse its prepared launches. Use `profile="auto"` to add native
kernel records when available.
The session checks support before the call. It never retries the workload.
`run.profile.activity_gap` explains unavailable collection. A nested trace
uses the outer session's features. Use `Profiler.auto(device)` for a
series of named measurements on one device.

```python
def layer():
    return krn.nn.attn(q, k, v, mask=lambda b, h, i, j: j <= i)


with q.device:
    layer()
    with krn.trace("layer", profile="auto", stack_limit=0) as run:
        y = layer()
print(run.profile.summaries[-1].stream_ms)
print(run.profile.for_call(run).kernel_ns, run.profile.activity_gap)
```

For repeated names, each profiled trace exposes its own `run.call_id`.
Use `run.profile.for_measurement(run.call_id)` for native work issued
directly in that measurement. This also works with `retain=False`.
IDs are local to the profiler. Nested measurements get separate IDs.

The stream interval includes gaps between launches. The kernel sum
counts overlaps and remains `None` without native records.

The same device scope works for repeated measurements.

```python
from krn.profile import profile_stages

with q.device:
    stages = profile_stages({"attention": lambda: krn.nn.attn(q, k, v, causal=True)})
print(stages.timing_text())
```

Each stage waits for the GPU. Set `trace=True` for an extra pass
with native kernel collection on Metal or CUDA. `Profiler.capture(fn)`
uses the active collector when available. Outside a session it uses
the current GPU. Use `device=` to select a GPU explicitly.

Use one GPU and one stream per measured block. The profiler drains
prior work, then measures host submission and the final wait separately.
The parent span's `stream_ms` covers the event pair when supported. It
can include host delays. Plain traces leave `run.profile` empty. Time
performance comparisons separately without trace hooks.

For native kernel activity, request the collector explicitly. To check
support before a run, use `Tracer.for_device().require(Activity.KERNEL)`
from `krn.profile`. It selects the current GPU and raises `TargetError`
with a reason and remedy if that collector cannot run. With more than
one GPU, use `with q.device:` or pass the device to `Tracer.for_device`.
The profiler resolves the same provider for the measured GPU.

```python
from krn.profile import Feature

with q.device, krn.trace("layer", profile=Feature.ACTIVITY) as run:
    y = krn.nn.attn(q, k, v, causal=True)
print(run.work().kernels)
```

`run.work()` joins device records with the retained invocations.
`run.select(watch).work()` uses the same profile. An explicit
`krn.profile.Profiler(q.device)` can also be passed via `profile=` for
a reusable session. Its summaries accumulate across calls. Nested
measurements on the same GPU reuse the active session when it already
collects the requested features. Request additional features at the
outermost scope. At a breakpoint, `Profiler.current()` from `krn.profile`
returns the live session or `None`. The session holds the GPU by reference.

The benchmark host uses the same device for timing and native capture.
With `--bench-profile`, in-process CUDA backends share krn's CUPTI
collector, including Triton and nvmath. CUDA records a single call
and reports the sum of kernel durations. Metal samples wall time on
a separate call and reports the union of device intervals on krn's
queue. Use `run.decisions()` to see both calls in an enclosing trace.

For a standalone krn capture, the benchmark opens a non-retaining
trace around the extra profiled call. The saved launch spans carry
the owning schedule ID and invocation path. An existing trace stays
in charge. The timing series runs before this capture. Check the
profile against the first input's schedule because the other inputs
in a rotation may take different routes.

Only the standalone harness still offers Mainboard capture for hosts
without krn. A child process must collect its own activity.

Metal and CUPTI record activity, and streams time work on Metal, CUDA and HIP. AMD's in-process
native collector and Intel event timing remain open. An unsupported
activity request raises an error.

To see where Python spends time submitting work to the current GPU,
collect [`cProfile`](#profiling-a-replay-with-python) in the same scope.

```python
from krn.profile import Feature

with krn.trace(profile=Feature.PYTHON) as run:
    y = pattern @ x
run.python.print_stats(sort="cumulative")
```

Use `Feature.PYTHON | Feature.ACTIVITY` to collect native kernels too.
Nested measurements share the outer session's Python collector. Read
statistics after the outer scope closes. A reusable profiler accumulates
them across calls. These Python statistics stay in memory, outside the
saved GPU report. Automatic Python spans and cProfile both need the
Python profiler slot, so collect them in separate passes.

#### Cost of observing a small GPU call

For a warmed 32 × 32 FP32 attention call with a tensor bias and a
captured window, the table gives median wall microseconds per call over
six batches of 32 calls in alternating order. Each batch completes before
the next one starts. These diagnostics measure the cost of observing
one workload. They do not enter the leaderboard.

| GPU | Plain | Trace | No stack | Last 8, no stack | Trace with stream timing |
|---|---:|---:|---:|---:|---:|
| M4 Pro | 133 | 142 | 139 | 140 | 147 |
| RTX 3090 | 217 | 236 | 228 | 232 | 242 |
| RTX 4090 | 127 | 144 | 138 | 140 | 149 |
| RTX 5080 | 130 | 149 | 141 | 146 | 152 |
| Radeon R9700 | 214 | 235 | 227 | 230 | 247 |

In this run, `krn.trace(stack_limit=0)` added about 6–13 µs per
call. With `limit=8` it added about 7–16 µs. The limit bounds retained
events. The trace still processes every matching event. Keep tracing
outside ranked timing loops. A debugger pause inside a measurement
counts toward elapsed time. Python statistics and native kernel
collection ran in separate checks outside these timing batches.

On December 14, jobs 511 and 2391 measured the remote rows. The lake
holds `krn-matwide-pins-loki`, `krn-matwide-provider-pedro-cvlab`
and `krn-matwide-all-m4` under `krn/krn.py/evidence/bench`.
Jobs 511 and 2392 each ran 16 focused checks per GPU, pinned by
architecture. All passed. The M4 run in `krn-matwide-defaults-m4`
passed 47 checks and exercised a real Python breakpoint. Earlier
measurements from jobs 505, 2381 and 2382 remain under
`krn-livetrace-*`. Jobs 499 and 2372 used `krn-midwintrace-*`
and `krn-midwin-fits/trace-m4.json`.

A December 14 follow-up used `tests.hardware.trace_gpu` with
32 warmed attention calls per batch and six alternating runs.
Each callback used a Python lambda. The table gives median wall
microseconds per completed call. The streamed column uses
`stack_limit=0`, a one-event recorder and `retain=False`.

| GPU | Plain | Trace | No stack | Last 8, no stack | Streamed | Stream timing |
|---|---:|---:|---:|---:|---:|---:|
| M4 Pro | 140 | 154 | 149 | 145 | 147 | 159 |
| RTX 3090 | 233 | 257 | 249 | 253 | 258 | 267 |
| RTX 4090 | 126 | 143 | 138 | 142 | 146 | 147 |
| RTX 5080 | 134 | 155 | 148 | 149 | 155 | 163 |
| Radeon R9700 | 235 | 258 | 250 | 251 | 260 | 270 |

Streaming limits retention. A Python callback still costs time.
Keep it outside the timing loop. A separate pass verified that a
measurement ID finds the native launch without retaining dispatch
events on CUDA and Metal. HIP provided stream timing only.
Lake runs `krn-v4end-loki` (536), `krn-v4end-pedro-cvlab` (2424),
`krn-v4trace-m4` and `krn-v4break-m4` include the GPU checks and
the M4 Python debugger transcript.

### Profiling a call with Mainboard

For a GPU call, let krn time the current stream. A Mainboard recorder
can own the only event history. With `retain=False`, krn still calls
the event sink and breakpoint predicate, and leaves `run.events` empty.
Use `limit=` instead when krn should own the history.

```python
from mb.debug import Recorder

history = Recorder(limit=32, where=krn.Watch(kind="selection"))
with krn.trace(profile=True, on_event=history, retain=False, stack_limit=0) as run:
    y = pattern @ x
    breakpoint()
```

At the breakpoint inspect `history.events[-1].decision`. Inside an
event callback or a conditional stop, `krn.Trace.current().last` gives
the current event even with retention off. Once the callback returns,
`run.last` is empty in this example. After the block read `run.profile`.
For a krn-only history, use
`krn.trace(limit=32, where=krn.Watch(kind="selection"))`.

`krn.Trace`, `krn.profile.Profiler` and `mb.Profiler` all accept
`runfunc(func, /, *args, **kwargs)` and return the synchronous result.
Both profilers also support `with profiler.measure("layer")` and
`@profiler.measure("layer")` for synchronous code. Bind a GPU with
`krn.profile.Profiler(device)` or `mb.Profiler.for_device(device)`.
The Mainboard CLI and trial runner use its standalone profiler. Each invocation gets a new
`call_id` within its profiler, even when the name repeats. Nested
measurements restore the enclosing ID on exit.

With Mainboard installed, this example uses the current device and a
prepared sparse matrix `pattern` on that device. The same profiler can
wrap any callable. Neither package imports the other at runtime.

```python
import krn
from mb import Profiler
from mb.debug import Recorder

spans = Recorder(limit=32)
profiler = Profiler.for_device(x.device, on_event=spans)
selections = Recorder(
    limit=32,
    where=krn.Watch(kind="selection"),
    group_by=lambda _: profiler.current_call,
)
with krn.trace(on_event=selections), profiler.measure("layer") as call_id:
    y = krn.nn.attn(x, x, x, mask=pattern)
for event in selections.events_for(call_id):
    print(event.schedule_id)
timing = spans.events[-1]
print(timing.call_id, timing.wall_ms, timing.stream_ms)
```

Use `break_when=krn.Watch(operation="attention")` on the selection
recorder to inspect the host event with Python's debugger. Create a new
profiler inside each stream context. The stream advertises device
timestamps through `device_timing`. Without them, `stream_ms` is `None`.
The event interval can include queue gaps, compilation and debugger
pauses. Use separate uninstrumented batches for
speed comparisons. `krn.profile.Profile.load(path)` reads the architecture
and call IDs alongside stream intervals saved by `profiler.result().save(path)`.

CPU checks use wall time. Intel Level Zero has no event clock here.

### Timing submission and completion

For a warmed product, time both sides of the final synchronization
in each batch. Here `a` and `b` already live on `device`.

```python
from krn.profile import profile_call, steady

sample = steady(lambda: a @ b, sync=device.sync, calls=16, batches=15)
paired = tuple(zip(sample.submit_us, sample.drain_us, sample.samples, strict=True))
with device:
    report = profile_call(lambda: a @ b, calls=16, batches=15)
if report.ladder is not None:
    layers = {rung.name: rung.sample for rung in report.ladder.rungs}
```

Each tuple holds per-call microseconds in submission, the final wait
and the entire batch. The first two add to the third for each sample.
Their separate medians can differ from the median total. Submission
includes any blocking inside the call. The drain includes outstanding
work and barrier overhead. Read `report.device_us` for the union of
device kernel intervals measured in a separate profiling pass.
When only stream timing is available, `report.stream_us` gives the
average interval per call, `device_us` stays unset and `activity_gap`
explains the missing records.
Omitting `sync` leaves both phase tuples empty. The same fields work
with `benchmark` and the hot and idle samples of `latency`.

On Metal, `stream.sync()` submits any open batch and waits on the last
command buffer, including graph replays. A device with one stream uses
the same path for `device.sync()`. Explicit `stream.record()` calls still
create distinct timing points. A warm timing includes the wait on
each call. A sustained timing shares that cost across the batch.

Compare a short queue with a batch long enough to sustain throughput.
For a held call, `make` times allocation and view creation alone.
If replay retains scratch, `make` and `allocate` use a private set
of buffers during profiling. Each iteration gets a fresh result.
Check `rung.workspace_bytes` for the bytes reused in those two layers.
These measurements model an idle workspace. Only the live replay
also checks the lock and allocates fresh scratch on contention.
`queue` reuses tensors. `allocate` includes both making and queueing,
with buffers retained through completion. `replay` adds input and
context checks and result construction. These are separate experiments
with overlapping work. Avoid summing them or interpreting differences
as exclusive CPU time. A function running two independent replays
retains aggregate measurements and has no single replay ladder.

### Reusing a watch

`krn.Watch` is an immutable callable. All supplied filters must match.
`call` looks up a label anywhere in the enclosing path. `name`, `kind`
and `outcome` describe the event. `schedule_id` includes child launches.
`target` and `route` match exact strings. `operation` matches only events that
carry a decision. [`Watch.under`](#following-nested-schedules) also matches
their launches and nested schedules. A watch with
`changed_from` compares decisions for the same operation. Omit `fields`
to catch every change or give a tuple of exact diff keys to match any
one of them. A new or removed parameter counts as a change.

Match an exact schedule parameter with `Watch.parameter`. A missing
parameter never matches, even when the expected value is zero.
For example, pause at the completed decision that recorded a strided
key tensor, then find the same events in an existing trace.

```python
strided = krn.Watch.parameter("kv_access", "K: strided rows")
with krn.trace(break_when=strided) as run:
    result = layer(q, k, v)

sites = [event.site for event in run.select(strided).events]
```

Combine watches with `&`, `|` and `~`. A callable can be the right
operand or a watch's `predicate`. For a previous decision `baseline`,
stop on a changed implementation or unsuccessful work inside a layer.

```python
changed = krn.Watch(changed_from=baseline, fields=("implementation",))
problem = ~krn.Watch(outcome="returned")
watch = krn.Watch(call="step") & (problem | changed)
with krn.trace(break_when=watch) as run:
    result = step(q, k, v)

sites = [(e.site, e.reason, e.changes_from(baseline)) for e in run.select(watch).events]
```

Each scope applies `where` before storage, `on_event` and `break_when`.
An enclosing unfiltered scope still sees every event. Pass the same
watch as `break_when` alone to preserve history and stop with `event`
in scope. Source locations identify host
calls. They cannot identify a specific asynchronous GPU completion.

### Comparing decisions

Use `krn.structure(x)` to inspect storage, `kernel.explain(...)` to inspect
specialization, and `krn.trace()` to see the decisions and attempts made
during a call. Use `krn.profile` for measured GPU time.

For example, compare a packed attention call with another using a
different mask on the same Q, K and V.

```python
with krn.trace() as first:
    y = krn.nn.attn(q, k, v, mask=mask)
baseline = first.decision("attention")

with krn.trace() as second:
    z = krn.nn.attn(q, k, v, mask=other_mask)
changes = baseline.diff(second.decision("attention"))
```

`changes` maps each changed field to its old and new values. Parameters
use names such as `parameters.parts` and `parameters.longest`. A missing
parameter contributes `None`. The operand descriptions contain shapes,
types and buffer sizes. No tensor contents or addresses enter the diff.

To stop on a particular change, pass a predicate to the context manager
or decorator. Inspect `event.decision` at the prompt. Events without a
decision for this operation return an empty mapping from `changes_from`.

```python
changed_schedule = krn.Watch(changed_from=baseline, fields=("implementation", "parameters.parts"))
previous_matches = second.select(changed_schedule)

with krn.trace(break_when=changed_schedule) as run:
    for pattern in masks:
        y = krn.nn.attn(q, k, v, mask=pattern)

history = run.decisions("attention")
```

This watch stops in `Trace.receive`. The caller's local variables may be
several frames up. The watch holds the baseline, so inspect it directly.

```text
(Pdb) p event.site
(Pdb) p event.changes_from(self.break_when.changed_from)
```

For a custom predicate, you can also put `breakpoint()` in your own
callback. Run `evaluate(empty_mask)` with a CSR mask
that stores no entries. In pdb, `p changes["parameters.slots"]` shows
the old and new slot counts.

```python
def watch(event):
    changes = event.changes_from(baseline)
    if "parameters.slots" in changes:
        breakpoint()


@krn.trace(on_event=watch)
def evaluate(pattern):
    return krn.nn.attn(q, k, v, mask=pattern)
```

`decision()` raises `LookupError` for zero or multiple matches.
`decisions()` preserves order and repetitions. Filter with
`kind="selection"` for new choices or `kind="plan"` for decisions
reported by a cached launch sequence. A prepared product can attach
its choice to a `replay` event. The choice describes the schedule.
Inspect `run.events` for actual refusals, failures and launches.

### Describing a custom layout

The host can discover a layout's metadata through an ordinary method.
For a run-length representation with a fixed repeat count, the storage
class can define the following method.

```python
def storage_parameters(self) -> dict[str, int]:
    return {"repeat": int(self.length) // self.values.shape[0]}
```

Use only known host metadata and handle empty shapes if allowed. Return
string keys and Python integers. The method may be inherited. It adds
facts to `krn.structure(x).parameters` without adding fields to the device
argument. It does not register a multiplication algorithm. Device
methods such as `row`, `span` and `locate` describe how to access data.
For example, ordered COO overrides `peer_span` to check neighboring row
boundaries directly. Sparse matmul and attention both use that check.

### Migrating from the earlier development API

| Earlier name | Current name |
|---|---|
| krn.lib.attention | krn.nn.attention |
| krn.lib.trace_attention | with krn.trace() around the ordinary call |
| krn.lib.matmul, spmm, spmv, plan_matmul | krn.la with the same function names |
| krn.la.matmul on tiles | krn.la.tile_matmul, or the @ operator |
| krn.lib.general.General | krn.ops.General |
| krn.Lib and configure(lib=...) | krn.Dispatch and configure(dispatch=...) |
| krn.lib.LibOptions | krn.la.ProductOptions |
| krn.lib.explain_attention, explain_matmul | krn.nn.explain_attention, krn.la.explain_matmul |

The attention explanation describes a portable plan. The product explanation describes
candidate selection. Neither observes execution. Use the same trace for both.
