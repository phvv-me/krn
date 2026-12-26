# Kernel guide

[First kernel](../README.md) · [Examples](../examples/README.md) · [Measurement](../roadmap/benchmark.md)

## Hardware and placement

Python 3.14 on macOS or Linux. A CUDA device also needs its NVIDIA driver, which pip cannot install; the CPU device needs nothing else:

| Device | System packages | Python extra |
|---|---|---|
| CPU | none | `krn[cpu]` |
| NVIDIA GPU | the NVIDIA driver for CUDA 13; cuda.core, libNVVM and nvJitLink come with the extra, which the default cuda-python backend needs | `krn[nvidia]` |
| Apple GPU | macOS with Xcode's Metal Toolchain, whose `metal-as` is found through `xcrun` | `krn[apple]`, for the Metal bindings |
| Intel GPU | Experimental Level Zero, Xe driver and Intel compute runtime | `krn[intel]`, for LLVM |
| AMD GPU | Experimental HIP, COMGR and amdgpu, and `rocm-device-libs` (conda-forge or ROCm) for the math functions | `krn[amd]`, for LLVM and hip-python |

`krn.devices()` yields each device krn can launch on here, in index order: the GPUs whose backend loads, and no adapter krn refuses. `krn.device(i)` is the device at index `i` of that list, `krn.device(device.token)` names a device by its token, and `krn.device()` is the default usable device.
On a machine with no usable GPU there is no default: `krn.device()` raises a `DeviceLookupError` that says why.
Check the [current qualification status](../roadmap/hardware.md) before timing. A visible adapter can still fail to initialize.

A kernel reads a host array in place only where `device.shares_host` is true: an Apple GPU, an NVIDIA GB10 or Jetson Thor, and a GH200. A PCIe card copies.

## Arguments and specialization

A call takes its device from the tensors it is given, or from `with device:` when its arguments are host arrays; a call names no device.
A call whose arguments are NumPy arrays alone runs on `krn.device()`, and a call on tensors that all live on one device runs there; tensors of two devices in one call are refused by name.
A NumPy array places nothing: `kernel(array, out)` copies each array to the device, copies the arrays the kernel writes back into the caller's memory, and returns with them filled, and `kernel[device](array, out, launch=Items(n))` names the geometry the same way.

Parameters need no annotation.
Each call binds the dtype and rank of its arrays and the layout class of each one (axis order, unit stride, contiguity, broadcast axes and whether a 32-bit offset reaches it), so a transposed view, a strided slice and a broadcast each get their own specialization, while arrays of one class share one.
A struct binds its class, and a Python `int` or `float` is a weak scalar that adopts the type it meets at each use.
A struct may hold other structs, and a field annotated with a base `@struct` takes any of its subclasses, whose methods the kernel then calls.
A parameter annotated `type[A]` takes a number type, as `kernel(x, out, acc=T.f32)` does for an accumulator: it binds the type parameter `A`, reads as that type in the body (`x[i].to(acc)`, `acc(0)`, `zeros(acc, 64, 64)`), and keys the launch like a `Const`, so each type is its own specialization.
A parameter may be annotated with a set of number types in place of a type parameter: `row: T.Integer` takes any integer and `x: Vector[T.fp]` a vector of any float, each such parameter with its own type, in an entry, a helper and a struct's method, and an argument outside the set is refused with the conversion to write. A type parameter is still written where two parameters share one type or the result has it (`def twice[F: T.fp](v: F) -> F`). A `type` alias of a union of structs, of the kernel's file or of one it imports from, takes each member and refuses another struct by name.
A Python `bool` is the one-bit type `T.u1`, which a comparison also returns: a mask is `u1`, and a NumPy `np.bool_` on the host. In arithmetic it is the number 0 or 1, as in Python: `(a > 0) + (b > 0)` and `(a > 0).sum(1)` are i32 counts, and `n + (a > 0)` stays in the type of `n`. The operators `&`, `|`, `^` and `~` keep it a mask.
An annotation still checks as before.
A literal dimension is a promise the launch checks by name: `Vector[T.f32, Literal[4]]` refuses a length-5 array before any device work, and a dimension shared by two arguments is not yet expressible. `x.T` and `x.transpose(*axes)` are views of the same storage that copy nothing, `x.copy()` makes a dense device copy that owns its storage (for a vector or a matrix), and a kernel defined in a `@struct` binds the struct as `self`, so `Scale(factor=T.f32(2.0)).apply(x, out)` runs it.
The host methods `x.sum`, `x.max`, `x.min` and `x.mean` take `axis` and `keepdims`, reduce one axis or every axis, and return a device tensor of the operand's type: a sum or mean of a float of 32 bits or fewer folds in f32, and a mean of an integer is refused by name.
In a notebook a kernel may sit in a later cell than the structs and krn names it uses, which it reads from the notebook's namespace, and a struct redefined in a new cell is read by the next launch.
The host scans `x.cumsum()` and `x.cumprod()` run along a vector or the rows of a matrix and return a device tensor of the operand's shape and type: a float of 32 bits or fewer folds in f32, an integer wraps in its own type, and a cumsum of a mask counts in i32. `krn.math` holds the reductions of a tile as plain functions `f(x, axis=-1, keepdims=False)`, NumPy's names: `mean`, `var`, `std`, `rms`, `mean_abs`, `amax`, `amin`, `ptp` and `logsumexp`, with `softmax` and `log_softmax` over an axis, and linear algebra is `krn.la` (NumPy's `linalg`): the vector norm `la.norm` (`ord` 1, 2 or `math.inf`) and `la.normalize`.
Each reduction is a kernel, so it is called in a kernel, passed to one as an argument, or bound by `functools.partial`, and a parameter that receives a kernel needs no annotation. Every operation of `krn.math` is passed the same way, as `math.atan2` or `math.softmax`. `krn.la.normalize(x, axes, center=..., scale=...)` is every normalization over the `axes` trailing axes of a device float tensor in one function, `(x - center) / scale` on each line, the center a reduction of the line and the scale one of the moved line: `center=math.mean, scale=partial(math.rms, eps=1e-5)` is a layer norm, `scale=math.rms` alone an RMS norm, `scale=la.norm` divides by the Euclidean norm, `math.mean_abs` by the mean magnitude, and `center=math.amin, scale=math.ptp` maps onto [0, 1]; `la.softmax(x, axes)` and `la.log_softmax` are the softmaxes.
A line stays in one block and is read once, and any reduction runs there, a user's kernel too, until the device finishes sooner with [several blocks a line](#rows-of-a-loop); it is then cut into chunks and read twice, and takes the listed reductions, whose chunk forms are built from the chunks' shifted sums and extremes. `x.reshape(*shape)` sees a device tensor's storage with another shape of as many elements, one extent -1 to infer.
A kernel returns the arrays it allocates at the top level of its body: `out = empty_like(x)`, `out = empty((a.shape[0], b.shape[1]), dtype=a.dtype)` or `total = full(1, 0, dtype=T.u32)`, then `return out` or `return lo, hi`.
The host plans each shape from the inputs before the launch (`x.shape`, `x.shape[k]` or a constant), and `empty_like` takes the input's element type unless `dtype=` names another. `empty` and `empty_like` leave the array uninitialized, so each element is written once: every axis is covered by an `items(n)` loop over a rank-one array, by `for b, c in items(n, m)` over the row-major pairs of two axes (one item per pair, each name read from the flat index), by one thread per element under `if i < n:` of `i = grid.thread_rank()` (which sizes the launch from the array), by a `block.tile` axis, or by a `pipelined` loop over the axis. A `range` loop inside an `items` loop covers another axis (`for i in items(rows):`, then `for j in range(cols):`), `rows, cols = x.shape` and `len(x)` name extents, and an `if` and its `else` may each write the element. An expression over whole arrays is returned as it is written, as `return 2 * x - y.relu()`, and `x *= 2` updates an array in place. It takes operators, every elementwise function and method, `math.where`, `min` and `max` of several values, conversions such as `(x / 2).to(T.f16)`, a reduction along one axis (`x - x.mean(1, keepdims=True)`, `(a * b).sum(1)`, `x.argmax(0)`), a view (`x.T`, `x[::-1]`, `x[:, 0]`) and a product (`a @ b`). Arrays of two types meet as they do in a loop, and a sum or a running total of an integer below 32 bits is an i32. An array of fewer axes is lined up by its last ones, so `matrix + row` adds the row to every row. Lengths that do not agree are refused at the launch with a `ValueError` that names both, and only an axis written as `:1` or `None` stretches. `full` starts the array at a Python number, so the body may write part of it or accumulate into it with atomics, and a one-element vector stands in for a scalar, read on the host with `.item()`.
A rank-zero result is refused by name.
A subscript that names fewer axes takes the others whole, as in NumPy: `x[i]` of a matrix is its row `x[i, :]`, `a[i] @ b[:, j]` is a dot product, `a[rows] @ v` multiplies a tile of rows by all of a vector, and `for value in x[i]:` walks the row's values. `.T` swaps the axes of a matrix or a tile, so attention for one query is `out[i] = (q[i] @ k.T).softmax() @ v`, for as many keys as their scores and weights fit a block's shared memory (about 4,000 on Apple).
A call with NumPy arguments only returns the arrays as device tensors.
A struct's fields are device tensors too, so host data enters one as `krn.tensor(array)`, as in `Column(values=krn.tensor(arr), ...)`, and a NumPy array in a field is refused by name.
A configured kernel chains its brackets in either order: `gemm[Tiling(bm=64)][device](a, b, c)` is `gemm[device][Tiling(bm=64)](a, b, c)`, and naming two devices, or two configurations, raises a TypeError that names both. `krn.tensor(array, device=device)` copies any object that implements the interop protocols (DLPack, the array interface, the buffer protocol, nested sequences and scalars) to a device tensor, as `torch.tensor` does, and `krn.asarray(array, device=device)` views its memory where the device can share it, as `torch.as_tensor` does; `krn.empty(shape, dtype=..., device=...)`, `krn.zeros`, `krn.ones`, `krn.full(shape, value, dtype=..., device=...)`, `krn.eye` and `krn.arange` allocate one, and `tensor.numpy()` copies one back.
A CPU or Apple GPU tensor also exports its host memory through the same protocols, so `np.asarray`, `memoryview`, `np.from_dlpack` and `torch.from_dlpack` read its bytes with no copy once the launches that wrote them settle; CUDA card memory refuses the host protocols by name. `device.sync()` blocks until everything queued on the device has run and releases the arguments of the launches it finished.

The NVIDIA backend, `nv`, prints each kernel as NVVM IR text and compiles it through libNVVM and cuda.core. krn writes and compiles no C or C++, and every backend builds on a Python-native stack.
Each backend is one object in `krn.backends`, named by its vendor: `krn.backends.nv`, `apple`, `cpu`, `amd` and `intel`. `is_available()` says whether this machine can run it, and `unavailable_reason()` says why not.
A kernel with `breakpoint()` is built for debugging with no setting: line tables are always on, and the breakpoint lowers to a debug trap. Mainboard profiles time and memory on the host and the device.

Compiled kernels are kept on disk between processes, in `~/.cache/krn` unless `krn.configure(cache_dir=...)` names another directory: Metal libraries and NVIDIA cubins, 512 of each at most, the least recently used removed first. `krn.Cache(disk=False)` keeps them in memory only, and `disk_bytes` bounds each store in bytes.
A call that repeats the tensors and numbers of a recent call submits the launch already encoded for them, so a kernel called in a loop costs one dispatch.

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

A chain of tile methods, `(x[r, c] * scale).exp().clip(0.0, 1.0)`, is one expression per element with no temporary in memory. `Kernel.explain` lists each step with its line and column and each region boundary with its reason, and it also says where the launch would run: the device of each argument, the winner and why it won, the stream, the backend, and whether the specialization is cached or compiles; an explicit device that cannot run the arguments is explained as a refusal.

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
The method forms take the same argument, `x.tanh(method="precise")` and `x.tanh_(method="precise")` of a tile, `x.softmax(method="precise")` picks the exponential inside, and its type is `T.Method`, so the 2 type checkers refuse any other name.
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

`T.f128` is the binary128 float. An NVIDIA device of compute capability 10.0 or later computes it (an RTX 5080 does): `+ - * /`, conversions, and `exp`, `log`, `sqrt`, `sin` and `tanh`, which are NVIDIA's FP128 functions linked into the kernel. Every other device refuses an f128 value by name. NumPy has no binary128, so an f128 array on the host is a record of the 2 words of 64 bits of each value, the low one first.


## Products and scheduling

The storage of the left operand states its structure, and `a @ b` multiplies each of them by a dense matrix:

| Structure | Storage of a host array or a device tensor `x` |
|---|---|
| CSR, COO, ELL and BSR | `krn.la.sparse.csr(device, x)`, `coo`, `ell` and `bsr(device, x, 16)` of a host array |
| N:M, two kept of every four entries in a row | `krn.la.NM.from_dense(x, N2M4)` of a tensor |
| symmetric | [`krn.la.Symmetric.from_dense(x)`](syrk.md#keeping-the-lower-half) of a tensor |

For each consecutive group of four entries in a row, `NM.from_dense(x, N2M4)`
accepts up to two nonzeros. It reports the first invalid group. Use
`NM.prune(x, N2M4)` to keep the two largest magnitudes explicitly. `N1M2` keeps
one of each pair. Call `to_dense()` to unpack.

For a packed 2:4 left operand and a matching FP16 or BF16 right matrix, `a @ b`
and `krn.la.spmm(a, b)` use the sparse tensor cores of supported NVIDIA devices and
return FP32 by default. `NM.from_dense` packs a valid matrix and locates the
first offending group of an invalid one. Supply an `out` matrix of the input
dtype to `spmm` to round once after FP32 accumulation.

The lower-level `krn.lang.nv.nm_matmul` exposes `mma.sp` from sm_80. It also
accepts 2:4 s8 and u8 with i32 output, and 2:4 e4m3 and e5m2 from sm_89.
For 1:2 f32 inputs request `precision="tf32"`. Both operands lose precision.
Compare compressed encodings with identical nonzeros, arithmetic and output.
Report packing and reuse separately.

`la.matmul(a, b, precision=...)` runs the candidate its rule names for the problem, a vendor library or krn's own kernel, with nothing timed by the call, and its `precision` is per call: `"exact"` (the default) runs each routine's own arithmetic, `"emulated"` asks for emulated float64.
On float64 operands `"emulated"` runs cuBLASLt's FP64 emulation on NVIDIA Ampere and newer; other targets refuse it by name.
Operands of fewer than 8 bits (fp4, fp6), and of 8 bits on an Apple GPU, are widened to float16 on the device, with a warning that names the copy, and their product is held in float32.
Stacks whose matching leading axes can be reshaped into a batch multiply in one call, for example `la.matmul(q, k.transpose(0, 1, 3, 2))`.
FP16, BF16, FP32 and FP64 inputs use one tiled launch on targets that support their type.
NVIDIA can also select cuBLAS strided batched GEMM.
The result defaults to the input type.
Supply an FP32 `out` to retain the FP32 accumulator for half-precision operands.

On an Apple GPU the host `@` is one `General` with a body for each way the device has to multiply: krn's own kernel, MPS and MPSGraph (bfloat16).
`krn.la.plan_matmul(a, b)` prepares a product: it executes the first one and binds its buffers. A plan pays setup once, so
it can take another body than a single call. `plan.algorithm` names it. `krn.lang.apple.mps.matmul` and
`krn.lang.apple.mpsgraph.matmul` call Apple's libraries directly.

A general host function has one body a class of device (`krn.ops.General`): its own body is krn's kernels, and `@name.on(NV)` or `@name.on(Apple)` adds a body that calls a vendor library, reached as `krn.lang.<vendor>.<library>` (`krn.lang.nv.cublas`, `krn.lang.nv.cudnn`, `krn.lang.apple.mpsgraph`).
Nothing is tuned or timed at run time: a function's `costs` rule gives a number for each body from the sizes and types of a call's arguments and the device's facts, the call tries the bodies in that order, and one call takes one body in every process, which `name.label(...)` names before the call. `krn.ops.routes.seconds` is the rule krn's own functions use: each body has a measured route (`krn.hw.routes.Route`: the seconds a call costs whatever its size, and the share of the device's peak rate it reaches on a large problem), and a call's work (`krn.ops.routes.Work`: operations, bytes moved, and how many of the device's compute units a small grid leaves idle) at the device's peak rates (`device.adapter.peak.seconds`) gives each body's seconds.
The routes live in one table (`krn/hw/routes.toml`), fitted once a device by `tests/hardware/heuristics` (`routes.py` times every body apart, `fit.py` fits the table and logs how far its picks are from the fastest body); an architecture nobody measured reads its family's rows (`sm`, `apple`), and with no row at all the vendor's body goes first.
A library of one's own writes `@partial(General, costs=...)`, a function of the call's own arguments that returns any numbers that order its bodies, and `plan_costs=...` where a plan of the call orders them differently.
Products, products of stacks, convolutions, running sums and attention choose this way.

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
The RTX 4090's fp8 instruction keeps 13 bits below the largest addend of a sum, where the RTX 5080's keeps them all.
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
A tile there is at most 128 by 256 and its K step whole instructions, and a loop may zero an accumulator and fill it again. A float16 or bfloat16 product stays on `mma.sync`.
A card without tensor memory refuses the placement by name, and so do a product `tcgen05.mma` does not multiply, a placed tile that no product takes, and a product that adds to a placed tile outside the one run that starts at its zeros (products in a row, or the one loop that carries them).
In a `pipelined` loop a product into tensor memory lays its tiles as each step comes and keeps no ring of stages, which `explain()` says.
One session a card, 4096 cubed in 128 by 128 tiles: NVFP4 takes 9.5 ms on the Thor and 1.45 ms on the RTX 5080; the Thor's route stages every operand twice and is not tuned yet. `krn.lang.nv.tcgen05` is the same unit by hand (`alloc`, `descriptor`, `mma`, `mma_scaled` for the three block-scaled kinds, `commit`, `load`, `store`), over tiles that hold a row's codes packed at the type's own width, 16 codes to 16 bytes under `kind::mxf8f6f4` and 32 e2m1 codes under the `mxf4` kinds. `krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4(a, b, c, sa, sb)` is NVFP4's block-scaled `mma.sync` (`kind::mxf4nvf4.block_scale.scale_vec::4X`) called with a lane's registers as PTX lays them, on sm_120a (sm_121a by the target table, not run): four u32 words of eight e2m1 codes of `a`, two of `b`, four f32 accumulators, and one u32 word of four e4m3 scales for each operand.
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

`krn.lang.nv.tcgen05.load_max(address, 32)` returns the largest of a
lane's 32 adjacent FP32 columns and then the columns in address order, so
a softmax kernel reuses its scores at once. All lanes of a warp pass the
same base address, and the width is a compile-time power of two from 2
through 128. It waits for the loaded registers. The caller owns the
allocation, the producer's synchronization and the deallocation. It needs
`krn.Feature.TENSOR_MEMORY_REDUCTION` (sm_103a and sm_110a).

```python
tile = tcgen05.load_max(address, 32)
peak = tile[0]
for i, score in enumerate(tile[1:]):
    weights[row, i] = math.exp(score - peak)
```

`tcgen05.load_columns(address, 32)` returns the 32 columns alone and needs
only `TENSOR_MEMORY`. The
[PTX instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
takes a maximum across columns and no sum, so softmax mass needs its own
accumulator.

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

`PackedRows.slots(i)` yields the column and physical offset of each stored slot, and `row(i)` reads the value there. To
support a layout of your own, derive from `PackedRows` and implement `slots` with the same start and stride arguments.

Packers keep the longest physical row length for scheduling, and the number of neighboring rows that list the same keys
(`common_rows`). Both are hints that never bound a traversal: a block that shares keys across rows checks the live
columns on every launch, and one whose check fails walks its rows alone.

`a @ b` takes the first schedule that fits the layout, the type, the number of output columns and the row length: a
thread an output for short rows, one to four warps a row for longer ones, a tile of a stored or checked 8 by 8 or 16 by
16 block on the matrix unit, or packed 64-bit words of a contiguous right operand on NVIDIA. The rules stand in
`krn/ops/product/packed.py`, one function each. `run.decision("spmm")` names the kernel and the grid.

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

The tensors have the shapes `[T,D]`, `[H,T,D]` or `[B,H,T,D]`. Use one rank and one dtype (FP16, BF16 or FP32). Rank
three means heads. Q and K share a feature width. K and V share a sequence length and head count. All batches match. The
result has Q's shape with V's width.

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
positional slots and keywords.

Here the causal rule (`j <= i`, aligned at the upper left) and the window
intersect the shared packed pattern. A slot that holds zero excludes its key.
A predicate can go in `mask` alone, or in `mask_mod` alongside a packed pattern.

Each visible key contributes `score_mod(dot(q, k) / sqrt(width), b, h, i, j)`.
A bias or another scale is a `score_mod` that reads it. Both callbacks run inside
the kernel and must use operations krn can compile. Return a finite score or
negative infinity to exclude the key. A fully masked row returns zero. Use
finite inputs.

### Composing attention callbacks

[Example 660](../examples/working/660_dense_customize_attention_scores.py)
checks document boundaries against a closed form and a NumPy reference.
Its compressed window limits the keys the kernel visits, and a predicate
further restricts them. To combine callbacks, write a function that calls them:

```python
def modify(score, b, h, i, j):
    return soften(score, b, h, i, j) + (1.0 if i == j else 0.0)


with krn.trace() as run:
    y = krn.nn.attn(q, k, v, mask=pattern, mask_mod=same_document, score_mod=modify)
print(run.decision("attention").implementation)
```

A predicate cannot restore a key absent from the packed pattern. The compiler inlines the nested calls and passes each
captured tensor as a live operand. A callback can forward `*position` to another device call. Indexing the variadic
tuple and unpacking `**kwargs` remain unsupported.

Packed attention records a private copy of constant callback bindings.
Rebuilding the same callback can replay the launch. Changing a keyword or
a boxed scalar, including the sign of zero, changes the match. Nested
tensor bindings take the ordinary launch path to read the live buffers.

### Replaying views of structured operands

An operation such as `a @ b` can unpack a frozen sparse operand and pass
its index buffers or a reshape of its values to a kernel. A fresh view
of the same field can reuse the recorded work. The runtime borrows the
tensor through a weak reference while the caller holds the structure.
The launch reads the current buffer and produces a fresh output.
Replacing the structure requires its own recording. When a standalone
argument aliases a field, the recorder declines the ambiguous binding.

A `replay` event whose `route` is `held` says that the whole call was
reused. A cached kernel launch alone does not establish that
the surrounding Python dispatch was reused.

### Replaying packed attention

A repeated `krn.nn.attn(q, k, v, mask=pattern)` replays its launches. The runtime checks two recordings per input before
it does. It checks fixed descriptors by identity and tensor arguments by view, device and storage sharing, and repeated
calls can alternate up to four compressed inputs. COO is sorted by row. Keep its index arrays unchanged. Traces
distinguish a whole call (`route="held"`) from a single pinned kernel.

A full or causal call without callbacks has three kinds of body. `rows` gives each query row a block. `registers`
multiplies tiles on the matrix unit, 64 query rows a block on NVIDIA and 16 on Apple, and keeps every sum in registers.
Portable products take the rest. Rows and tiles can split the keys of a row into up to 64 ranges, which a second launch,
`join_ranges`, folds.

In FP16 and BF16 a weight is rounded once, to V's type, and the products
add in FP32. On SM86, SM89 and SM120a an FP16 call of 512 keys or more
adds the products of one key tile in FP16, which those cards do twice as
fast, and the tiles in FP32. Setting
`reproducibility=krn.Reproducibility.REPEATABLE` keeps FP32 throughout.

A call with a packed mask or a callback accumulates the maximum, the exponential sum and the weighted values online. The
kernel depends on the feature widths, the row length and the number of rows that share keys: a thread or up to eight
warps a row, tiles of two to 64 keys, or one tile of keys and values for eight rows. An empty row returns zero. The rules
stand in `krn/ops/attention/masked.py`.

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

## Inspection and replay

To see what the compiler did to a kernel, print `kernel.explain(...).planned`, the kernel after every pass with the decision of each ([the text](ir-grammar.md)). `krn.configure(**{"debug.keep": frozenset({"ir", "source"}), "debug.dump_dir": "artifacts"})` saves the last form and the LLVM text of each kernel.

A parameter annotated `float` is a runtime scalar on every device: a double where the device has one, a float32 on an Apple GPU. A stream periodically marks the work that holds launch arguments. Completed markers let the runtime release those holds. The usual limits are 256 launches or 256 MiB of allocations. The default CUDA stream uses a 16 MiB window for new pool buffers.

An integer `//` or `%` raises `ZeroDivisionError` on a zero divisor and `OverflowError` on the lowest value over -1.
A check the kernel's own statements rule out is not compiled: after `divisor = where(b[i] == 0, 1, b[i])`, `a[i] // divisor` cannot divide by zero, so that kernel has no failure path and launches as one that cannot fail.
The proof reads the assignments that run before the operation in the same pass of a loop, and a store or a reassignment between the guard and the operation keeps the check.
A check at the start of a kernel that reads only lengths and integer arguments, as `assert a.shape[1] == b.shape[0]` or an `if` around a `raise`, is made by the host before the launch: nothing has been stored when it fails, and it costs the device nothing.

A `@struct` of device tensors and numbers is an argument like a tensor: a call with the same struct object takes the launch kept from the last one, and another struct is encoded for its own tensors.
A `functools.partial` of a kernel that binds device tensors is kept the same way, by its kernel and the tensors and numbers it binds, so a partial written again at each call launches without a new plan.
On an NVIDIA device a launch passes every tensor pointer on a multiple of 16 bytes: memory krn allocates starts on one, and imported memory that does not is passed from the multiple below it, with the difference in its offset.
A tile store or a fold along a row therefore moves each run of 16 bytes in one access, 16 fp8 values, 8 halves or 4 f32 at a time, where it moved one element an access before.
On an Apple GPU the library calls take Apple's own libraries where they read krn's tensors in place: `la.matmul` is the MPS product (operands held transposed included), a bfloat16 product is an MPSGraph one, and `krn.ops.convolution.Conv`, `x.cumsum` and `x.cumprod` are MPSGraph operations over float32 and float16 tensors that are dense and start their buffer (the `apple` extra installs the binding); any other tensor runs krn's own kernels.

`Conv(stride=(2, 1, 3), groups=2)(x, w)` applies a grouped 3-D convolution. The same call accepts per-axis padding and dilation, and `transposed=True` selects transposed convolution. KRN’s strided kernel reads permuted inputs and filters directly for ranks one through three. A zero-sized output keeps its shape and device. If padding or a transposed filter gives an empty input a nonempty output, every output element is zero.

A device tensor reduces, scans and compares on the host: `x.sum()`, `x.mean()`, `x.max()` and `x.min()` fold every element in one declared reduction the compiler cuts into chunks; `x.cumsum(exclusive=, reverse=, where=)` and `x.cumprod()` scan a vector or the rows of a matrix; and `x < 0.5`, `x <= 0.5`, `x > 0.5` and `x >= 0.5` give a bool tensor, such as the mask of a `cumsum`.
On an NVIDIA device the running sum of a float32, float64 or 32 or 64 bit integer vector runs the device scan of CUDA-Python's parallel algorithms where that wheel is installed, and a convolution runs cuDNN's measured algorithm where its wheel is. `grid.sync()` in a kernel ends its launch: what follows it is the next launch.

`krn.la.normalize(x, axes, center=, scale=)` subtracts a center and divides by a scale along any run of axes, or along the two runs around one kept run, which covers layer, instance, group, RMS, batch, L1, L2 and Frobenius normalization.

## Execution tracing

`krn.trace()` collects what krn does on the host while a block runs: each selection, launch and replay.

```python
import krn

with krn.trace() as run:
    y = krn.nn.softmax(a @ b)

for event in run.events:
    print(event.kind, event.name, event.route, event.outcome, event.reason, event.site)
choice = run.decision("matmul")
print(choice.implementation, dict(choice.parameters))
```

An event ends when its call returns, so the events of a call come before the event of the call. `route` says which way
it took: the body that ran, or how a launch was kept (`held`, `pinned`, `encoded`). A route that cannot take a call is
an event whose `outcome` is `declined`, with the reason. `site` is the nearest line outside krn. `host_ns` is host
time, and a launch may still run when it ends, so call `device.sync()` to see its failure and never add nested times up.

`run.decision(operation)` is the only decision of an operation, and `run.decisions(operation)` lists every one.
`krn.trace(on_event=function)` calls `function` with each event as it ends, and a `breakpoint()` in it stops with the
caller's frames in reach:

```python
def stop(event):
    if event.outcome == "declined":
        breakpoint()


with krn.trace(on_event=stop):
    y = a @ b
```

A trace follows Python's context variables: a new thread needs a block of its own. Time a call without one.

Before a run, `kernel.explain(*args)` shows the grid, the threads and every decision of the compiler, with the planned
IL. Its `bodies`, `grids` and `shared_bytes` list the launches in order, and `workspace_bytes` counts the temporary
storage they share. `krn.debug.capture(kernel, *args)` gives the checked IR, `krn.debug.emit(ir, target)` the device
text, and `krn.debug.inspect_kernel` the artifacts of a build.

Kernels keep their Python declaration, so `inspect.signature`, `inspect.getsource` and `inspect.unwrap` work on one, on
a method and on a kernel with bracketed sizes. A `breakpoint()` inside a kernel stops on the device where the backend
has a debugger.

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

### Code a checker refuses

A kernel that krn must refuse is often one a linter or a type checker
refuses too: an undefined name in an annotation, a keyword a function does
not take, a dict pattern. Hold that code as text and import it with
`krn.debug.from_text`, so the capture reads it as it reads a file and the
checkers never see it.

```python
REFUSED = krn.debug.from_text(
    """
    from krn import empty_like, items, kernel
    from krn import types as T


    @kernel
    def summed_twice(x: T.vf32) -> T.vf32:
        out = empty_like(x)
        for i in items(x):
            out[i] = x[:].sum(over="warp")
        return out
    """,
    "refused_sum",
)
REFUSED.summed_twice(x)
```

The text is a whole module with its own imports and structs. It is written
as `<name>.py` in a folder that lasts as long as the process, and a refusal
names that file with the text's own line and column. The same text gives
the same module each time, and another text under a name already imported
is a `ValueError`. Omit the name and the module is named after the text's
digest.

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
with krn.configure(warn=limits):
    op(x, out, launch=krn.Items(x.shape[0]))
```

On a GPU, `op.explain(...).decisions` includes a `numeric casts` row when
conversions remain. Its value is the static count, and its reason groups
the conversions by source and destination type. Each operation counts once across launch phases, including unrolled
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
