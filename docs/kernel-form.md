# Kernel form

What a kernel's signature states, how its source becomes the compiler's IR, and the proposal to take PyTorch tensors
directly. State of December 26, 2026. The roadmap's [Kernel form](../roadmap/compiler.md#kernel-form) owns the order of
work.

## Signatures

A kernel is a typed function. An untyped parameter or result is a `SignatureWarning` today and becomes a capture
error once the last three study kernels are typed.

| Form | Meaning |
| --- | --- |
| `x: Vector[T.fp]`, `n: T.Integer` | A number set: any member is accepted and the kernel is specialized on it. |
| `scale: Scale`, with `type Scale = Unit \| Rms` | A union of structs, declared in the same file, in krn or in an imported file. |
| `product: Kernel[..., tuple[f32, f32, f32, f32]]` | A kernel passed as an argument states its result. A bare `Kernel` returns nothing. |
| `sums: list[f32]` | A run of registers whose length the caller chooses. A fixed run is a `tuple[f32, f32]`. |
| `yield from self.slots(i, first, step)` | A generator hands its pairs on. It lowers to the loop it stands for. |
| `out[i] = value` | A store makes its value the element type the tensor holds. Writing `.to(out.dtype)` is a capture error. |
| `table: Vector[T.f32] \| None = None` | An optional operand. The call passes a tensor, a number, `None`, or leaves it out. |

### Optional operands

Built December 19. An operand that a call may leave out is annotated `X | None`, and the kernel reads it under
`if table is not None:`.

```python
@kernel
def scaled(x: Vector[T.f32], out: Vector[T.f32], table: Vector[T.f32] | None = None) -> None:
    for i in items(out):
        if table is not None:
            out[i] = x[i] * table[i]
        else:
            out[i] = x[i]
```

- Whether the operand is there is part of the specialization: `is None` and `is not None` fold at capture, the arm that
  reads the operand is not captured when it is absent, and an absent operand takes no slot of the compiled kernel.
- `and`, `or` and a conditional expression fold the same test, and a helper takes the `None` on as its own optional
  parameter.
- A launch with an absent operand is kept encoded and replayed as one with a number is: the `None` is held by its
  type, so a library call that passes it stays a held call.
- Refused by name, with the form that works: a read of an operand that is `None` in this call, `None` passed where the
  annotation has no `None` member, and `is` between two values.
- The library's own kernels use it for `c`,
  `cross`, `masks`, `stats`, `states` and `table`, which were `Matrix | int` with `0` passed for "none". Still
  `Tensor | f32 | i64 | int`: the attention family's `keep`, `bias` and `like`.

Measured on RTX 5080 (December 19): the tile products without their 16 `u32(...)` casts of grid indices, tile numbers
and extents gave the same PTX (3,750 instructions) and the same times. `[0.0, ...]` takes its type from the loop that
rebinds it.

## From source to IR

`compiler/capture.py` reads a kernel's source once for each set of argument types and builds its IR. The class that does
it, `Builder`, is a stack of layers in `compiler/builder/`. Each layer calls the ones below it, and names the few
methods it needs from above as abstract ones.

| Layer | What it answers |
| --- | --- |
| `scope` | What a statement may name and hold, and the refusal that shows its line |
| `composites` | Arithmetic of complex values and fractions |
| `operators` | Operators and conversions of numbers and tiles, with their checks |
| `names` | What a name, an attribute or a subscript reads |
| `sequences` | Tuples, ranges and comprehensions fixed at capture |
| `tiles` | How tiles are made, sliced, folded and multiplied |
| `operations` | Calls of krn's functions, by the target's row for the operands |
| `instructions` | Calls of an instruction of a warp, a block or a vendor, and atomic updates |
| `arguments` | How an argument binds to a parameter and types it |
| `inlining` | Helpers, partials and bodies written out where they are called |
| `calls` | Which kind of call a call is |
| `statements` | Assignments, stores, raises and returns |
| `loops` | Branches and loops |

Four analyses settle in which order the passes of a loop may run, each on what it can see:

- `whole/items.py` reads the source before any type is known. It makes a `range` loop whose passes store apart into a
  loop over `items`, and joins two such loops into one.
- `whole/updates.py` and `Statements.update_shared` read an update of the source, as `out[k[i]] += v`. Where its place
  does not tell the passes apart, the update becomes one step of the device. The trial below cannot replace this: it
  runs small lengths only, so it misses a place that comes round after many passes or is read from memory.
- `races.py` runs the loops over `items` of the IR on small lengths and refuses two passes that meet in one element.
- `_internals/il/passes/trips.py` works on the lowered kernel, where a `range` loop of one thread may take several trips
  at once.

A kernel handles no error: it raises new ones, and has no `try`, `match` or `del`. A returned array is
`out = empty(...)` or `empty_like(x)` at the top level, each element stored once in loops over its own axes, and
`return out` at the end. Every other array is an argument.

## Language gaps found

- `and` and `or` evaluate a pure right operand that holds a load, so `i > 0 and x[i - 1] > v` reads `x[-1]`. Python
  does not. A nested `if` or a ternary is lazy. This is why `la/sparse/rows.py` keeps a nested `if`.
- `la.softmax` of a NumPy array raises `AttributeError: 'str' object has no attribute '_empty'` in
  `la/lines/tile.py` instead of a refusal that names the remedy.
- The package's import order matters in three `__init__` files. Sorting them breaks `import krn`.
- Closed December 19: an optional operand could not be `None` (`x is None` raised `KeyError: <class 'ast.IsNot'>`), so
  operands were passed as `0` with a flag beside them. See [optional operands](#optional-operands).
- Closed December 19: a call with a krn scalar (`T.f32(2.0)`) or a NumPy scalar was never replayed (0 of 7 calls on
  the M4 Pro, 7 of 7 with a float), because three readers of a call's arguments disagreed. One reading now, `Hold`.
  See [the objects behind a launch](launch-objects.md).
- The alias `Idx` (`Integer | int`) is not read in a kernel annotation; `T.i64 | int` written inline is.
- A `range` counter and a shape extent are `int` to a checker and `i64` in a kernel, so a typed helper refuses them
  in the checker and takes them on the device.
- A parameter annotated with an abstract class beside a Python number (`Integer | int`) is refused with "base Ordered
  of Integer is not a @struct in this file", which names neither the cause nor the remedy. A type parameter
  (`I | int` with `I: Integer`) and a concrete type (`i64 | int`) are read.
- A local computed from an entry int and read inside a runtime `if` arm is a runtime value, so a slice on it is a plain
  `CaptureError` and the launch is not keyed by the int. The same slice written on the expression of the entry int,
  before the branch, is a constant. `hashlib.sha` writes it that way.
- A missing return annotation raises the `SignatureWarning` of an untyped signature, as a missing parameter annotation
  does.
- The Level Zero backend prepares no launch, so nothing is replayed on an Intel card: six calls of one kernel on the
  same device tensors are six launches on the Battlemage (`xe2_hpg`) and one launch and five replays on the RTX 3090,
  the Radeon R9700 and the CPU of the same host (December 20). `Staged.prepare` is written for CUDA, HIP, Metal and
  the CPU only. A check that counts replays on every device fails there.

## PyTorch tensors as arguments

Owner, December 19: "would it be better or simpler if we just support torch tensors directly and interop with PyTorch
for now? ... I think the point of krn for now is to easily complement torch directly in Python in a more flexible and
efficient way than triton or tlx could do."

Proposal, not built: a kernel takes and returns `torch.Tensor`, and krn stops growing its own array library.

```python
x = torch.arange(1 << 20, device="cuda", dtype=torch.float16)
out = torch.zeros_like(x)
scale(x, out)
```

What already works: `krn.asarray(x, dtype=...)` views a torch tensor without a copy through DLPack and
`__cuda_array_interface__` (`runtime/interop.py`), and `krn.ops.torch_ops` registers krn kernels as torch operators.

What it takes:

1. Accept by protocol, never by import. torch stays optional: krn imports no torch, so the CUDA 13.2 and 13.5 pins
   and the profiler's CUPTI pin keep their own environments.
2. Return what came in. A kernel given torch tensors gives torch tensors back, on the same device and stream.
3. Apple. torch 2.15 exports an MPS tensor through DLPack as a Metal buffer (measured on the M4 Pro, December 19), and
   krn refuses it today because DLPack cannot order torch's command queue against krn's. A CPU tensor that is
   page-aligned shares memory with Metal. The step to build is the adapter that synchronizes MPS and shares the
   buffer; until then an MPS tensor takes one copy each way.
4. Types torch lacks. `fp8`, `fp6`, `fp4`, NVFP4, MXFP4, packed `u1` and `f128` travel as `torch.uint8` storage, and
   the kernel's annotation gives the meaning: `codes: Vector[T.nv4]`.
5. Sparsity torch lacks. COO, CSR, CSC and BSR are read in place. ELL and N:M stay krn structs whose fields are
   torch tensors.
6. Delete what repeats torch: `krn.tensor`, `arange`, `zeros`, `ones`, `full_like` and host tensor methods, once
   the examples and the leaderboard rows are rewritten. Kernel-side `zeros` stays.

Measured on the RTX 5080 (torch 2.15.0+cu132, an `add` of 1,024 `f32`, 30 rounds of 2,000 calls ended by one
synchronization, December 19):

| Arguments | Median a call |
|---|---|
| krn tensors | 2,513 ns |
| torch tensors viewed once by `krn.asarray(x, dtype=T.f32)` | 2,515 ns, torch's memory shared, result correct |
| `torch.add(a, b, out=out)`, for scale | 1,979 ns |
| torch tensors passed as they are | refused: a launch adopts NumPy arrays only |
| `krn.asarray(x)` of a torch CUDA tensor, no `dtype=` | refused: the device importer does not read the dtype |

So the kind of tensor costs nothing once it is viewed, and the two refusals are the work: read the dtype from a device
array's DLPack capsule, and let a launch adopt any DLPack or CUDA array producer as it adopts a NumPy array, keeping
the view by the array's identity so a repeated launch pays for it once. krn's own launch is 27% above `torch.add` at
this size, which is launch overhead to cut whatever the tensor. Not yet measured: the cost of the adoption itself in
each call, and the M4 Pro.

### If torch is too much of an issue

Owner, December 19: "do we have any alternative ... Jax or something else? Maybe we need to make things ourselves then
in the end and that can involve reinventing or even forking part of torch or jax."

Proposal, not built: krn binds to the interchange standard, not to one framework, and forks nothing.

| Candidate | Narrow floats | ELL, N:M | Apple GPU | Writes into `out` | Verdict |
|---|---|---|---|---|---|
| torch | no | no | MPS, own queue | yes | first host: the users are there |
| JAX | named (`float4_e2m1fn`, `float6_*`, `float8_*` in its dtype table) | no | none we can use | no, arrays are immutable | reads through DLPack, never the host |
| NumPy with `ml_dtypes` 0.7 | named, and registered with DLPack on NumPy 2.5 or newer | no | host memory only | yes | the host-side names of the narrow types |
| CuPy | no | no | no | yes | reads through the CUDA array interface |
| MLX | no | no | yes, lazy arrays | no | reads host copies |

What follows from the table:

- None of the three gaps is closed by changing framework. Narrow floats as compute types and ELL or N:M layouts
  exist nowhere else: they are what krn adds. They stay krn's types over plain storage.
- The narrow types already have standard names. DLPack carries type codes for `float8_e4m3fn`, `float8_e5m2`,
  `float8_e8m0fnu`, `float6_*` and `float4_e2m1fn`, and krn's importer reads them (`runtime/interop.py`). A producer
  that names them (NumPy with `ml_dtypes`, JAX) needs no annotation trick; torch passes `uint8` and the kernel's
  annotation gives the meaning.
- Apple is an ordering problem, not a missing buffer. torch exports an MPS tensor as a Metal buffer, and krn refuses it
  because DLPack has no way to order torch's command queue against krn's. The optional torch adapter can call
  `torch.mps.synchronize()` and then share the buffer without a copy. That is one function in `krn.ops.torch_ops`,
  to be measured on the M4 Pro.
- A fork of torch or JAX would give krn an array library, an autograd engine and a dispatcher to maintain, and krn's
  rule is to reuse torch's through optional adapters. What krn must own is small: device memory with a dtype and a
  shape, the storage structs, and the importers and exporters of DLPack and the CUDA array interface. It has these.

So the order is: torch tensors in and out as the first host, any DLPack producer accepted the same way, krn's own
tensor kept as the thin thing a kernel runs on, and krn's creation surface deleted where torch or NumPy already says
it.

### TorchAO and Torch-TensorRT

Owner, December 19: "What about torchao or
https://docs.pytorch.org/TensorRT/user_guide/shapes_precision/quantization.html?" Read from that page and TorchAO's
documentation on December 19; nothing here was run.

| | What it is | Narrow formats | What computes |
|---|---|---|---|
| Torch-TensorRT | A compiler of a whole model into a TensorRT engine. Quantizers (NVIDIA ModelOpt or TorchAO) put quantize and dequantize nodes in the graph and TensorRT fuses them into engine layers. | INT8 on any GPU, FP8 on Hopper or newer, NVFP4 through ModelOpt on Blackwell with TensorRT 10.8 or newer; INT4, NVFP4 and MXFP4 weights through TorchAO | TensorRT's own closed kernels. The page says TorchAO's INT4, NVFP4 and MXFP4 are stored packed and dequantized into a BF16 or FP16 product, not multiplied in the narrow format. |
| TorchAO | Quantization and sparsity for torch models, applied by `quantize_` with a config. | Tensor subclasses, not dtypes: `Float8Tensor`, `Int4Tensor`, `NVFP4Tensor` (packed E2M1, two values a byte, an E4M3 scale for each block of 16 and an `f32` scale for the tensor), `MXTensor` (packed E2M1, an E8M0 scale for each block of 32) | torch's kernels after dequantization. |

What follows:

- Torch-TensorRT is not a way to hand a tensor to a kernel. It takes a model and returns an engine, with no place for
  a user's kernel, so it answers a different question than krn does. It is a competitor row for whole-model
  inference, not a tensor host.
- TorchAO answers the narrow-float half of the torch gap. Its subclasses are the layouts krn already names (`NVFP4`,
  `MXFP4`, `fp8`), so the adapter reads the subclass's fields (packed codes, block scales, the tensor's scale) without
  a copy and binds them to the krn type. That replaces "pass `uint8` and let the annotation give the meaning" with a
  container torch users already produce. The field names and whether the layouts match byte for byte are to be
  checked against the installed TorchAO before anything is built.
- krn's part is what both leave out: the product in the narrow format on the matrix unit, where both dequantize
  first. Per the same page, native MXFP4 products need hardware newer than any card we own, so on the RTX 5080 and
  RTX 4090 krn refuses those too, by its rule for types a target can only emulate.
- Neither covers ELL or N:M. Not checked: torch's own semi-structured sparse tensor.

### A solution for each problem of adopting torch

Owner, December 19: "What is the solutions to the problems of adopting torch?" Proposals, none built.

| Problem | Solution | Size of the work |
|---|---|---|
| A launch refuses a torch tensor | The launch adopts any object with `__dlpack__` or `__cuda_array_interface__`, as it adopts a NumPy array, and keeps the view by the object's identity so a repeated launch pays once | The launch's argument path; measured to cost nothing once viewed |
| `krn.asarray(x)` needs `dtype=` for a device tensor | Read the dtype from the device capsule, as the host importer does | One importer |
| Narrow floats have no torch dtype | Three accepted spellings of one thing: a TorchAO subclass read by its fields, `uint8` storage with the kernel's annotation, or a NumPy array with an `ml_dtypes` name | One adapter a container |
| ELL and N:M have no torch layout | torch's CSR, COO, CSC and BSR are read in place; ELL and N:M stay krn structs whose fields are torch tensors, built by `krn.la` packers that take torch tensors | Packers already exist; they need the first row of this table |
| MPS shares no command queue with krn | The optional adapter calls `torch.mps.synchronize()`, then shares the Metal buffer DLPack already exports. Until measured, an MPS tensor takes one copy each way and says so | One function, then a measurement on the M4 Pro |
| torch must not become a core import | Every row above is by protocol. Only `krn.ops.torch_ops` imports torch, and the torch environment stays apart from the profiler's because their CUDA and CUPTI pins differ | None: it is how the tree is already laid out |
| Results come back as krn tensors | A kernel writes into the `out` it was given, which is the caller's torch tensor; a function that allocates returns the kind of its first tensor argument | Roadmap item 3 (`out` parameters) covers it |
| Autograd and `torch.compile` do not see a kernel | Register the kernel as a torch operator with a backward kernel through `krn.ops.torch_ops`, which exists; nothing new is designed | A kernel at a time |
| Stream and device order between torch and krn on CUDA | Launch on the stream the producer names in the CUDA array interface or DLPack call, which is torch's current stream | Inside the first row |
| krn's launch is 27% above `torch.add` at 1,024 elements | Not a torch problem: launch overhead to cut whatever the tensor | Lowering and performance, after the language work |

The one problem with no solution inside torch is the product in a narrow format, and that is the reason krn exists.
