# Kernel form

What a kernel's signature states, what the checkers say with no ignore left, and the proposal to take PyTorch tensors
directly. State of December 19, 2026. The roadmap's [Kernel form](../roadmap/compiler.md#kernel-form) owns the order of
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

## No ignores and no comments

Owner, December 19: "Remove all noqa or ignores from the krn codebase and check again. Let's try to remove all comments
in general and just leave TODO or FIXME".

- 137 inline directives left the code: `noqa`, `type: ignore`, `pyrefly: ignore`, `ty: ignore`, `fmt: skip` and
  `isort: split`.
- `pyproject.toml` went from 1,014 to 303 lines: about 50 pyrefly sub-configs, about 50 ty overrides, the ruff
  per-file ignores and the global rule ignores are gone.
- 1,442 comments left 506 Python files. `python -m krn._internals.comments --write src tests examples docs` removes
  them, and `tests/conftest.py` refuses to start a session while one is left. The syntax tree of every file was equal
  before and after.
- The stubs (`.pyi`) are read too: 15 comment lines and 2 `fmt: skip` left 8 stub files, their content moved into
  docstrings. NVIDIA's copyright and SPDX lines in the three nvmath stubs stay, as the license asks, in the module
  docstring.
- Two things read a comment and broke. Three packages kept their import order with `isort: split`, and the sorted
  order was an import cycle, so their order is restored by hand and ruff reports it. Two Metal debug tests found a
  line by a marker comment, and now find it by its statement.

## What the checkers say

| Checker | With every relaxation removed | Now |
| --- | --- | --- |
| ruff | 70 | 0 |
| pyrefly | 319 | 0 |
| ty | 326 | 0 |

The tree passed before only because the relaxations hid these findings. They reached zero on December 20, with no
ignore and no relaxation.

Fixed by cause: integer operators take an integer of another width; `Ordered` comparisons take an ordered
value or a float; the block and warp votes return `bool`; a tensor store takes any scalar or tile; cooperative-group
operators are constrained to ordered types; kernels passed as arguments state their result; runs of registers are
`list[E]` and fixed runs are tuples; `PackedRows.locate` is abstract; `Tile.scaled` and `@` take any pair of float
tiles, the compiler refusing what a target lacks; a tile has `abs`; a fraction orders as every `Ordered` does; a
tile's `mma` takes an operand of another element type.

### How each cause was closed

| Cause | What closed it |
| --- | --- |
| A test or example written wrong on purpose, to show a refusal (an undefined name, a missing argument, a dict pattern, an element type the operation does not take) | The refused code is held as text and imported with `krn.debug.from_text(source, name)`, so the capture reads it as it reads a file and the checkers never see it. A test names the module `refused_<test stem>`. Each text is a whole module with its own imports and structs. New public entry, awaiting the owner's yes. |
| A wrong argument passed on the host on purpose | Examples 813 and 825 pass the arguments apart from the call (`_refused(krn.tensor, TypeError, object(), device=device)`), since an example imports no test helper. |
| An optional tensor passed as `Matrix \| int` with a flag beside it | [Optional operands](#optional-operands). |
| A `range` counter or a shape extent is `int` to a checker and `i64` in a kernel | Parameters that take either are a type parameter beside `int` (`I \| int` with `I: Integer`), or a concrete `i64 \| int` where only that width is meant. |
| A Python float where an `f32` is declared (`return 0.0`, `Gain(factor=3.0)`) | The constructor: `T.f32(0.0)`. This is an explicit conversion the compiler could read, against the rule that krn infers casts, so the short form still wants a checker-clean spelling. Owner's choice. |
| Floats of two formats in one expression | `FloatingPoint` operators take a float of another format and return `FloatingPoint`; the compiler names the format (CONTRIBUTING rule 53). |
| A function written once for a scalar and a tile | Union overloads on `min`, `max` and the binary operation form: `X \| Tile[X]`. |
| An integer `@` product | The stub returns `Tile[i32, L[2]]`, which is what the compiler builds. |
| Branches the compiler resolves at specialization | Rewritten so each arm types alone (`type(x)(…)`, a slice written on the entry value). |

Explicit conversions written for the checkers, each one a place where the compiler already knew the type:
`u64(b[index])` in `lang/nv/panels.py`; `T.u1(keep[…])` and `acc(1)` in `ops/tensor_scan.py`;
`type(x)(…)` in `hashlib/bytewise.py`; `T.i32(v.shape[1])`; and `T.f32(…)` for a literal in examples 131, 142, 199,
668 and 670.

### What a checker cannot read

- A kernel that returns a comprehension (`return [f(v) for v in x]`, CONTRIBUTING decision 7) declares a vector and
  returns what Python types as a list. No annotation serves both: `-> list[T.f32]` is refused by the capture, and it
  would type the launch as a list on the host. Example 175 holds its kernels as text until this is decided. The
  choices are to keep the form as it is, to prefer `x.map(f)`, which types, or to admit `-> list[E]` and type the
  launch apart from the call inside a kernel.
- `row.sum()` of a vector is a scalar in a kernel and a rank-0 tensor on the host, and the stub states the host's.
  A helper that returns it writes `row[:].sum()`, the tile's sum, which is a scalar to both.
- `tile.to_(dtype)` keeps the tile's own dtype, and the stub says so. A kernel whose signature names that dtype is
  refused when it writes the conversion ("this conversion changes nothing"), and a generic one cannot pass `T.f32`
  where the stub wants `type[F]`. The test of it is generic and names the operand's own type:
  `def tile_to_own_dtype[F: T.fp](x: Matrix[F], out: Matrix[F])` with `x[rows, cols].to_(x.dtype)`.
- A `Kernel` call has one type for the launch from the host and the call inside a kernel.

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
- `math.nextafter` of f64 operands is refused on the AMD targets, which have native f64, with "nextafter takes f32 or
  f64 operands: convert the operand to f32", a remedy that contradicts its own first half. The Intel Battlemage target
  lowers the float64 directed operations (`add_rd` and the rest), which the test of them did not expect until
  December 20.

## What the typed signatures broke, and the check that found it

The integration suite passed with these in the tree. The leaderboard run once in its check-only mode
(`--bench-disable`, every problem at `size_100`) failed 47 cells on the Mac, by four causes, all closed December 19:

| Cause | Cells | Fix |
| --- | --- | --- |
| `Tensor` gained a third type parameter (`Storage`), and the rank reader of `.on` bodies took an annotation of exactly two, so a rank-3 body matched a matrix (`normalize_rows`) | 16 | The reader takes two or more (`_internals/operation.py`). |
| A Python literal beside typed numbers adopts their type; the rule knew a bare `int` parameter, not `p: int \| float`, so `partial(power, p=2)` arrived as an f32 | the same 16 | A union of Python number types keeps the literal (`Builder.stays_python`). |
| `_erfc_far(z: f32, ...)` also takes a tile on Apple | 6 | `f32 \| Tile[f32]`. |
| `crc` and `xxh_bytes` typed their byte range `u32` or as the polynomial's type, and a loop counter is `i64` | 4 | The range has its own parameter, `I: Integer`. |
| `la.spmm` refuses bf16 on the CPU place by name, and the leaderboard version let the refusal through (standing, not from the signatures) | 15 | The version records the named refusal. |

A callback's result is written `Kernel[..., Tile[A] | A]` where it may be a scalar (`origin`, `total`).

With the fixes the Mac's check passes: 1,486 cells passed, 2,018 were skipped by a named refusal and none failed, in
42 minutes. On the two NVIDIA cards the same check, GPU place, left one failing cell each, known since board 9 (L1_058 in
bfloat16 at batch 100): 801 passed on the RTX 5080 and 783 on the RTX 4090. Run this check after a change to typed
signatures, the capture or the dispatch.

## Device checks of December 20

Every device that answered ran the integration suite and the leaderboard check (`--bench-disable`, `size_100`, krn's
rows) on the code with all four checkers at zero. gold and purple ran other people's jobs and were left alone;
crimson, silo and thor did not answer; Miyabi was not used.

| Device | Integration suite | Leaderboard check, first round |
| --- | --- | --- |
| M4 Pro (GPU and CPU) | 3,716 passed, 4 failed (15 before this round) | 1,485 passed, 1 failed once and passed in 5 later runs |
| RTX 5080 (odin) | 3,870 passed, 2 failed (11 before) | 801 passed, 1 failed |
| RTX 4090 (odin) | 3,624 passed, 11 failed (20 before) | 783 passed, 1 failed |
| RTX 3090 (loki) | in the host's suite below | 792 passed, 1 failed |
| Radeon R9700 (loki) | in the host's suite below | 657 passed, 189 failed |
| Arc Pro B70, Battlemage (loki) | in the host's suite below | 596 passed, 225 failed |

Those counts are the first round's. Three causes were behind every failing cell, and each is closed
(`docs/leaderboard-bugs.md`, the section of December 20):

- A session with no `--bench-seed` draws its inputs anew, and krn's own convolution kernel was at the edge of the
  folder's float32 tolerance: L1_058 at batch 100 needed an `atol` of 7.4e-5 to 9.5e-5 against 1e-4 on the Radeon,
  the Battlemage and the CPU places, so the cell failed by the draw. A chain of products (`acc += a @ b` in a loop)
  now sums each product from zero and adds it to the accumulator, which needs 1.3e-5 to 1.9e-5 at the same time.
- The NVIDIA cards' cell is L1_058 in bfloat16 at batch 100, known since board 9: cuDNN sums a half type's products
  below float32. The folder states a bfloat16 `atol` of 0.00078125, float32's widened as bfloat16's `rtol` is.
- The Radeon's and the Battlemage's cells were refusals by name. `tests/bench/leaderboard.toml` lists them under
  `[refused]` by a phrase of the message, and such a cell's row is `unsupported` with krn's reason. A refusal no
  phrase names still fails its cell. The rows are debts, not support.

The second round ran the whole check on the final tree with one named seed (`--bench-seed=20261220`):

| Device | Passed | Skipped | Failed |
| --- | --- | --- | --- |
| M4 Pro (GPU and CPU) | 1,486 | 2,018 | 0 |
| RTX 5080 (odin) | 802 | 950 | 0 |
| RTX 4090 (odin) | 784 | 968 | 0 |
| RTX 3090 (loki) | 793 | 959 | 0 |
| Radeon R9700 (loki) | 657 | 1,095 | 0 |
| Arc Pro B70, Battlemage (loki) | 596 | 1,156 | 0 |

Closed on December 22: kernels that raise run on the R9700, and the Battlemage builds a checked 8-bit product
([structure](../roadmap/structure.md#every-vendor-on-its-card)). The tables below are the first round's.

The refusals the first round counted as failures, now `unsupported` rows:

| Device | Cause | Cells |
| --- | --- | --- |
| Radeon R9700 | A math function with no portable form has no native row (`log`, `sin`, `tan`, `sinh`, `tanh`, `erf`, `acos` and the functions built on them) | 114 |
| Radeon R9700 | "a kernel that can raise is not available on gfx1201" | 42 |
| Radeon R9700 | No product body takes bf16 operands (`NoCandidate`) | 29 |
| Radeon R9700 | "the hip backend records no graph yet" | 4 |
| Battlemage | "a bf16 value ... is not available on xe2_hpg" | 207 |
| Battlemage | No product body takes bf16 operands (`NoCandidate`) | 15 |
| Battlemage | "the level_zero backend records no graph yet" | 3 |

What still fails in the suites:

- M4 Pro: nothing since December 22. The four `test_guard_observation.py::test_matmul_guard` cases (97 and 128
  columns) expected the row panel (`spmm_group`) where the planner takes `spmm_checked_tiles`. They now pass a
  strided right operand, which still takes the row panel.
- Both NVIDIA cards:
  `test_framework_memory_torch.py::test_krn_asarray_views_a_torch_cpu_tensor_through_dlpack_and_records_the_route`.
- RTX 4090 only: nine cases of the CuTe route (`test_route_differential.py`, `test_tile_backends_a1.py`).

Tests brought back in line with the code this round, each a standing failure on every device:

| Test | What was stale |
| --- | --- |
| `test_leaderboard_resume.py::test_collecting_the_leaderboard_contains_only_the_configured_cells` | The expected labels lacked the board's fourth axis: a problem with `sparse_input` has one cell a sparsity mode, named after the place. |
| `test_board_devices.py::test_four_small_fp32_programs` | It passed `pack_mx` and `integer_gram` their signatures of before `tail_four` and `planes`. |
| `test_directed_sum.py`, the float64 directed operations | It expected only NVIDIA and the CPU to lower them; Battlemage has float64 in hardware and lowers them too. |
| `test_record_replay.py`, the plan's JSON | `Explanation.to_json()` wrote the grids as launch parameters and left out `shared_bytes`; it follows `asdict` again, as the guide says. |
| `test_record_replay.py`, the kept receipts | The six receipts of December 14 held launch keys of before later compiler work. Rewritten with `--write-receipts`; keys are equal across processes and the outputs' digests did not change. |

loki's suite ran on its four devices at once (RTX 3090, Radeon R9700, Battlemage, CPU) and was cut at its bound at 98%:
2,946 passed and 875 failed. A test stops at its first failing device, so the counts by device are lower bounds. Nine
of the files with the most failures were run again with one line a failure (341 failures): none on the RTX 3090 or the
CPU, 240 on the Radeon and 101 on the Battlemage, by these causes.

| Device | Cause | Failures |
| --- | --- | --- |
| Radeon R9700 | A math function with no portable form has no native row: `exp2`, `log2`, `log1p`, `asinh`, `acos`, `erf`, `erfc`, `pow` and the functions built on them (`gelu`, `softplus`) | 169 |
| Radeon R9700 | "a kernel that can raise is not available on gfx1201": the shared printer's report of a failed lane is not written for HIP | 71 |
| Battlemage | "a bf16 value ... is not available on xe2_hpg": LLVM's SPIR-V backend has no bfloat type | 40 |
| Battlemage | The driver refuses the SPIR-V LLVM wrote for a checked product (`__spirv_SMulExtended`'s return type) | 36 |
| Battlemage | LLVM's SPIR-V backend stops its process on the module | 17 |
| Battlemage | An integer below a byte (`u3` to `u7`, `i3` to `i7`) gives a wrong value | 8 |

The Battlemage needed no setup: the `xe` driver, Level Zero 1.36 and the compute runtime were installed, and krn
lists the card as `xe2_hpg`.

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
