# krn.py roadmap

krn is a research-friendly typed Python kernel language: make hardware experiments quick to write, compile, inspect
and revise while pursuing low-level performance. Pythonic APIs, fast first results and fast edit-to-result cycles are
core goals, measured alongside correctness and runtime speed. Build reusable scientific and neural kernels that
extend Torch, JAX and other engines; do not replace their model frameworks. Use owned hardware first.

This page holds what is true now: the goals, the state, one ordered list of the open work, what waits on the owner,
and the map of the milestones. Everything dated that it held before is in [history.md](history.md). The rules of the
project are the numbered list of [CONTRIBUTING.md](../CONTRIBUTING.md); this folder holds plans and state.

## Goals

1. **Direction** (owner, 2026-11-29). "The point here is going to be to write a bunch of kernels quickly and easily
   directly in python, run them on heterogeneous devices and be able to port it anywhere easily. Just like there is
   kotlin or flutter for multi app development, krn wants to be that tool." The goals do not change because a round
   is hard: a regression during development is expected, and the leaderboard is what catches it.
2. **The aim** (owner, 2026-11-16). A kernel written once runs within 1.3 times the best known implementation on
   the M4 Pro and on one card (#schedule-launch), through one IR in three checked stages (#ir-levels), so that a new
   vendor is one folder (#vendor-kit). Simplicity and a low token count are part of it: the compiler's modules
   shrink, and a krn kernel stays the shortest in tokens. Performance comes first and tokens second. On the
   leaderboard (owner, 2026-12-05): 777 mode, seven input sizes, seven devices and seven types, with krn the fastest
   in 80% of the cells or more (owner, 2026-12-09, raised from 70%: "My goal is krn be fastest in 80% of the examples
   for the 777 leaderboard"; torch first, since it leads every board), every size counted, and cuBLAS as the
   reference of an NVIDIA matrix product
   ([#board-aim](05-profiling/board-campaigns.md#board-aim)). SIMT first (owner, 2026-12-08, asked as "I am
   wondering if we should make krn a simt only library" and settled as "ok, we can follow your recommendation"):
   the share counts the SIMT places (the GPUs), and a CPU place is the reference device, kept compiling and correct
   for the integration tests, replay and `breakpoint()`, with its rows still written and read apart, and no longer
   tuned: no vendor BLAS route, no repeat-launch path and no calibration of its fan-out. A change that speeds one
   device must not slow another (owner, 2026-12-09: "We can focus on the GPU kernels and we should use
   specialization or think of new techniques to avoid regressions or slowdowns in other systems"): where a route
   wins on one device and loses on another, it becomes a specialization (`.on` a condition) or a better general
   form, measured on each device it reaches, never a trade. The first case is `causal-products.diff`, whose first
   form took the M4 Pro's causal prefill from 2.96 to 4.42 s and whose triangle passes took it to 2.46 s.
3. **`krn.math` as a measured surface** (owner, 2026-11-16 to 2026-11-18). Every function takes every number type
   it has a form for, each cell of function, type and device is measured against an exact reference, and a call with
   no form is a compile error that names the conversion to write (#number-tower, #math-surface; the owner's rules
   are in [math-surface.md](01-language/math-surface.md#math-rules-2026-11-18)).
4. **The standing priorities** (owner, 2026-11-12, in order): every example works on every owned device and is
   double-checked; the leaderboard and its tables; the test-runner system; the type-system migration; Python 3.15 in
   January 2027. The 6 foundation kernels of M20 are the workload that drives the performance work.
5. **Release last** (M21). No changelog before 0.1, and no push or release without the owner's word.

## Current evidence, 2026-12-04

Whole Hopper passed all 191 cases in their original dtype at extent 10 or the case's declared fixed size. Grace passed 151 at that checkpoint, has 35 convolution cases awaiting current results there, and lacks the GPU instructions for five cases. Its 33 compact convolution checks passed. The full attention grid has 152 of 280 eligible cells verified on M4 Pro and 196 of 560 on GH200 across its placements. [Original-dtype audit](../evidence/bench/leaderboard/resident-projection/native-cases-current.log) · [Per-case leaderboard](../evidence/bench/leaderboard/operations/attention.md)

## December 10 to 12 {#plan-1210}

The owner, 2026-12-09: Miyabi is back; December 10 is a day of parallel agents or a workflow that spends a week's
credits, before the weekly reset on Friday at 7 a.m.; on Friday the Mac Studio M5 Ultra (96 GB) arrives, and a new
machine with an RTX 3090, an Intel Arc Pro B70 and AMD's 32 GB AI card is being set up. The candidates named:
"the strings part, or maybe just improving the leaderboard overall, whatever we can parallelize the most, and maybe
even starting to implement the linear algebra algorithms from FP4 all the way to the top", on Thor, the RTX 5080 and
gold, "because they can use FP4".

The state it starts from: board share 20 to 26% on the GPUs against the 80% aim, losses mostly the host path
([#board-torch](05-profiling/board-campaigns.md#board-torch)); 130 staged diffs in `tests/hardware/stack.txt` and
1,669 changed files in the tree since the last commit (`7e346a2`, November 30); the A/B gate built and its causes
found ([#anatomy-ab](05-profiling/anatomy.md#anatomy-ab)). Block-scaled formats are four of the board's seven types,
and no card has a native krn row for them yet.

**Before the day.** (a) The base: the tree and the stack land as commits, local and unpushed, so each lane branches
from one commit and its diff merges back by git; this waits for the owner's word. (b) The gate reads clocks: done
on December 9, each probe records its GPU clock and the verdict leaves out a process under 90% of its cell's top
clock, after an unrecorded warm round ([#anatomy-ab](05-profiling/anatomy.md#anatomy-ab)); a General's contest
timing its bodies in turn is staged as `contest-in-turn.diff`, for the gate. (c) `jetson_clocks` on Thor (owner, root).

**The lanes** (owner, 2026-12-10: "breakdown the problems more but work on less things. Be realistic"): a fair board
(kbench checks every timed call, a session seed, the share of speed of light from `krn.hw`), the call, NVFP4 GEMV on
the RTX 5080, and batched Cholesky. Each lane's pieces, what GPU MODE runs and how it was gamed, and how the lanes share
files, devices and the merge trains are in [lanes-1210.md](lanes-1210.md).

## The order from here

The leaderboard drives the work on the existing CPU, Metal and CUDA paths. The first implementation priority follows the owner's request to “focus first on neural engine.” Coverage runs can proceed alongside it.

1. **Measure when the M4 GPU and Neural Engine should share a projection.** Warm causal prefill at 1,024 tokens and hidden width 2,048 was 1.42× as fast as GPU-only MLX (95% interval 1.17–1.64). The faster route changed between processes when request lengths alternated. Hold head width at 128. Compare KRN GPU-only, KRN GPU plus Neural Engine, and MLX on the same changing requests. Vary token count and hidden width independently around the measured cutoffs. Measure first use, weight changes, retained memory and the number of calls needed to repay preparation. Use fresh processes and the FP64 oracle. Change dispatch only for shapes with a repeatable end-to-end gain. [M4 placement and reuse measurements](13-attention-decoding/attention.md)
2. **Close the gaps in the same pytest leaderboard.** Start with the 35 Grace cases at their declared sizes. Collect the Miyabi shards and check their source revisions before retrying missing cells. On M4, replay eligible failures one folder per `mb run pytest` invocation. Expand the size and dtype sweeps as cells pass, keeping sub-byte arithmetic restricted to hardware with native support. Record what happened for each format, size and target, including hardware exclusions, allocation limits and timeouts after a correct output. For Mainboard, reproduce the interactive PBS command that returned zero without running its workload. Check that an interrupted run can resume and that its final results appear once under the right device. [Campaign and pytest commands](05-profiling/board-campaigns.md#leaderboard-cases) · [Mainboard issue](../../../packages/mainboard/ISSUES.md)
3. **Optimize Hopper prefill first, then decoding.** On a `2g.24gb` slice at 1,024 keys and head width 64, KRN took 1.69 ms for prefill against 24.2 µs for PyTorch SDPA. Four output tiles recompute the same scores. Try sharing them across more value columns and measure registers, spills and kernel time, including a partial tile. For decoding, compare the existing per-head and per-channel merges against FA2's 19.3 µs end-to-end. Confirm each change on whole Hopper and a named MIG profile, with independent screening and confirmation runs. Native BF16 FA2 and FA3 still need to pass the common accuracy check before ranking. [Timings, traces and candidate schedules](13-attention-decoding/attention.md)
4. **Make embedding lookup the first larger-than-HBM placement comparison.** Example 725 already checked staged lookups on a table larger than a MIG slice's HBM. Validate direct coherent reads on that allocation, then compare staging, direct reads and a bounded cache of frequent rows on identical uniform and skewed requests. Record lookup accuracy, latency, throughput, bytes staged and peak HBM. Use the result to decide whether to try an offloaded KV cache. [Superchip capabilities and example 725](02-runtime/superchip.md#superchip-larger)
5. **Use the next workloads to guide the language and tools.** Add jagged prefill with empty sequences and uneven tails. Use the TLX study to test whether KRN can express a measured Hopper schedule with clear data ownership. For debugging, extend the demonstrated CUDA-GDB breakpoint with a CPU JIT source stop in LLDB, then test accelerator plug-in support. For RNG and tensor construction, take one indexed bounded-integer draw from host allocation to a strided or cooperative kernel output and check identical samples across partitions. [Jagged attention](13-attention-decoding/attention.md) · [TLX study](07-async/device-pipelines.md) · [Debugger](05-profiling/debugging.md) · [Distributions and tensors](04-primitives/random-distributions.md)

## Supporting work

The numbers below identify work items referenced elsewhere in the roadmap. The active sequence is above. The owner's earlier requests remain in the task register. Items 13 and 16 below cover file cleanup and hash reuse. [Owner’s tasks](owner-tasks.md) · [December 1 and 2 campaign history](history.md#december-1-and-2-reports-archived-on-2026-12-04)

1. **Read the pipeline before changing it** ([pipeline-debugging.md](03-compiler/pipeline-debugging.md), steps 2
   to 5): raise on a verifier problem after each pass; remarks with names in place of free text; bisect by pass; one
   place for a lowering decision (done for staging on 2026-11-30, the placement of tiles is next).
2. **The NVIDIA product against cuBLAS** (owner, 2026-11-30: cuBLAS and nvmath are the oracle of a matrix product and
   a matrix-vector product, matching them is enough, Triton and torch only compare tokens;
   [board-campaigns.md](05-profiling/board-campaigns.md#board-product-oracle)). Built (merges `98e8f6c`, `5069c28`): the
   native fp8, fp6 and fp4 instructions, block-scaled MXFP8, the block-scaled instruction for unscaled fp8 (twice the
   rate), the transposing copy, the converting fragment store, mixed narrow pairs. Next, in measured order
   ([product-schedules.md](05-profiling/product-schedules.md#product-next), features-behind items 43 to 55):
   a. stage barriers of their own, mbarriers a slot (12% of fp8 on the RTX 5080);
   b. 32-bit index arithmetic keyed by the size class (2 to 8% of fp8);
   c. tensor-map copies feeding `mma.sync` on sm_120 (cuBLASLt's fp8 kernel: 362 us, 38 M instructions, against krn's
      674 us, 154 M);
   d. the packed NVFP4 and MXFP4 forms with a tile of packed bytes (970 TFLOPS raw). Owner, 2026-12-09: "rtx 5080
      and gold need mx/nv4/6 support with standard tensor core path". The board refused every sub-byte cell on every
      card, since no folder declared a native kernel and krn's versions decoded the operands to bfloat16. First step,
      `tests/hardware/consumer-mx.diff` (not yet in stack.txt): on sm_120a and sm_121a the matmul folders unpack the
      MX codes one to a byte and run the existing `kind::mxf8f6f4` scaled tile product, mxfp6 joins the formats those
      targets scale, and `L1_001` and `L1_matmul` (all but the scalar, diagonal and symmetric problems) declare mxfp4,
      mxfp6 and mxfp8 native there. It passes lint and the Mac's decode route; its check
      (`checks-1209-consumer-mx.toml`) waits for pedro-cvlab's driver and gold's paused queue. Next, NVFP4 itself:
      `kind::mxf4nvf4` with `scale_vec::4X` (four e4m3 scales a register, 64 of k, packed codes) and the tensor factor
      in the epilogue, the same form with `scale_vec::2X` for MXFP4 at twice the rate, and the unpack folded into the
      staging so the packed bytes are what moves;
   e. 6- and 4-bit pairs converted to e4m3 as staged, to take the doubled rate;
   f. the board's report: BEST (`packages/kbench/src/kbench/report/best.py`, 2026-11-30, in the monorepo and not
      committed) now opens with "The aim", each device's cells at the largest size class won by krn against 70%, takes
      the `nvmath` row alone as the other side where a cell has one, and counts matching it as a win; its refusal of
      "two rows of one session" no longer fires on a session that runs two languages. `L1_matmul` has an `nvmath`
      version since `56a4bba`. The Linux CUDA bench environment now declares and locks `nvmath-python[cu13]` 1.0.1.
      Collect the matched cuBLAS and krn rows on a whole GPU across independent processes for BEST.
3. **Hopper, sm_90a** ([hopper.md](15-backends-bindings/hopper.md); owner, 2026-11-30: "start integrating hopper sm90
   tools into krn"): the warpgroup product (`wgmma`), tensor-map copies (shared with 2c), stage mbarriers (shared with
   2a), warp specialization with `setmaxnreg`, cluster multicast, the `stmatrix` epilogue. On a GH200 krn's float16
   product at 4096 cubed is 1,793 us against cuBLAS's 341.
4. **The leaderboard on Miyabi-G.** Whole Hopper, Grace and each MIG profile have distinct results within the GH200 system. Track outstanding runs and fixes in the [campaign roadmap](05-profiling/board-campaigns.md) and the [bug register](../docs/leaderboard-bugs.md).
5. **The scheduling features**, in the order of [features-behind.md](05-profiling/features-behind.md): the strided tile read and the
   convolution as an implicit product (8 convolution cells on the cards); several reductions of a row in one pass
   (the layer norm, the cross entropy); loops of more than one product in the ring.
   **Apple's devices as general tools** (owner, 2026-11-30): the Neural Engine, MPS and MPSGraph routes become bodies
   of `General` functions, "built flexibly into the framework so end users can use the neural engine and mps tools
   easily"; "a general graph tool and maybe a system to call tensor cores, neural engine and such generally"; the
   private APIs are allowed ("ok to call the private apis, lets just create a simple and clear interface for it"); and
   a prepared product, a plan held for one shape and its tensors and called like a kernel, which removes the host
   call that loses 512 cubed ([apple-study.md](15-backends-bindings/apple-study.md)). Built (merge `347c08a`): the
   three routes as `General` bodies and public functions under `krn.lang.apple`, the private engine calls behind
   `krn.lang.apple.npu`, `lib/graph.py` (MPSGraph, the Neural Engine, krn kernels), matrix engines named by
   `explain()`, and `lib.plan_matmul`. On the M4 Pro krn wins 10 of 27 floating product cells (float16 8 of 9, by the
   Neural Engine and a split with MPS: 13.2 TFLOP/s at 4096 cubed against MLX's 6.1), ties 14 where it calls the
   vendor's own kernel, and loses 512 cubed in every type. Left: the 13 to 19% between krn's written kernel and MLX's
   from 1024 cubed (a native-code capture of MLX's kernel), the engine as a convolution body with constant weights,
   the graph lowerings on the cards, energy, and the M5 route
   ([product-schedules.md](05-profiling/product-schedules.md#apple-matmul-table)).
6. **The forms that wait for the IL** (21 planned examples stop on them, and the leaderboard versions removed on
   2026-11-28): `tile.reshape`,
   `tile.pad` and block templates first; then exception regions, cache hints, an element packed below a byte, a
   collective under a run-time lane mask, a block-scope atomic, a constant in a tile, `print` in a kernel and a
   complex lane exchange. Each is a task of milestone 3.
7. **Delete the old printer** ([#old-printer](03-compiler/pipeline-debugging.md#old-printer)): count the builds
   that reach it over the tests and the examples, then delete what nothing reaches. The IL printer inherits from
   the old printers, which alone keeps about 146k tokens of `_internals/nvvm`, so the old printer's protocol goes with it. Leads of 2026-11-30: `Statements` of `_internals/nvvm` has no constructor call left
   but the CuTe subclass, and `plan_products` of `compiler/matrix.py` has no caller.
8. **The leaderboard.** Recheck affected cases after shared changes and feed independent replicates into BEST. Expand the next families (products 16
   folders, reductions and pooling 12, losses 7, scans 5; [family-batches.md](20-foundation-kernels/family-batches.md));
   the same types everywhere (block-scaled formats on vectors of whole blocks); `common.toml`; the history files
   the site reads ([leaderboard-pytest.md](05-profiling/leaderboard-pytest.md)).
9. **Record and replay, step 5**: the mode system (native, repeatable, portable) deleted
   ([reproducibility.md](05-profiling/reproducibility.md)).
10. **Forms a user writes that are refused** (the probe of 2026-11-29): `out[:] = x * 2.0`, `sum(x)` of a tensor,
   `for i, value in enumerate(x)`, a `tuple[int, int]` parameter, a strided or reversed host view, a bare `Matrix`
   annotation, module constants assigned by tuple unpacking, and `lib.matmul` of two fp8 matrices at the small size.
   Then krn's own code takes the inferred forms it already has (`items(x)`, a tile kernel's launch).
11. **The owner's tasks of 2026-11-28 still open** ([owner-tasks.md](owner-tasks.md) holds each in full;
   [token-levers.md](token-levers.md) where the tokens are): comments out of `examples` and `tests/examples`;
   `.on` with one container keyword; `krn.lib.norms` removed; fewer tokens by
   structure; the special functions merged into families; one suite out of `tests/bench`, `tests/integration` and `examples`.
12. **The release** (M21): `main` pushed without publishing once the owner names the next release's deliverable.
13. **Cleanup by measurement** {#cleanup} (owner, 2026-12-01: "refactor more parts into using our data classes base
    classes and struct decorators to save tokens and cleanup the codebase. We should also enforce items(x) instead of
    having to pass shape so many times. Probably mb rules can find more repeated patterns"). Worked beside items 2 to
    5, a folder at a time, each step behind `krn-fast` and the device suites.
    a. `items(x)`: done 2026-12-01 (1,239 loops; `python -m krn._internals.shortest [--write] PATH...` reports or
       rewrites, the conftest refuses). Left: the 30 loops over the rows of a matrix (`items(x.shape[0])` with `x` a
       `Matrix`), which need a form of their own; `items(len(x))` is the one the compiler already reads.
    b. krn's own decorators: 164 classes of `src` write an `__init__` that only stores (34 more `@dataclass`). The
       ones never reassigned after `__init__` become `@value`, `@node` or `Record`; the stateful ones (builders,
       lowerings, printers) stay classes. A scan of reassignments chooses which.
    c. Mainboard's rules over `src` (1,146 files, 2026-12-01): 29 methods repeated in sibling classes
       (ALL-DUPL0001, pull up), 25 copies of the same bit-mixing steps in `hashlib.py` (PY-CUDA0012; done
       2026-12-01: the xxHash primes named as the specification names them, `_avalanche32` shared, `murmur3_32`
       through `fmix32`, every hash bit-identical to the committed file on the CPU device), 49 one-line
       helpers used once (ALL-FUNC0002, inline), 110 module functions one class uses (ALL-FUNC0003, move in).
       PY-IMPO0002 (3,409, public modules importing `krn._internals`) contradicts rule 11 and is left; PY-DEAD0001's 37
       are not dead: each is a private function another module imports (`krn.math.core`'s one function a file, and
       `runtime/arguments.py`), so the rule reads one module where krn's design spans several.
    d. First conversions to krn's decorators (2026-12-01): the passes `ChunkPass`, `CollectivesPass`, `Legalize`,
       `_RowsLoop`, the printer's `Access` and `Types`, capture's `_Drive` and `_Check`, and the four reduction objects
       of `frontend/tile.py`. Kept as classes: those with a `cached_property` (a slotted class has no room for it),
       private attribute names or keyword-only arguments, a field of a function type (pyrefly reads it on an instance
       as a bound method: `OperationVal`, `ReturnGrammar`), and the 20 of the old printer, which is deleted (item 7).
    e. Pulled up (2026-12-01, ALL-DUPL0001): `backends/compiling.py`'s `Compiling[P]` holds the program table,
       `compile` and `lower_legal` that the CPU, Metal and CUDA backends each wrote (each now writes `_built` and
       `_lowered`); `TimedRecord` holds the `start_ns`, `end_ns` and `duration_ns` five trace records each wrote. Left
       on purpose: `Chain.leaves` and `Halving.leaves` (a base class for one line), and the 11 of the old printer's
       `Dialect`. Checked: the gate, the CPU backend launching on the M4 Pro, Metal compiling; the Metal and CUDA
       launches and the rewritten `items(x)` loops run on the devices with the suites after board 7.
    f. One krn version a problem (owner, 2026-12-01: "i dont think we should have multiple krn solutions for a single
       problem, lets try to rework that too"). Done the same day by board 7's measurements: the written kernel stays
       where it was faster (scans, cumsum, reductions, normalizations, the GELUs, attention); the library call
       became `_krn.py` where it was faster (softmax, log softmax, layer norm, and the products, where cuBLAS beat the
       written kernel 1.7 to 6 times on the cards; the Mac's small products pay the library's 86 us host path, logged
       below); S3 and M1_matmul_f64, which held only the library call, renamed. Batch normalization and the matmul
       folder's diagonal and scalar problems moved into the kept file. kbench dropped `krn_library` and
       `krn_autotune` (old records read as `krn` under `RENAMED`), in the harness and in `packages/kbench`. Left: a
       small `lib.matmul` costs 86 us of host time on the M4 Pro against 24 us for the written kernel (General's
       dispatch, the problem, the result's allocation), which a cached plan per signature would remove.
    g. Module docstrings (owner, 2026-11-28: no file docstrings), checked 2026-12-02: ten remain in `src`
       (`lib/engines.py`, `lib/graph.py`, `lib/graph_ir.py`, `_internals/shortest.py`, `_internals/il/passes/rows.py`,
       `lang/apple/{mps,npu,mpsgraph}.py`, `_internals/apple/{__init__,ane}.py`). Each holds a module's documentation,
       which moves into its main class or function's docstring. A first pass moved them all and was undone the same
       day: shifting the files' lines made the rules gate count each file's older findings as new (module member and
       class counts in `graph.py`, `ane.py` and `mpsgraph.py`, functions read only in their own file in the Apple
       modules), so each docstring moves with its file's own cleanup.
14. **The compiler's next abstractions** ([#ir-next](03-compiler/ir-levels.md#ir-next); owner, 2026-12-01: "How could
    we improve and organize the design of our compiler further so it is simpler to deal with these edge cases"): op
    traits in place of the kind lists each pass keeps, shared analyses, rewrite patterns, the roles of a tile op's axes
    with one distribute and one split transform, layouts as values, then the plan record (L1).
15. **Conversions and constants are the compiler's** {#inferred} (CONTRIBUTING rule 53; owner, 2026-12-01: "we
    should not be opening ourselves to mistakes when the compiler is the one that knows how to do it best"; "I thought
    we removed casting"; `Const` "can be kept in the IL, but I dont think we need it"). The 2026-11-27 rule ("too many
    manual castings") had stayed in a side copy and never reached CONTRIBUTING, and `Const[...]` was only made
    optional, so both are written now. Built 2026-12-01 in capture: (a) two integers of one signedness or two floats
    nested in each other join in the wider (`Arithmetic.STRICT._holder`), and an assignment, store or argument takes
    such a value without a conversion; (b) the right operand of an integer operation computes in the left's type, so
    `state + data[at] * PRIME` multiplies the byte as wide as `state` (`expected_width`); (c) a literal local widens
    until its type holds its literals (`state = 0xFFFFFFFF` that meets a byte is a u32); (d) a literal argument adopts
    the call's typed argument only when it fits (a 64-bit prime beside a u32 `stop` had been forced into u32); (e) a
    tensor passed to a scalar parameter is refused at that parameter. `krn.hashlib` is the first module written this
    way. Left: (f) the 58 `Const[...]` of 18 files in `src` (struct fields such as `Scan`, `MatmulTiling` and
    `TileShape`, and the compiler's own handling) leave the surface, the IL keeping constness; (g) the casts of `src`,
    the examples and the leaderboard removed by meaning, a narrowing or int and float conversion kept; (h) the
    expected type also flows from a variable's later use, a return annotation and a parameter, so `word = 0` that is
    returned as `U` needs no `kind(0)`; (i) the scalar stubs accept a narrower integer of one signedness
    (`u32.__xor__(u8)`), which the type checkers refuse today; (j) a literal argument of an unannotated parameter
    takes the type of the call's first typed numeric argument (`adopted_literals`, meant for `krn.math`'s bodies),
    so an i64 index beside it made a CRC polynomial i64; it should stay a Python constant until its use types it.
    The owner, 2026-12-01: "Do we need to keep Const, Scan, MatmulTiling?... I think we could remove several of these
    constructions from the user facing api and create general things in the IL or compiler". `Scan`
    (`lib/tensor_scan.py`) and `MatmulTiling` (`lib/lib_kernels.py`) are not exported. The owner, the same day: "the
    rfactor of the public api is more important, so do that first, clean up all that you can, looking for more things
    that can be omitted and reduce the number of tokens on krn examples". Done 2026-12-01: `krn.Const` is gone (the
    alias, the export and every use, 159 `Const[int]`, 14 `Const[bool]`, 8 `Const[float]`); an unannotated int
    parameter folds where a constant place reads it, as an annotated one already did, every bool argument is keyed by
    value (the plan cache keys it too), and a struct field folds when it is a bool, a mode (`Literal[0, 1, 2]`), a
    `type[F]` or an optional, and every field folds in a struct of settings only (numbers and number types, as
    `Norm`, `Rms`, the convolution windows and the tests' tilings are), by one rule in `frontend/records.py`
    (`folded`, `holds_settings`) that the compiler's `StructDef.folds` and the runtime's layout share; a runtime float
    field travels as f32 where the target has no f64; two scalar integer constants of a standard type fold, wrapped
    as the device wraps them (a shift by the width or more stays runtime), so `lanes * 4` of a literal that took its
    neighbour's u32 is a constant step; a choice of device function by an entry int keys it (`cg.times if
    product`), as `static_assert` does;
    `static_assert` keeps the entries it needs keyed; `TileShape`, a public class of tile sizes, is deleted with its
    test. The working examples lost their settings structs: 600, 610, 635, 645, 646, 647, 800 and 805 take tile sizes
    as keyword arguments, 110 and 500 too, 510 slices the whole image (`x[:, :]`), and 665 and 670 read the widths
    from the arrays' shapes. `Scan` stays an internal record of plain fields, and `MatmulTiling` became `matmul_epilogue`'s own int
    and bool parameters. The configuration bracket is gone (built 2026-12-01, awaiting the device suites): `kernel[Config(...)]`, the default struct a
    call left out, `run.config` and the generic `Kernel[P, R, S, Q]`; a struct is an ordinary argument, and ints in
    the brackets fill a kernel's int parameters that have defaults (`gemm[64, 64, 16](a, b)`). The settings structs
    that 14 integration tests and 4 planned examples still pass as a first argument go in the token sweep. Then the
    token sweep of the 208 working examples, counted 2026-12-01: 563 parameter
    annotations (`x: Vector[T.f32]`, `x: T.vf32`) that rule 7 makes optional, 394 `device=device` and 264
    `krn.tensor(...)` that rule 8's automatic copies make unnecessary where an example does not show residency, and 84
    explicit `launch=` geometries the output and the tile may infer; each removal is checked by the example's own run
    on the Mac and the cards, and a removal the compiler refuses is an inference gap to close, not a reason to keep it. The 2026-12-01 Mac suite (CPU and M4 Pro) passed after the rule-53 tests were rewritten, except
    erf on the M4 Pro: 2.28 ULP at 0.4743856 against the 2 ULP bound, the same before and after the change, from
    `fast.math.exp`, which the PrecisionWarning names.
16. **`krn.hashlib` from parts** (owner, 2026-12-01: "could we generalize some of the functions like we did with
    normalization and softmax so that we break it in parts"; "we can use specialize mode then to call the C++ headers
    where they are available and have our own solution where not, but we should try to make the general function
    like I said"). Done 2026-12-01: a package of `parts` (`rotl`, `prefix`, `load`, `mix`, `splitmix64`,
    `combine`), `murmur`, `xxh` (one four-lane stripe loop for XXH32 and XXH64, with the merge as a parameter) and
    `bytewise` (FNV-1a over any width, one reflected CRC over a register type and polynomial, which added CRC-32C and
    CRC-64/XZ), bit-identical to the old module on the CPU and checked against published vectors on the M4 Pro. Left:
    `@xxh32.on(NV)` and its siblings through CCCL's `cuda::hash<Key, hash_algorithm::...>` (`<cuda/functional>`,
    which implements MurmurHash3 and xxHash from the same parts), one line each in `header_link.py`, kept only where
    the H1 folder measures it faster; the krn environment carries no CCCL headers yet; Apple and the CPU have no
    such header and keep the general body. The owner, 2026-12-01: "Could we generalize these different hashes further
    to be able to optimize them further and compare against the C++ headers even? Could we make something that
    performs better that that and put these hashing functions as some problem in the leaderboard with versions in
    other languages and libs". Built the same day: the leaderboard family `tests/bench/H2_hash` (MurmurHash3 and
    XXH32 of 2^28 random u32 keys, XXH64 of 2^27 u64 keys, XXH64 of 2^24 rows of 61 bytes, CRC-32 of 2^18 blocks of
    4 KiB), with a Python reference checked against the `xxhash` package and zlib, and versions in krn, NumPy, torch,
    CuPy, MLX and Triton, every one passing at small on the M4 Pro or the RTX 5080. kbench gained the `bits`
    distribution. The array libraries compute the CRC as the XOR of each byte's contribution gathered from a
    table of positions, since the CRC is affine over GF(2). The rewritten hashlib times as the old on the M4 Pro
    (586 against 591 us for 2^24 MurmurHash3 keys, near the memory's bandwidth; XXH64 of spans 8% faster). First
    measurement, one session on the RTX 5080 at mid (2026-12-01, `evidence/bench/h2-hash/silo-mid` in the lake), a
    direction and not a result until a BEST campaign confirms it (rule 54): krn had the lowest median on all five
    problems with the general parts: CRC-32 of 32768 blocks 773 us (Triton's byte table 2729, CuPy 7427,
    torch 8750), XXH64 of 2^21 rows 207 us (Triton 394), the three key hashes 334 to 335 us (Triton 339 to 340, CuPy
    and torch 5 to 19 ms); NumPy overran the 3 s bound. The key hashes move 268 MB in 335 us, about 800 GB/s or 83% of
    the card's bandwidth, so a header variant has at most that last 15% to win on keys. Next: kb on both cards and
    the M4 Pro, and the CCCL variants measured against these rows. Cryptographic digests (owner, 2026-12-01: "we
    also need to have support for more hashes like sha, md5 and so on"), built the same day: `merkle` holds the
    Merkle-Damgard padding and block loop (`merkle_damgard(message, state, compress, big)`), and each family is one
    general function (owner, 2026-12-01: "We should implement a general sha version and the same for other hashes"):
    `sha(data, start, stop, bits)` is SHA-1 at 160 and SHA-2 at 224, 256, 384 and 512 (`sha2_block` picks SHA-256's
    or SHA-512's rounds by the word width), `md5(data, start, stop)`, `crc(data, start, stop, polynomial)` over the
    named `IEEE`, `CASTAGNOLI` and `XZ`, and `xxh`, `xxh_bytes`, `fmix` and `fnv1a` choose their 32-bit or 64-bit
    constants by the width of the key or seed; the per-variant names (`sha256_bytes`, `crc32_bytes`, `xxh64`,
    `fmix32` and the rest) are gone. A kernel taking `bits` from its launch (`sha_rows[256](...)`) is compiled once a
    size: a register sequence bound under a branch on an entry int now asks the launch to key that int, an entry int a
    helper never rebinds stays the entry through inlining, a `for` loop over a helper's returned list binds it first,
    and a NumPy or krn scalar argument (`np.uint32(IEEE)`) is a typed entry number. The constant tables are generated
    from their definitions and every digest equals Python's hashlib at each padding length (0 to 1000 bytes) on the M4
    Pro's GPU and CPU (`tests/integration/hashlib/test_digests.py`, example 410). Capture gained what they needed: a module tuple of
    number literals is a register sequence of constants that a `for` loop walks at capture, and a register sequence
    rebound by a runtime loop or branch keeps its scalars in locals, so a hash's state crosses its blocks. H2 gained
    MD5 and SHA-256 of 2^24 rows of 64 bytes, with versions in krn, NumPy (hashlib) and torch (the rounds on one
    int64 column a word for all rows, equal to hashlib at every padding width; on the M4 Pro's MPS its SHA-256
    overruns the 3 s bound even at small, about 6,000 small dispatches a call); CuPy, MLX and Triton skip them until
    written. First GH200 measurement, one session at mid on miyabi-g's interactive line (2026-12-01,
    `evidence/bench/h2-hash/gh200-krn` and `gh200-bench` in the lake), a direction until a BEST campaign confirms it:
    krn had the lowest median on all seven problems, CRC-32 1,106 us (torch 3,431, CuPy 3,689), the key hashes 93 to
    115 us (CuPy 1,938 to 3,245), XXH64 of rows 128 us (torch 2,088), MD5 of 2^21 rows 378 us and SHA-256 580 us,
    where torch overran its bound; Triton failed on a compiler leaked into the job (mainboard ISSUES, 2026-12-01),
    fixed the same day: the held line's server enters no environment and its allocation runs a plain shell, so a held
    job sees what a batch job sees, and the Triton digest cells then passed. `nvdisasm` 13.5 from the wheel segfaults
    on a GH200 compute node, a 64 KiB page kernel (exit 139, even `--version`), while it runs on the 4 KiB login
    node and the site's 13.2 and 12.9 run on both (upstream N4); krn now takes the first `nvdisasm` that answers and
    names the one it skipped, and example 905 passes there. The device suite on the GH200 (2026-12-01, eight
    debug-g jobs and the held line) found four more, all fixed the same day: a module's own `type Scale = ...` lost to
    a struct named `Scale` declared in another module (`Module.lookup` fell back to the global struct registry first;
    reproduced on the Mac by running `test_bound_kernels` before `test_capture_names`), example 013 assumed no
    sm_90a card, and the portable table had no sm_90a subnormal measurement: `test_portability` now measures each
    device (add, sub, mul, div, fma, min, max, sqrt, compare on float32 subnormal inputs and results against NumPy)
    against its `denormal_flushes`, and found sm_90a flushes nothing, which the table now records. A second round on the
    fixed tree, the integration tests split in four, passed everywhere but one test: Airy zeros (`ai_zeros`) takes
    186 s to compile on the M4 Pro, the same at HEAD, in the IL's recursive region remap
    (`_internals/il/regions.py` `remap_region`), and the GH200's cores ran it past the test's 300 s bound. On Dec 2, backward liveness and
    per-capture source reads brought the full two-case Mac Airy test from 168 s to 130 s; both cases passed
    against SciPy. GH200 job 4361278 passed both cases in 235 s under the original bound. [Miyabi replay](../evidence/bench/gh-products-1202/mig-compiler-rng/airy.log)
    [Compiler receipts](../evidence/bench/gh-products-1202/compiler/).
    The parts reused further (owner, 2026-12-02: "Could we generalize the hashes further and maybe reuse some of
    their parts and functions elsewhere? My point is that I don't want to have to redefine the same thing several
    times"): `rotl` and `rotr` live in `krn.frontend.bits`, masked so a rotation by zero or by a runtime amount is
    defined, and `krn.rng` builds on them (Threefry's rounds, PCG's output, Squares' swap of halves); Philox is one
    round in a loop of ten and Threefry a table of rotations with its key schedule, no longer written out round by
    round (P1 unchanged on the M4 Pro, 170 us against 161 to 166 at board 7); `load` and `load_be` are one `load` with
    `big=`; `krn.data.strings.hash_strings` is the XXH64 one, and the old polynomial is gone. The capture gained what
    that needed: a `for` over a constant `range` that indexes a register sequence by its target unrolls, and a number
    is a test (`if step:`) as Python reads it, while `and` and `or` still take only bools.
    Left: the CuPy, MLX and Triton digest versions, a torch one within the bound, SHA-3 (Keccak) and BLAKE2/3, and
    the other cards.
17. **Launch forms** ([launch-forms.md](01-language/launch-forms.md); owner, 2026-12-01: "We don't need to pass device
    to kernel. That is decided based on the inputs"; "do what minimizes token count, keeping things comprehensible").
    Samples counted 2026-12-01: no device saves 42% of a small example, sizes the compiler picks 15% of a kernel,
    brackets against keywords 5 tokens an override, `@kernel[...]` nothing, a settings struct costs 20% more. Decided:
    no device in a call, sizes the compiler's by default with ints in the call's brackets as the one override, tuples
    and slices as a search space once autotuning exists. In order: the device out (1,457 launches, by a codemod, built
    2026-12-01), the configuration bracket out (built 2026-12-01; both await the device suites), the token sweep, then sizes the compiler picks once a
    BEST campaign can accept them. `krn.family` duplicates `.on(condition)` and goes once `.on` can audit its
    choice over a list of targets, as `family.audit` does (example 027). `QTile` and `QMatrix`, unbuilt sketches that rule 46 folds into the element
    formats, are deleted. Exported but used by no example, test or page (2026-12-01): `AUTO`, `Auto`, `OUT`,
    `PingPong`, `BackendCompile`, `Differentiable`, `differentiable` and `static_warn`; each gains an example or goes.
18. **The superchips** ([superchip.md](02-runtime/superchip.md); owner, 2026-12-02: "We also need to list all possible
    features the GH superchip has that should be made available to krn so we can start also working on cpu-gpu
    cooperation examples and think of problems larger than vram"): one coherent memory for CPU and GPU on the GH200
    and on gold's GB10. First the tiers measured by krn itself, then a host array run in place on a coherent device,
    placement and prefetch with an embedding table in CPU memory, co-execution of a CPU and a GPU kernel, and one
    leaderboard folder for each problem larger than the GPU's memory.

Later, not started: **strings** (owner, 2026-11-30: "we do plan for string support later on, so we can migrate some
of cutok basic string operations to here"; `krn.data.strings` and `krn.data.columns` are the start, and Velox's
`StringView` and cuDF's string columns are the references for the layout; [text.md](09-text/text.md)); types read from a checker where the compiler needs casts; **Python
3.15** (released 2026-10-09; PEP 810's explicit lazy imports would cut `import krn`'s 3.4 s), where the workspace stays
on 3.14 for now (owner, 2026-11-30). The 2026-11-30 check of every declared package against PyPI found 3.15 wheels for
torch 2.15, numpy 2.5, numba 0.68 (llvmlite), scipy, triton, cuda-bindings, cuda-core, mlx and pyarrow, abi3 wheels for
duckdb, tokenizers and tilelang, and these blockers: `nvmath-python` (NVIDIA/nvmath-python#72, "working on it") and
`cuda-cccl` (NVIDIA/cccl#11001, blockers cleared), which krn's NVIDIA extra needs; `cupy-cuda13x` (merged in
cupy/cupy#10259, next release); `numba-cuda`, in maintenance mode with no 3.15 ever (NVIDIA/numba-cuda#902), removed
from krn on 2026-11-30 (owner: "remove numbacuda entirely from the KRN project") for its successor Numba-CUDA-MLIR,
which ships 3.15 wheels, so `bench` moved to numpy 2.5; `ray` (ray-project/ray#61200), kept (owner, 2026-11-30); and
`cupti-python`, NVIDIA's. h5py, nutpie, rustbpe and onnxruntime left the workspace on 2026-11-30 (owner: "We probably
don't need h5, nutpie, rustbpe"), and kbench's BEST report samples with PyMC's own NUTS. `libsass` installs on 3.15
through its abi3 wheels. Packages with no 3.15 timeline are treated as deprecated and replaced (owner, 2026-11-30). The path: the
Mac's environments move first, and the cards follow NVIDIA's nvmath and cccl releases; the milestones marked later below.

The earlier orders (the family batches of 2026-11-27, the IL steps of 2026-11-26, the lanes W0 to W7 of 2026-11-22)
are in [history.md](history.md); what they left open is in the items above and on the pages
[kernel-rounds.md](05-profiling/kernel-rounds.md), [winning-patterns.md](20-foundation-kernels/winning-patterns.md)
and [schedule-and-launch.md](20-foundation-kernels/schedule-and-launch.md).

## Waiting on the owner

*2026-11-30.*
1. **The next release**: its deliverable, and the version (0.0.2 in the tree, 0.0.1 released). The push waits on it.
2. **The agent's memory notes about krn** (39, 257 KB): the owner's word of 2026-11-30 ("you should not be writing things
   in memory, delete memory and use the roadmap") stands, so this is the manager's work, not the owner's: each note's
   decision folded into CONTRIBUTING or the page it belongs to, then the note moved to a trash folder the owner
   empties. Not started on 2026-12-02 because it means reading every note, and the roadmap is already about 220k
   tokens (886 KB) against its 200k budget, so the notes cannot simply be copied in.
3. **The special functions' place**: kept in `krn.math`, moved to a package of their own, or pruned to what the
   leaderboard and the examples call (about 85k to 120k tokens).
4. **The public names nothing calls** (such as `krn.cg.reduce`, `inclusive_scan` and `exclusive_scan`, which mirror
   CUDA's `cg::reduce`): kept or removed.
5. **`krn._internals.round` and `krn._internals.compat`** (41k tokens inside the package, unused since work is done
   by one session): removed or kept; rules of CONTRIBUTING name them.
6. **The vendor reports to file** with the owner's accounts ([upstream-bugs.md](upstream-bugs.md)).
7. **Apple's Metal 4 tensors**: an M5 for the fleet, and a one-line wrapper of `mpp::tensor_ops::matmul2d` read back for
   its AIR, as `header_link.py` does for NVIDIA ([apple-study.md](15-backends-bindings/apple-study.md#apple-study-m5)).
8. **Outside krn**: the rules engine against krn's private tree (PY-IMPO0002; `packages/mainboard/ISSUES.md`),
   crimson's root-owned cache (22 GB) and the lake drive.
9. **SIMT only** (owner, 2026-12-08: "I am wondering if we should make krn a simt only library"): decided the same
   day, "ok, we can follow your recommendation", so nothing waits here; the rule is in goal 2 and in CONTRIBUTING.
   Two decisions that waited are retired with it: a vendor BLAS route for the CPU's products and a native
   repeat-launch path under the CPU's launch floor. What the GH200 boards said on the day: the GPU holds 1,433 of 1,626 cells (88.1%) and Grace 325 of 633 (51.3%). Of
   Grace's 308 lost cells 225 are where the fastest other ends in under 10 us (9 of 234 held, the launch floor), and
   above 10 us Grace holds 316 of 399 (79.2%). 48 of the stack's 122 diffs name a CPU place in their header, for a
   backend of 335 lines, and the two CPU runtimes answer the same change in opposite ways (the item weights of
   [board 19](05-profiling/board-campaigns.md#board-19): faster on Grace's team, slower on the M4 Pro's libdispatch
   at 1,000 values). The manager's recommendation: SIMT first, with the CPU kept as the reference device (integration
   tests, replay, `breakpoint()`), taken out of the 777 share and no longer tuned (no BLAS route, no repeat-launch
   path, no fan-out calibration), rather than removed.

## Milestones

Counted from the marked headings on 2026-11-30. Built is `[~]`, accepted `[x]`. The tier says where a milestone
stands in the order above: **front** is worked now, **next** is named by an item of the order, **later** waits for
the aim, **end** is last. Nothing was accepted since 2026-11-21: acceptance needs an independent review (rule 33),
and the work since went to the leaderboard.

| # | Milestone | Tier | Open | Blocked | Built | Accepted |
|---|---|---|---|---|---|---|
| 0 | [Baseline](00-baseline/README.md) | front | 4 | 5 | 38 | 34 |
| 1 | [Language](01-language/README.md) | front | 24 | 4 | 160 | 104 |
| 2 | [Runtime](02-runtime/README.md) | front | 7 | 4 | 61 | 46 |
| 3 | [Compiler](03-compiler/README.md) | front | 19 | 4 | 85 | 26 |
| 4 | [Portable primitives](04-primitives/README.md) | front | 3 | 5 | 66 | 30 |
| 5 | [Profiling and the leaderboard](05-profiling/README.md) | front | 155 | 0 | 27 | 2 |
| 20 | [Foundation kernels](20-foundation-kernels/README.md) | front | 30 | 0 | 29 | 0 |
| 6 | [Dense algebra](06-dense/README.md) | next | 38 | 0 | 2 | 1 |
| 8 | [Quantization and scientific math](08-numeric-formats/README.md) | next | 52 | 0 | 0 | 0 |
| 15 | [Backends and bindings](15-backends-bindings/README.md) | next | 69 | 0 | 7 | 5 |
| 7 | [Async execution](07-async/README.md) | later | 67 | 0 | 0 | 1 |
| 9 | [Text](09-text/README.md) | later | 44 | 0 | 2 | 2 |
| 10 | [Sparse algebra and vector search](10-sparse-search/README.md) | later | 67 | 0 | 0 | 1 |
| 11 | [Mixed precision and contour solvers](11-solvers/README.md) | later | 140 | 0 | 0 | 1 |
| 12 | [Neural layers and media](12-neural-media/README.md) | later | 66 | 0 | 3 | 1 |
| 13 | [Attention and decoding](13-attention-decoding/README.md) | front | 96 | 0 | 3 | 6 |
| 14 | [State space](14-state-space/README.md) | later | 54 | 0 | 0 | 0 |
| 16 | [Distributed execution](16-distributed/README.md) | later | 47 | 0 | 0 | 0 |
| 17 | [Learned tuning](17-tuning/README.md) | later | 18 | 0 | 0 | 0 |
| 18 | [Training research](18-training-research/README.md) | later | 58 | 0 | 0 | 0 |
| 19 | [Model research](19-model-research/README.md) | later | 44 | 0 | 0 | 0 |
| 21 | [Release](21-release/README.md) | end | 2 | 7 | 6 | 8 |

Why each "next" is next: M6 holds the products of the scheduling features; M8 the sub-byte store (`i2`, `u4`,
`f4e2m1x2` are read-only today) and the block-scaled product; M15 the vendor kit of the compiler lane.

## How this roadmap is kept

- **One writer.** The manager (the coordinating agent session) is the only writer of this folder (rule 38). Work is
  done by that one session; a subagent is a critic, a checker or a parallel batch, and never edits the roadmap.
- **The roadmap is the memory** (owner, 2026-11-30: "you should not be writing things in memory, delete memory and
  use the roadmap"). What the owner says about krn's plans, state or direction is written here the day it is said,
  with the date and the words. Rules go to the numbered list of CONTRIBUTING; how to run things goes to the `krn`
  skill of the workspace.
- **This page is now, the pages are the plan, history.md is the log.** The State section is updated in place with a
  new date; a section this page drops moves to [history.md](history.md), cut to its first sentences, with the commit
  that holds its full text. The order is one list; a new task enters it at its place or on the page of its item.
- **The pages.** Each `NN-name/` folder is a milestone: its README (the gate, the list of its features, its review
  item) and one file a feature. A feature is a `##` heading and a task a `###` heading, each with a mark and a
  stable `{#id}`; `Depends:` names the ids a task needs. Across milestones: [owner-tasks.md](owner-tasks.md) (the
  owner's list of 2026-11-28 in full), [route.md](route.md) (the compiler route), [token-levers.md](token-levers.md)
  (where the tokens are), [upstream-bugs.md](upstream-bugs.md) and [upstream/](upstream/) (vendor findings and
  their reproductions), [references.md](references.md).
- **A well-defined task** answers four questions: **Do** (the outcome), **Needs** (code to extend, accepted
  dependencies, sources), **Deliver** (files, examples, docs) and **Check** (the command, a success case and a
  failure case). A task is refined into this shape when it reaches the front, not before.
- **Acceptance.** `[~]` is built; `[x]` needs 2 or 3 working examples that use the item and pass (rule 50) and an
  independent review of the route they take (rule 33). The owner reviews a milestone by running its examples.
- **Measured first.** A cause enters a page only after a profiler, a counter or the kept device code showed it, and
  a number names its machine, its size and its commit.
- **Size.** The folder stays under 200k tokens (owner, 2026-11-28); finished items keep their heading, mark and
  first lines, and the longer text stays in git (`git show 25b0d25:roadmap/<page>` holds every page in full, with
  the numbered sources of each item).
- **Evidence.** Results are written under `krn/krn.py/evidence/`, enter the lake with `mb data lake ingest` and
  leave the tree with `mb data lake evict`; scratch lives in the system's temporary directory; krn has no `tmp`
  folder. The dev log goes to AIZK.
- **The roadmap is newer than the code.** Where they disagree, the roadmap wins and the code is extended or
  replaced. Names, error types and messages not fixed here are chosen while building, consistent with the
  surrounding API.

## Compiler route

Decided with the owner on 2026-11-06 (detail: [route.md](route.md)). krn never writes or emits C or C++. It keeps
its typed IR and its checks, and a `Backend` takes the checked kernel from there. Built: cuda-python (NVVM IR text
compiled by `cuda.core.Program`), Metal (the same printer's AIR dialect, Xcode's metal-as and metallib, PyObjC
Metal) and the llvmlite CPU backend (`neon`, `avx2`). The M4 Neural Engine runs prepared projections through `krn.lang.apple`. AMD (Mojo
or hip-python), Intel, Triton, TileLang, WGSL or Vulkan and MLIR are deferred; Julia is a leaderboard language
only. No emulator: references are NumPy, Python integers and closed forms.

## Hardware

- **Mac mini, Apple M4 Pro** (local): CPU and Metal GPU for daily checks, with the Neural Engine sharing eligible FP16 projections.
- **silo, RTX 5080 sm_120a**: the main CUDA gate and the owner's desktop; also an Intel UHD 770, which waits for
  the deferred Intel backend.
- **pedro-cvlab RTX 4090 sm_89, crimson RTX 3090 sm_86 (GPU 1 only), gold GB10 sm_121 (aarch64), purple RTX A5000
  (shared; check the card is idle)**: the CUDA architecture matrix.
- **miyabi-g, GH200 sm_90a** (PBS): batch jobs, or many short jobs through one held interactive line.
- **Jetson Thor, sm_110a** (arriving 2026-12-07): the tcgen05 and tensor memory test bed (#hw-thor).
- Rented GPUs only inside an owner-approved campaign with a cap.

## Research questions

Hypotheses, never promised outcomes.

- **M4, M5.** Which reduction orders are sensitive to rounding, and how can measured accumulation-tree analysis
  guide reproducibility requirements?
- **M7.** Which staged programming model gives clear ownership and useful overlap without a general GPU coroutine
  scheduler?
- **M9.** Can compressed Unicode tables reduce traffic without making decoding more costly?
- **M11.** When do lower-precision updates accelerate accurate solves or decompositions after refinement cost? When
  are selected contour eigenpairs cheaper and reliable enough compared with alternative solvers?
- **M12.** Can reusable fused layers and streamed heads save memory and launches without changing framework
  semantics?
- **M17.** Can cost-aware models, transferred schedules or model proposals reduce time to a verified fast kernel?
- **M18.** Can low-precision polar, SVD or QR alternatives improve Muon's cost-quality tradeoff while preserving
  useful optimizer geometry? How much of forward, backward and optimizer state can use FP4 at a fixed quality
  target, and which higher-precision islands remain necessary?
- **M19.** Can selected weight, gradient or Hessian information improve subspace training or quantization at a cost
  below the benefit? Can attention, state-space recurrence and shared depth form a useful compact language model
  whose valid regions fuse efficiently?

## Legend

- `[ ]` open · `[~]` active, or built with its proof to redo · `[!]` blocked · `[x]` accepted or decided · `[-]`
  retired (its premise is gone, such as the emulator; kept for its id and history). `{#id}` names an item and never
  changes when items move.
- Badges: Decision asks the owner for a choice; Research needs evidence before building; Contract defines behavior;
  Verify checks it; Benchmark measures after correctness; Review is the milestone's closing review.
- Benchmark separates correctness, timing, profiling and bounded optimization; a completed implementation is not a
  performance receipt or a global optimum.
- Proposed APIs and guide examples stay planned until runnable source and target evidence exist.
