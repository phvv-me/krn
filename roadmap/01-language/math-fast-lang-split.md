## [~] Native and software paths: where `krn.math`, `krn.fast` and `krn.lang` meet {#math-fast-split}
Depends: #math-semantics
Refs: math-semantics.md, math-coverage.md, ../03-compiler/op-definitions.md, ../04-primitives/

Owner question, 2026-11-12: could most of `krn.lang` become general functions with a native path and a software path, with `krn.math` trying hardware and falling back to optimized software, and `krn.fast` holding the functions that must have a native version and fail on hardware that lacks one (the fastest, least precise form, which may call `krn.lang` inside)? Studied by a read-only lane with a 48-kernel by 12-target capture matrix, a 344-row catalog census and a 52-function table (session study `math-fast-split`); the answer below is its recommendation.

State, 2026-11-13: active: directed rounding, packed rows and the Apple fast forms are built (see the state note in this file).

### What the owner's idea gets right
- `krn.math` should try the hardware and fall back to software: that is already rule 4 of `math-semantics.md` (use the native function when its measured error is within the bound, otherwise a composite). The software half is not written everywhere: strict `sqrt` and `fma` refuse on AMD, CPU and Intel ("has no portable form") although the catalog lists `fma` as lowered on all five vendors; strict `exp`, `log`, `sin`, `cos`, `tanh`, `erf`, `rsqrt`, `pow` refuse on AMD, CPU and Intel.
- A raw vendor name should exist only when no general function gives the same results on that vendor; a mechanism with no software meaning (`mbarrier`, clusters, distributed shared memory) is rightly vendor-only and refused by name elsewhere.

### What it gets wrong, with the evidence
- It merges two axes. **Availability** (native, composed in software, absent) and **precision** (exact by contract, bounded with a measured error, approximate) cut across each other: on NVIDIA 12 of the 15 `krn.fast` functions are approximate but `fast.exp2` and `fast.rsqrt` print the precise libdevice functions; on Apple all 15 print the precise `air.*` forms; `fast.recip` and `fast.div` silently become precise composites on CPU and Intel. Exact native-only mechanisms (sparse `mma.sp`, TMA, `mbarrier`) would be filed under an approximation name.
- Placing functions by availability does not remove the refusal problem: `sqrt` and `fma` refuse on AMD with or without a `fast` module. Of 344 catalog rows 178 are NVIDIA-only (133 raw SIMD, 24 directed-rounding, cluster, `mbarrier`, bulk and distributed-shared-memory rows); 51 are on all five vendors; 74 on AMD, Apple, CPU and NVIDIA; 10 have no lowering.
- The operation layer already carries three axes (numerics STRICT or FAST per row, work ALU or SFU, reproducibility NATIVE, REPEATABLE, PORTABLE); the proposed split uses one.

### Owner decision, 2026-11-12 (later): `krn.fast` prefers the hardware native version, and no existing fast path is removed
`krn.fast.f` exists only where `krn.f` exists, and it is the fastest route the target has, even at a cost in precision: it prefers the native (including approximate) instruction over a composed or precise route, and the 15 fast functions that exist today stay. Consequences for the study below: where a fast function prints a precise form today (`fast.exp2` and `fast.rsqrt` on NVIDIA, all 15 on Apple), the work is to wire the native approximate instruction (`ex2.approx`, `rsqrt.approx`, Metal's `fast::` functions) and to measure its bound per target, never to demote the function; where a target has no faster route the function resolves to the `krn.math` route and `explain()` says so. The bounds are numbers in the `Approximation` objects, measured as in `math-semantics.md` rule 4. `krn.math` stays the home of every function in torch, numpy and scipy, with composed software routes written before a target is refused. The precision-class reading below still describes how to label and test fast rows; the availability-only reading (native or refuse) is not adopted.

State as built, 2026-11-13 (lane math-routes; second reader pending): directed rounding (add, mul, div, sqrt, recip, fma; rd, ru, rz): NVIDIA prints its rounded rows (`llvm.nvvm.<op>.rm/rp/rz.f`, accepted by libNVVM and matching the oracle on sm_86, sm_89 and sm_120a in card round 15); AMD, Intel, CPU and Apple use composed routes, with stated open ranges (a nonzero result below 2**-126 for mul, div, sqrt and recip, below 2**-100 for fma). Packed words: the native row is selected on NVIDIA from Turing (`PACKED_LANES`) and prints a shift-and-compare sequence, not a PTX instruction (the `vaddss` names are labels of those sequences); proven offline to PTX with no libdevice call and by `test_general` packed and saturating cases on the three cards. libm: the CPU host library is native; the AMD and Intel composed helpers are not written. Apple fast forms: `air.fast_sin`, `fast_cos`, `fast_log2`, `fast_exp` wired and measured exhaustively (figures under #math-fast), `fast.tanh` prints the precise form. Precise huge-argument `sin` (software range reduction, owner-approved as a precise-path item, not the native row): not built. Next proof: the NVIDIA domain notes in card round 16.

### Decision (manager, pending the owner's confirmation) as originally written
`krn.fast` is a **precision class**, not an availability class. Its rows state a measured error bound per target; where a target has an approximate instruction the row lowers to it, elsewhere it resolves to the bounded route and `explain()` says so, never silently; it refuses only for a function the owner marks must-approximate. Availability is a route inside each function (native, composed, printer-composed, resolved, refused), reported by `explain()` per call. Six rules in CONTRIBUTING style:
1. Every function has one exactness class: exact (integer, bit, IEEE basic, data movement), bounded (a measured ULP or relative bound per target), or approximate (bounded, and only in `krn.fast`); reproducibility is declared per row.
2. Availability is a route, never a name: each target lowers by a native route, a composed route, or a refusal naming the target, the reason and the way out; a native route is used only where it meets the class bound on that target.
3. `krn.math` holds every exact and bounded function; a composed route must be written before a target is refused ("no portable form" only where no correct composition exists).
4. `krn.fast` holds the approximate class only, with bounds measured as in `math-semantics.md` rule 4 (never quoted from a vendor), stored as numbers in the `Approximation` objects (today prose).
5. `krn.lang.<vendor>` holds a raw instruction only when no general function gives the same results there; its docstring names the general equivalent and other targets refuse it by name pointing to it.
6. Copy, barrier and atomic families are general with routes; a mechanism with no software meaning stays vendor-only.

### Classification of `krn.lang` today
`nm_matmul`: general (a sparse-tensor-core route on NVIDIA, the dense product elsewhere; the refusal already names it); the 94 raw SIMD functions: vendor escape hatches, but 24 have a direct portable form on packed words (`vaddss/vaddus` as `saturating_add`, `vsubss/vsubus` as `saturating_sub`, `vmaxs/vmaxu`, `vmins/vminu`, `vabsdiffs/vabsdiffu`, `vavgu`, `vneg`; `vabs` probably) and 68 are compositions of two to four existing operations (signed average needs a tie-rule fix); tile `mma`: general with routes (NVIDIA `mma.sync`, Apple `simdgroup_matrix`, AMD MFMA, CPU software; only NVIDIA is lowered); TMA and async copy: general `copy` with routes; `mbarrier`, clusters, distributed shared memory: vendor-only; directed rounding (24 rows): general, a gap (composed route possible); atomic f16 and bf16: general, a gap (NVIDIA has them, the signature lacks them everywhere); warp shuffle, vote, reduce, scan: general, multi-vendor for shuffle, CPU and Intel refuse and need a route through memory; fp8 and fp4 conversions: general with native and composed routes.

### Migration, in order (each verified on Apple and on the cards)
1. Refusal naming and catalog agreement (strict `exp` names `exp2` in its refusal; reconcile `fma`). 2. Composed routes for IEEE basics on AMD, CPU, Intel (`sqrt`, `fma`, then `sin`, `cos` on CPU), exhaustive f32 against a float64 oracle. 3. Directed rounding as a general function. 4. Atomic f16 and bf16 with a native NVIDIA route and a CAS route elsewhere. 5. Relabel `krn.fast`: measure the NVIDIA approximate forms of `fast.exp2` and `fast.rsqrt` exhaustively and keep them approximate only if the bound holds; measure Apple's `air.fast_*`; bounds as numbers. 6. `nm_matmul` as a general `matmul(NM, dense)`. 7. Equivalence notes for the 24 direct SIMD functions. 8. `explain()` reports the route per call from the lowering table, not from warnings (the warning detector deduplicates and is unreliable).
Caveats: CPU and Intel absences are mostly "no backend yet", so maturity rather than design; the NVIDIA bounds are the figures in `math-coverage.md`, not re-measured; the 24 and 68 counts are by inspection.

### [ ] Fast forms of composed functions and of kernels {#fast-composed}
Depends: #math-fast-split #schedule-agreement
Refs: 555, 561, 562, 563, 564, ../03-compiler/ir-levels.md, ../20-foundation-kernels/schedule-and-launch.md

**Owner question, 2026-11-16.** Should every kernel have a version under `krn.fast` built from the fast functions, so that most functions exist in a precise form and in an approximate form? Studied the same day with a reading of how other languages spell fast math (session study `ir-infrastructure.md`, part B) and one measurement on the M4 Pro (`stages.py`). Nothing was built.

**Answer.** Yes, as one mechanism and not as a second body a function. A fast version is the strict source captured under a fast scope, in which each call of a `krn.math` function takes its `krn.fast.math` form where one exists. Each name still has its own `def`, signature and docstring, and each ships with a bound measured on the devices we own. What it buys depends on the kernel, and for most of today's benchmark it buys nothing.

**What a fast form buys, measured 2026-11-16 on the M4 Pro GPU.** Median of 40 launches with a sync after each, float32 vectors.
- *One exponential and one division an element (SiLU).* Strict over fast is 1.02 at 65,536 elements and 1.01 at 4,194,304 (304 us against 302 us, 110 GB/s both). The error goes from 2.7 to 4.4 ulp. The row is bound by memory, as the fifteen folders of #schedule-plan are, so the fast form costs accuracy and returns no time.
- *Nine transcendental calls an element.* 1.65 at both sizes (678 us against 412 us at 4,194,304: 50 against 81 GB/s). The row is bound by arithmetic, and the fast forms pay.
- *`neon`.* No approximate native form, so by #math-fast rule 4 the fast kernel should be the strict one. It is no faster: 1.00 and 0.99 at 65,536 elements, and at 4,194,304 the fast kernels ran at 0.90 and 0.93 of the strict ones' speed. That loss is not explained here; `fast.div` on a CPU is the first thing to read.
So a fast version matters for a kernel that computes much more than it moves: special functions, long activation chains, sampling, physics, and math fused into a tile kernel. A map with one function in it is not such a kernel on any device measured so far.

**How others spell it.** Two mechanisms recur, and the careful systems have both.
- *A name a call.* CUDA's `__expf`, `__sinf` and `__fdividef`, with the guide's advice to "selectively replace mathematical function calls with intrinsic versions only where the performance gains justify it"; Metal's `fast::` and `precise::` namespaces; PyTorch's `gelu(approximate="tanh")`. krn has this for 15 functions.
- *A scope.* Julia's `@fastmath` rewrites every call in an expression to its `_fast` twin and falls back to the exact function where none exists. numba-cuda's `fastmath=True` on a kernel swaps float32 `sin`, `cos`, `tan`, `exp`, `log`, `log2`, `log10` and `pow` for `__nv_fast_*`. Metal has a math mode a compilation. Helion has a `fast_math` setting and warns when it changed nothing. Taichi has a global switch that defaults to on, and its documentation warns of the precision problems that follow. krn has no scope.
- *What "fast" relaxes differs widely.* LLVM names seven separate flags. Julia's scope also assumes no NaN and no infinity (`isnan_fast(x) = false`), and nvcc's flag also flushes subnormals and contracts. That bundling is where fast math bites.

**Design.**
1. *A fast scope at capture.* Inside it, a call of `krn.math.f` resolves to `krn.fast.math.f` when that table exists and to the strict function when it does not, through every operation body the call expands, so `gelu` under the scope reaches the fast `exp` inside `erf`. The scope is part of the capture key. `explain()` lists each call with the form it took and, for a call that stayed strict, why.
2. *Every fast name is written out* (owner rule of 2026-10-09: no generated functions). A composed function's fast form is a `def` with the strict signature, its own docstring with its bound, and a one-line body: the strict function. Declaring it with numerics FAST is what opens the scope, so no body is written twice.
   ```python
   @Unary
   @numerics(Numerics.FAST)
   @operation
   def gelu[F: fp](x: F) -> F:
       """The fast form of `krn.math.gelu`. Apple: at most ... ulp, measured ..."""
       return strict.gelu(x)
   ```
3. *A kernel takes the same scope.* A kernel or a library function under the scope is the fast version of itself, with no second source file. The spelling (a field of the numeric contract on `@kernel` and on `krn.configure`) is chosen while building, beside change 8 of #schedule-specialize, which already names it.
4. *Fast means two relaxations and no more.* In LLVM's words: approximate functions (`afn`) and division by a reciprocal (`arcp`). It does not assume the absence of NaN or infinity, it does not change what `max` and `min` do with a NaN, and it does not reorder a sum. The order of a declared reduction already belongs to the plan (decision 2 of #schedule-plan), and contraction and subnormals follow the device in strict math already (`math-semantics.md`). So a fast result has the class a strict result has (finite, infinite, NaN), and only its accuracy moves.
5. *A bound a name and a target, measured.* Rule 4 of `math-semantics.md` holds for a composed function as for a primitive: the bound is measured, exhaustively for a unary float32 function, and stored as a number in its `Approximation`. The sweep of the `N4` folder becomes one harness over every fast name. A name ships when it has a bound on `apple_m4` and on one card.
6. *In the benchmark, fast is its own class.* A fast version of a folder states its own bound and is checked against it. It is ranked among fast rows only, never beside a `correct` row, as `loose` is not (#schedule-agreement). The version file is `_krn_approx.py`, since `_krn_fast.py` names the tile route until step C2 removes those rows.

**Order.**
- **F1. The scope.** In capture, with its `explain()` rows. Check: the nine-call kernel written with `krn.math` and launched under the scope reaches the 1.65 of the hand-written fast kernel on the M4 Pro; on `neon` it is the strict kernel and `explain()` says so; a strict launch of the same kernel is unchanged, bit for bit.
- **F2. The names.** The composed float functions of `krn.math` (the activations first: `gelu`, `silu`, `sigmoid`, `softplus`, then the special functions), the `Tile` and `Tensor` methods under the scope, and `softmax`, `log_softmax` and the norms of `krn.lib`.
- **F3. The bounds.** One sweep harness, both machines, numbers in the definitions and in the generated "Supported on" blocks.
- **F4. The benchmark.** `_krn_approx.py` for the folders whose strict krn row runs below seven tenths of the device's map rate, which is the sign of a row bound by arithmetic. Check: each such folder gains a fast row with a stated bound, and no memory-bound folder gets one.

**How it meets the rest.** The scope is a field of the capture key and of an operation function's key (#ir-operation-functions), so F1 is built after L2 or pays its cost twice. The exact GELU on Apple (step D of #schedule-plan) is a strict-form fix and comes first: a fast form must not be the answer to a slow strict one.

**Decisions.** Accepted by the owner on 2026-11-16 ("I agree to all points").
1. *Fast versions by a scope over the strict source, each name written out with a one-line body.* Recommended over a second body a function, which every composed function would otherwise keep in two copies.
2. *Fast relaxes approximate functions and reciprocal division only.* Recommended: no NaN assumption, no reordering.
3. *A fast name ships only with a bound measured on the M4 Pro and on one card.* Recommended.
4. *F1 after L2 and after step D.* Recommended.
