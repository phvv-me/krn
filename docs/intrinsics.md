# Device intrinsics: coverage matrix

Generated from `krn.facts.catalog` by `krn._internals.spec.intrinsics`; do not edit by hand. A route is native when the target has one instruction for the row, composed when a software sequence stands in, and refused with its reason when the target has no lowering. The refusal is what a call raises at capture. `Reached by` names the public function that reaches the row; `not reached` says none does, and `not mapped` says this table has no record of one.

| Intrinsic | What it does | NVIDIA | Apple | Reached by |
|---|---|---|---|---|
| `acopy.commit` | commit the calling thread's async copy group | native from sm_80 | native | not mapped |
| `acopy.copy` | copy 1, 2, or 4 elements from global to block-shared memory | composed | composed | not mapped |
| `acopy.wait` | wait until at most pending groups remain | composed | native | not mapped |
| `atomic_block.add` | block-scope atomic add, returning the old value | native | native | `atomic.add` on block-shared memory |
| `atomic_block.and_` | block-scope atomic and, returning the old value | native | native | `atomic.and_` on block-shared memory |
| `atomic_block.cas` | block-scope atomic cas, returning the old value | native | native | `atomic.cas` on block-shared memory |
| `atomic_block.dec` | block-scope atomic dec, returning the old value | native | native | `atomic.dec` on block-shared memory |
| `atomic_block.exch` | block-scope atomic exch, returning the old value | native | native | `atomic.exch` on block-shared memory |
| `atomic_block.inc` | block-scope atomic inc, returning the old value | native | native | `atomic.inc` on block-shared memory |
| `atomic_block.max` | block-scope atomic max, returning the old value | native | native | `atomic.max` on block-shared memory |
| `atomic_block.min` | block-scope atomic min, returning the old value | native | native | `atomic.min` on block-shared memory |
| `atomic_block.or_` | block-scope atomic or, returning the old value | native | native | `atomic.or_` on block-shared memory |
| `atomic_block.sub` | block-scope atomic sub, returning the old value | native | native | `atomic.sub` on block-shared memory |
| `atomic_block.xor` | block-scope atomic xor, returning the old value | native | native | `atomic.xor` on block-shared memory |
| `atomic_system.add` | system-scope atomic add, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.add` with system scope (refused by name on shared memory) |
| `atomic_system.and_` | system-scope atomic and, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.and_` with system scope (refused by name on shared memory) |
| `atomic_system.cas` | system-scope atomic cas, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.cas` with system scope (refused by name on shared memory) |
| `atomic_system.dec` | system-scope atomic dec, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.dec` with system scope (refused by name on shared memory) |
| `atomic_system.exch` | system-scope atomic exch, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.exch` with system scope (refused by name on shared memory) |
| `atomic_system.inc` | system-scope atomic inc, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.inc` with system scope (refused by name on shared memory) |
| `atomic_system.max` | system-scope atomic max, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.max` with system scope (refused by name on shared memory) |
| `atomic_system.min` | system-scope atomic min, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.min` with system scope (refused by name on shared memory) |
| `atomic_system.or_` | system-scope atomic or, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.or_` with system scope (refused by name on shared memory) |
| `atomic_system.sub` | system-scope atomic sub, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.sub` with system scope (refused by name on shared memory) |
| `atomic_system.xor` | system-scope atomic xor, returning the old value | native | refused: Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the CPU runs sequentially. System scope has no Metal or host form (system-wide coherence) | `atomic.xor` with system scope (refused by name on shared memory) |
| `bfloat162.abs` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.add` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.fma` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.high` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.low` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.max` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.min` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.mul` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.neg` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.pack` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bfloat162.sub` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `bits.bfe` | PTX bit manipulation semantics | composed | composed | not mapped |
| `bits.bfi` | PTX bit manipulation semantics | composed | composed | not mapped |
| `bits.byte_perm` | PTX bit manipulation semantics | composed | composed | not mapped |
| `bits.funnelshift_l` | PTX bit manipulation semantics | native | composed | not mapped |
| `bits.funnelshift_lc` | PTX bit manipulation semantics | native | composed | not mapped |
| `bits.funnelshift_r` | PTX bit manipulation semantics | native | composed | not mapped |
| `bits.funnelshift_rc` | PTX bit manipulation semantics | native | composed | not mapped |
| `bits.lop3` | PTX bit manipulation semantics | composed | composed | not mapped |
| `block.all` | barrier that ands a predicate over the block | native | native | not mapped |
| `block.any` | barrier that ors a predicate over the block | native | native | not mapped |
| `block.count` | barrier that counts the threads with a true predicate | native | native | not mapped |
| `block.dim.x` | threads per block | native | native | not mapped |
| `block.dim.y` | threads per block | native | native | not mapped |
| `block.dim.z` | threads per block | native | native | not mapped |
| `block.index.x` | block inside the grid | native | native | not mapped |
| `block.index.y` | block inside the grid | native | native | not mapped |
| `block.index.z` | block inside the grid | native | native | not mapped |
| `block.num_threads` | threads in the block | native | native | not mapped |
| `block.sync` | barrier for the block | native | native | not mapped |
| `block.thread_rank` | linear thread rank inside the block | native | native | not mapped |
| `breakpoint` | stop in the debugger | native | refused: Metal has no breakpoint instruction; use the Xcode shader debugger | not mapped |
| `bulk.copy` | copy a multiple of 16 bytes to shared memory with transaction completion | composed | refused: NVIDIA only; expect-tx arrivals, try-wait parity waits and bulk copies are Hopper (sm_90) instructions | not mapped |
| `bulk.store` | copy a multiple of 16 bytes from shared memory to global memory, complete before the thread goes on | composed | refused: NVIDIA only; expect-tx arrivals, try-wait parity waits and bulk copies are Hopper (sm_90) instructions | not mapped |
| `cache.ldca` | ldca load hint | native | native | not mapped |
| `cache.ldcg` | ldcg load hint | native | refused: a cache hint never changes the value; non-NVIDIA backends may use a plain load | not mapped |
| `cache.ldcs` | ldcs load hint | native | refused: a cache hint never changes the value; non-NVIDIA backends may use a plain load | not mapped |
| `cache.ldcv` | ldcv load hint | native | refused: a cache hint never changes the value; non-NVIDIA backends may use a plain load | not mapped |
| `cache.ldg` | ldg load hint | native | refused: a cache hint never changes the value; non-NVIDIA backends may use a plain load | not mapped |
| `cache.ldlu` | ldlu load hint | native | refused: a cache hint never changes the value; non-NVIDIA backends may use a plain load | not mapped |
| `cache.prefetch_l1` | prefetch to L1 cache hint | composed | native | not mapped |
| `cache.prefetch_l2` | prefetch to L2 cache hint | composed | native | not mapped |
| `cache.stcg` | stcg store hint | native | refused: a cache hint never changes the value; non-NVIDIA backends may use a plain store | not mapped |
| `cache.stcs` | stcs store hint | native | refused: a cache hint never changes the value; non-NVIDIA backends may use a plain store | not mapped |
| `cache.stwb` | stwb store hint | native | native | not mapped |
| `cache.stwt` | stwt store hint | native | refused: a cache hint never changes the value; non-NVIDIA backends may use a plain store | not mapped |
| `cbrt` | cube root | native | composed | not mapped |
| `cluster.arrive` | arrive at the cluster barrier | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.block_index.x` | cluster block_index along x | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.block_index.y` | cluster block_index along y | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.block_index.z` | cluster block_index along z | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.block_rank` | block rank inside the cluster | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.dim_blocks.x` | cluster dim_blocks along x | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.dim_blocks.y` | cluster dim_blocks along y | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.dim_blocks.z` | cluster dim_blocks along z | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.num_blocks` | blocks inside the cluster | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.sync` | barrier for the cluster | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `cluster.wait` | wait at the cluster barrier | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `dsmem.load` | load from the shared memory of a cluster block | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `dsmem.store` | store to the shared memory of a cluster block | composed | refused: clusters need NVIDIA cluster instructions and a cluster launch | not mapped |
| `exp10` | 10 to the power x | native | native | not mapped |
| `first_set` | lowest set bit counting from 1 | native | native | not mapped |
| `fma` | fused multiply add | native | native | not mapped |
| `grid.block_rank` | linear block rank inside the grid | native | native | not mapped |
| `grid.dim.x` | blocks per axis | native | native | not mapped |
| `grid.dim.y` | blocks per axis | native | native | not mapped |
| `grid.dim.z` | blocks per axis | native | native | not mapped |
| `grid.num_blocks` | blocks in the grid | native | native | not mapped |
| `grid.num_threads` | threads in the grid | native | native | not mapped |
| `grid.sync` | barrier for the whole grid | composed | refused: needs a cooperative launch with every block resident; Metal and the CPU have no grid barrier | not mapped |
| `grid.thread_rank` | global linear thread rank | native | native | not mapped |
| `half2.abs` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.add` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.fma` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.high` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.low` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.max` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.min` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.mul` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.neg` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.pack` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `half2.sub` | packed pair with round-to-nearest-even arithmetic | native from sm_80 | composed | not mapped |
| `ldexp` | x times 2 to the power n | native | native | not mapped |
| `leading_zeros` | zero bits above the top set bit | native | native | not mapped |
| `libm._cos` | component of a tuple result | native | native | not mapped |
| `libm._frexp_exponent` | component of frexp | composed | composed | not mapped |
| `libm._frexp_mantissa` | component of frexp | composed | composed | not mapped |
| `libm._sin` | component of a tuple result | native | native | not mapped |
| `libm.acos` | inverse cosine | native | native | not mapped |
| `libm.asin` | inverse sine | native | native | not mapped |
| `libm.atan` | inverse tangent | native | native | not mapped |
| `libm.atan2` | quadrant-aware inverse tangent | native | native | not mapped |
| `libm.erf` | error function | native | composed | not mapped |
| `libm.erfc` | complementary error function | native | composed | not mapped |
| `libm.erfcinv` | inverse complementary error function | native | refused: Metal uses portable f32 helpers where its library has no function; no Metal double | not mapped |
| `libm.erfcx` | scaled complementary error function | native | refused: Metal uses portable f32 helpers where its library has no function; no Metal double | not mapped |
| `libm.erfinv` | inverse error function | native | refused: Metal uses portable f32 helpers where its library has no function; no Metal double | not mapped |
| `libm.expm1` | exponential minus one | native | composed | not mapped |
| `libm.fmod` | truncated division remainder | native | native | not mapped |
| `libm.frexp` | mantissa and signed exponent | refused: no nv lowering of this row | refused: no apple lowering of this row | not mapped |
| `libm.hypot` | Euclidean magnitude | native | composed | not mapped |
| `libm.log1p` | logarithm of one plus x | native | composed | not mapped |
| `libm.nextafter` | next representable value toward y | native | native | not mapped |
| `libm.rsqrt` | reciprocal square root | native | native | not mapped |
| `libm.sincos` | sine and cosine | refused: no nv lowering of this row | refused: no apple lowering of this row | not mapped |
| `log10` | base 10 logarithm | native | native | not mapped |
| `mbarrier.arrive` | arrive at a shared transaction barrier | composed | refused: NVIDIA only; a shared mbarrier init and arrive are sm_80 instructions and up | not mapped |
| `mbarrier.arrive_expect_tx` | arrive and expect bytes of transaction completion | composed | refused: NVIDIA only; expect-tx arrivals, try-wait parity waits and bulk copies are Hopper (sm_90) instructions | not mapped |
| `mbarrier.init` | initialize a shared transaction barrier | composed | refused: NVIDIA only; a shared mbarrier init and arrive are sm_80 instructions and up | not mapped |
| `mbarrier.wait` | wait for the phase an arrival token belongs to, trapping after a bounded number of attempts | composed | refused: NVIDIA only; expect-tx arrivals, try-wait parity waits and bulk copies are Hopper (sm_90) instructions | not mapped |
| `mbarrier.wait_parity` | wait for a barrier phase, trapping after a bounded number of attempts | composed | refused: NVIDIA only; expect-tx arrivals, try-wait parity waits and bulk copies are Hopper (sm_90) instructions | not mapped |
| `popcount` | bits set | native | native | not mapped |
| `reverse_bits` | bit pattern reversed | native | native | not mapped |
| `rounded.add_rd` | binary32 add rounded down | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.add_rn` | binary32 add rounded to nearest even | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.add_ru` | binary32 add rounded up | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.add_rz` | binary32 add rounded toward zero | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.div_rd` | binary32 div rounded down | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.div_rn` | binary32 div rounded to nearest even | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.div_ru` | binary32 div rounded up | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.div_rz` | binary32 div rounded toward zero | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.fma_rd` | binary32 fma rounded down | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.fma_rn` | binary32 fma rounded to nearest even | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.fma_ru` | binary32 fma rounded up | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.fma_rz` | binary32 fma rounded toward zero | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.mul_rd` | binary32 mul rounded down | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.mul_rn` | binary32 mul rounded to nearest even | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.mul_ru` | binary32 mul rounded up | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.mul_rz` | binary32 mul rounded toward zero | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.rcp_rd` | binary32 rcp rounded down | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.rcp_rn` | binary32 rcp rounded to nearest even | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.rcp_ru` | binary32 rcp rounded up | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.rcp_rz` | binary32 rcp rounded toward zero | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.sqrt_rd` | binary32 sqrt rounded down | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.sqrt_rn` | binary32 sqrt rounded to nearest even | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.sqrt_ru` | binary32 sqrt rounded up | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `rounded.sqrt_rz` | binary32 sqrt rounded toward zero | native | refused: directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form elsewhere | not mapped |
| `simd.dp2a_hi` | packed integer dot product with wrapping accumulation | native from sm_61 | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.dp2a_lo` | packed integer dot product with wrapping accumulation | native from sm_61 | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.dp4a` | packed integer dot product with wrapping accumulation | native from sm_61 | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vabs2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vabs4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vabsdiffs2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vabsdiffs4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vabsdiffu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vabsdiffu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vabsss2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vabsss4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vadd2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vadd4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vaddss2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vaddss4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vaddus2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vaddus4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vavgs2` | packed lane operation | native | refused: CUDA signed averages round ties away from zero; unsigned averages round up | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vavgs4` | packed lane operation | native | refused: CUDA signed averages round ties away from zero; unsigned averages round up | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vavgu2` | packed lane operation | native | refused: CUDA signed averages round ties away from zero; unsigned averages round up | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vavgu4` | packed lane operation | native | refused: CUDA signed averages round ties away from zero; unsigned averages round up | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpeq2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpeq4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpges2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpges4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpgeu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpgeu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpgts2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpgts4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpgtu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpgtu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmples2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmples4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpleu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpleu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmplts2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmplts4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpltu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpltu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpne2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vcmpne4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vhaddu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vhaddu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmax_s16x2` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmax_s16x2_relu` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmax_s32` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmax_s32_relu` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmax_u16x2` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmax_u32` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmin_s16x2` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmin_s16x2_relu` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmin_s32` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmin_s32_relu` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmin_u16x2` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.viaddmin_u32` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_s16x2` | video SIMD: max or min of two operands, with the comparison of each lane as predicates | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_s16x2.pred_hi` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_s16x2.pred_lo` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_s16x2.value` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_s32` | video SIMD: max or min of two operands, with the comparison of each lane as predicates | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_s32.pred` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_s32.value` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_u16x2` | video SIMD: max or min of two operands, with the comparison of each lane as predicates | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_u16x2.pred_hi` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_u16x2.pred_lo` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_u16x2.value` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_u32` | video SIMD: max or min of two operands, with the comparison of each lane as predicates | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_u32.pred` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmax_u32.value` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_s16x2` | video SIMD: max or min of two operands, with the comparison of each lane as predicates | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_s16x2.pred_hi` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_s16x2.pred_lo` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_s16x2.value` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_s32` | video SIMD: max or min of two operands, with the comparison of each lane as predicates | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_s32.pred` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_s32.value` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_u16x2` | video SIMD: max or min of two operands, with the comparison of each lane as predicates | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_u16x2.pred_hi` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_u16x2.pred_lo` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_u16x2.value` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_u32` | video SIMD: max or min of two operands, with the comparison of each lane as predicates | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_u32.pred` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vibmin_u32.value` | component of a predicated video SIMD result | composed | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimax3_s16x2` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimax3_s16x2_relu` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimax3_s32` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimax3_s32_relu` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimax3_u16x2` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimax3_u32` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimax_s16x2_relu` | video SIMD: max or min of two operands, then clamped at zero, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimax_s32_relu` | video SIMD: max or min of two operands, then clamped at zero, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimin3_s16x2` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimin3_s16x2_relu` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimin3_s32` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimin3_s32_relu` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimin3_u16x2` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimin3_u32` | video SIMD: max or min of the sums and a third operand, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimin_s16x2_relu` | video SIMD: max or min of two operands, then clamped at zero, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vimin_s32_relu` | video SIMD: max or min of two operands, then clamped at zero, per lane | native | refused: NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vmaxs2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vmaxs4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vmaxu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vmaxu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vmins2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vmins4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vminu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vminu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vneg2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vneg4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vnegss2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vnegss4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsads2` | sum of the absolute differences of the lanes, one unsigned result | native | refused: NVIDIA SIMD instruction; no other target has it | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsads4` | sum of the absolute differences of the lanes, one unsigned result | native | refused: NVIDIA SIMD instruction; no other target has it | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsadu2` | sum of the absolute differences of the lanes, one unsigned result | native | refused: NVIDIA SIMD instruction; no other target has it | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsadu4` | sum of the absolute differences of the lanes, one unsigned result | native | refused: NVIDIA SIMD instruction; no other target has it | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vseteq2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vseteq4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetges2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetges4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetgeu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetgeu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetgts2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetgts4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetgtu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetgtu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetles2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetles4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetleu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetleu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetlts2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetlts4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetltu2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetltu4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetne2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsetne4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsub2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsub4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsubss2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsubss4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsubus2` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `simd.vsubus4` | packed lane operation | native | refused: no apple lowering of this row | not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands |
| `sleep` | suspend the thread | native from sm_70 | refused: AMD sleeps in units of 64 clocks; the CPU returns at once; Metal and SPIR-V have no thread sleep and refuse the call by name | not mapped |
| `tcgen05.alloc` | allocate tensor memory columns and write their address to shared memory (one whole warp executes it, with every lane at the same call) | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.commit` | arrive at a shared barrier when every earlier tcgen05.mma of the thread has completed | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.dealloc` | free tensor memory columns, which every allocation needs before the kernel ends (one whole warp executes it, with every lane at the same call) | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.descriptor` | the shared memory descriptor of a K-major tile with no swizzling, from the shared address of its first element | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.fence_after` | order the tcgen05 operations after the thread synchronization that precedes them | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.fence_before` | order the earlier tcgen05 operations before the thread synchronization that follows | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.load` | read one 32-bit column of the warp's 32 tensor memory lanes (one whole warp executes it, with every lane at the same call) | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.load_columns` | read consecutive FP32 columns of the warp's 32 tensor memory lanes (one whole warp executes it, with every lane at the same call) | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.load_max` | return each lane's FP32 maximum followed by the loaded columns (one whole warp executes it, with every lane at the same call) | composed | refused: tcgen05.ld.red requires sm_103a or sm_110a | not mapped |
| `tcgen05.load_min` | return each lane's FP32 minimum followed by the loaded columns (one whole warp executes it, with every lane at the same call) | composed | refused: tcgen05.ld.red requires sm_103a or sm_110a | not mapped |
| `tcgen05.mma` | multiply two shared memory tiles into tensor memory (one thread issues it, and it completes later) | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.mma_scaled` | multiply two shared memory tiles of narrow floats (8, 6 or 4-bit codes, MXFP4 and NVFP4 among them), each row scaled by 1, 2 or 4 scales in tensor memory, into tensor memory | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.reduce_max` | reduce float32 columns within each tensor memory lane by maximum (one whole warp executes it, with every lane at the same call) | composed | refused: tcgen05.ld.red requires sm_103a or sm_110a | not mapped |
| `tcgen05.reduce_min` | reduce float32 columns within each tensor memory lane by minimum (one whole warp executes it, with every lane at the same call) | composed | refused: tcgen05.ld.red requires sm_103a or sm_110a | not mapped |
| `tcgen05.relinquish` | give up the right to allocate tensor memory (one whole warp executes it, with every lane at the same call) | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `tcgen05.store` | write one 32-bit column of the warp's 32 tensor memory lanes (one whole warp executes it, with every lane at the same call) | composed | refused: NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks | not mapped |
| `thread.clock` | low 32 bits of the cycle counter | native | refused: Metal exposes no cycle counter; the host reads time with its own clock | not mapped |
| `thread.clock64` | cycle counter | native | refused: Metal exposes no cycle counter; the host reads time with its own clock | not mapped |
| `thread.fence_acq_rel_block` | acquire-release memory fence for block | native | native | `krn.thread.fence_acq_rel_block` |
| `thread.fence_acq_rel_device` | acquire-release memory fence for device | native | native | `krn.thread.fence_acq_rel_device` |
| `thread.fence_acq_rel_system` | acquire-release memory fence for system | native | native | `krn.thread.fence_acq_rel_system` |
| `thread.fence_block` | order memory for the block | native | native | `krn.thread.fence_block` |
| `thread.fence_device` | order memory for the device | native | native | `krn.thread.fence_device` |
| `thread.fence_proxy_async` | order generic and async proxy memory accesses | native from sm_90 | refused: the async proxy fence is an NVIDIA instruction | `krn.thread.fence_proxy_async` |
| `thread.fence_system` | order memory across devices and the host | native | native | `krn.thread.fence_system` |
| `thread.globaltimer` | device timer in nanoseconds | composed | refused: Metal exposes no cycle counter; the host reads time with its own clock | not mapped |
| `thread.index.x` | thread inside its block | native | native | not mapped |
| `thread.index.y` | thread inside its block | native | native | not mapped |
| `thread.index.z` | thread inside its block | native | native | not mapped |
| `trap` | abort the kernel | native | refused: Metal has no trap; a failed assert raises AssertionError through the failure record instead | not mapped |
| `warp.active_mask` | lanes executing now | native | refused: a backend that runs the threads of a block one after the other cannot exchange values; Metal has no spelling for the NVIDIA lane mask, so pass mask= from warp.ballot(predicate) computed before the branch | not mapped |
| `warp.all` | predicate true in every lane | native | native | not mapped |
| `warp.any` | predicate true in some lane | native | native | not mapped |
| `warp.ballot` | mask of lanes with a true predicate | native | native | not mapped |
| `warp.eq` | predicate equal in every lane | native | native | not mapped |
| `warp.index` | warp inside the block | native | native | not mapped |
| `warp.lane` | lane inside the warp | native | native | not mapped |
| `warp.lanemask_eq` | lanes equal to this one | native | native | not mapped |
| `warp.lanemask_ge` | lanes at or above this one | native | native | not mapped |
| `warp.lanemask_gt` | lanes above this one | native | native | not mapped |
| `warp.lanemask_le` | lanes at or below this one | native | native | not mapped |
| `warp.lanemask_lt` | lanes below this one | native | native | not mapped |
| `warp.match_all` | mask when all lanes hold the same bit pattern | native | refused: HIP text comes from the HIP reference and is not compiled; the predicate comes back through a local | not mapped |
| `warp.match_any` | lanes holding the same bit pattern | native | refused: Apple has no lane-match instruction: match the lanes with a loop of warp shuffles, which is portable | not mapped |
| `warp.reduce_add` | add reduction over the member lanes of a mask | native from sm_80 | native | not mapped |
| `warp.reduce_and` | and reduction over the member lanes of a mask | native from sm_80 | native | not mapped |
| `warp.reduce_max` | max reduction over the member lanes of a mask | native from sm_80 | native | not mapped |
| `warp.reduce_min` | min reduction over the member lanes of a mask | native from sm_80 | native | not mapped |
| `warp.reduce_or` | or reduction over the member lanes of a mask | native from sm_80 | native | not mapped |
| `warp.reduce_xor` | xor reduction over the member lanes of a mask | native from sm_80 | native | not mapped |
| `warp.shfl` | value of another lane | native | native | not mapped |
| `warp.shfl_down` | value of lane + delta | native | native | not mapped |
| `warp.shfl_up` | value of lane - delta | native | native | not mapped |
| `warp.shfl_xor` | value of lane ^ mask | native | native | not mapped |
| `warp.size` | lanes per warp | native | native | not mapped |
| `warp.sync` | barrier for the lanes of a mask | native | native | `warp.sync`, and the groups that wait on it (`cg.Tile.sync`) |
