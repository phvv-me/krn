## [ ] Every example against four competitors {#coverage-program}
Depends: #bench-warm, #short-forms
Refs: bench-examples.md, bench-languages.md, ../20-foundation-kernels/winning-patterns.md

Owner, 2026-11-24: "we need to refactor the architecture, introduce newer patterns, look into the other examples and build solutions for all of them. Each example must have at least 4 solutions from the competitors and 1 or 2 krn solutions." Decided the same day: the four are torch (eager), torch.compile, Triton and Helion; the harness is refactored first, then the krn compiler; the work runs one family at a time with three agents, each batch verified on a GPU and reviewed before the next.

### Where it starts, 2026-11-24
169 example folders, each with a krn version. 34 have four or more competitor versions, mostly library calls (numpy 155, torch 135, CuPy 37, JAX 35, MLX 33); written-kernel competitors (Triton, Helion, CuTe and the rest) exist in 8. 13 folders have none. The four fixed competitors need about 520 new versions, about 160 of them written Triton.

### The rule of the four
Every example gets `_torch.py`, `torch_compile` (derived, below), `_triton.py` and `_helion.py`, each the best its language does, citing the reference it follows. Where a language cannot express an example (a cluster's distributed shared memory in Triton, a rounding mode torch does not expose), the version raises a named refusal that says what the language lacks, and that row counts as the competitor's answer; a contrived version that measures something else never does. Existing extra languages stay. krn keeps one or two versions (`_krn.py`, `_krn_library.py`; #short-forms).

### H. The harness first
1. **H1, derived versions** (built 2026-11-24). `torch_compile` is the torch version with its benched callable compiled (`mode="max-autotune-no-cudagraphs"`, `dynamic=False`): kbench derives it from `_torch.py`, so no file repeats it and its tokens are torch's plus the compile. The eight `_torch_compile.py` files go.
2. **H2, the number types in one place** (built 2026-11-24: `kbench.tensors`; the five multi-type examples and the 128 `_best_device` copies moved onto it; the Triton fp4 helpers still repeat in-kernel). The device placement and the bf16, fp8 and fp4 codecs every torch-based version repeats (a 60-line `Codec` in each torch file, the `NUMPY`/`_device`/`_numpy` plumbing in each Triton file) move into kbench, so a version holds only its algorithm and the token counts compare algorithms, as krn's own `tensor()` already allows.
3. **H3, the check loop as a tool.** Served for now by a session script over the three cards (`HOST=pedro-cvlab|crimson|silo`); its permanent home is a mainboard verb that runs a command against a host's mirror.
   Its aim: One command checks one example's languages on one owned card (RTX 4090, RTX 3090 GPU 1, RTX 5080) and prints status, error and steady time per row, so every agent and every change gets the same quick check.
4. **H4, a template per family.** One short page per family (the reference each language follows, the sizes, the number types, the pitfalls found) so a new version costs minutes: [elementwise](families/elementwise.md), [reductions](families/reductions.md), [scans](families/scans.md), [norms](families/norms.md), [losses and pooling](families/losses-pooling.md), [matmul](families/matmul.md), [convolution](families/convolution.md).
5. **H5, checks of whole-tensor statistics at the timed size** (open). A folder whose statistic spans the whole batch or tensor (L1_033 batch norm, L1_037 Frobenius) has no sampled check, since a reference over sampled rows computes another statistic, and its whole-output float64 check exceeds kbench's memory budget at the timed size: every language's row there reads `timed`, so no language ranks in those cells. The fix is a streamed reference: the statistic accumulated in float64 over chunks, then the output compared chunk by chunk.

### F. The families, in this order
| Family | Folders | Note |
|---|---|---|
| elementwise | ~46: E1, E2, L1 activations, mingpt gelu, GM vector add, grayscale | mechanical; Triton and Helion through libdevice |
| reductions | 7 | |
| scans | 7 | |
| norms | 10 | split rows where rows are few and long |
| losses | 6 | |
| pooling | 6 | |
| matmul | 16 | tensor cores; krn trails cuBLAS in every cell today |
| convolution | ~37 | implicit GEMM in Triton and Helion |
| attention | 1 | flash attention as the Triton reference |
| krn's feature series | ~30: A, C, F, G, GM, H, M, N, P, R, S, U | many need named refusals |

Each family: three agents, each on its own card, write the missing versions; every row must be `correct` (or a named refusal) on its card; I rerun the batch and review the code before the next family. The krn versions of the family are checked in the same pass, and a krn version that is wrong or loose is fixed then.

### Progress, 2026-11-24
All 169 folders have torch, Triton and Helion (torch.compile derived), against 8 in the morning of 2026-11-24: elementwise (42), reductions (6 new), scans (6), norms (8), losses and pooling (12), matmul (16), convolution (36: depthwise and pointwise 9, dense 10, transposed 17), attention, histogram and transpose (3), and the krn feature series (32: numerics 19, mechanisms 13, by [features](families/features.md), where a competitor uses its own form of the folder's mechanism where it has one and its plain idiom otherwise, and says which). Each batch was rerun on a card other than or beside the agent's and reviewed by a Haiku critic (the numerics review is the last open); every row is `correct` apart from torch's own accuracy failures and the compile and run limits below, and no competitor is refused where its language can compute the output.

Found on the way:
- krn versions not correct or too slow: E1 exp (about 12 ulp at x = 20) and log, E2 gammaln at small; L1_048 mean and L1_038, L1_039 L1 and L2 norm time out at mid (one item per row, the reduction serial); the E2 special functions run 7 to 27 times Triton at kb; R1's krn version calls no `bench`, so it is untimed.
- torch's own accuracy: `torch.special.ndtr` returns 0 below about -6 in float32 on CPU and CUDA (an upstream candidate, after a tracker search and an independent repro); CUDA's `lgammaf` misses E2_gammaln's band by 5%; torch's float32 cumsum is `loose` at L1_089 kb.
- Triton's autotuner now keeps its choice on disk (`TRITON_CACHE_AUTOTUNING`, set by kbench), so a campaign's first round tunes once and the recorded rounds meet the 10 s compile bound.
- Nested bounds pause rather than race: a compile bound inside the body bound suspends the body's alarm and watchdog, and the body resumes with the time it had left; the cleanup holds the alarm signal off, so an alarm at the bound's end can no longer leave a stale watchdog behind (critic 3).
- The compile bound now covers the first call alone (for Mojo and Julia, the child's build and start), as the owner set it: it had covered the whole body, so moving a large input and checking a large output in float64 counted as compile, and every language, eager torch included, timed out at L1_011. The body is bounded by the item timeout.
- The float32 GEMM folders' `atol` of 1e-5 failed cuBLAS itself at kb: a dot product of K signed terms rounds at the running sum's magnitude, so its error grows near K eps / 4. atol is now 4 K 2^-24 at the folder's largest K (L1_001 to L1_016), which admits correctly rounded float32 and still fails a TF32 product wherever K is below about 2^17.
- E2_ndtr's torch and torch.compile rows fail its rtol of 5e-6 at small and kb on the RTX 5080 (absolute error near 5e-8 in the deep tail): torch's own float32 `ndtr`, the same defect as above, so the band stays and the rows fail, as at L1_089.
- The Haiku critics' 11 findings on the first 70 folders are fixed and rerun on the RTX 5080 (2026-11-24): the Helion elementwise tile is [512] with 8 warps in all 28 files, chosen by a sweep of 512 to 16384 blocks with 4 or 8 warps and the rule "fastest, a tie within 1% going to the smaller block" (every configuration within 1.6% at the timed size); GM_02's Helion scan is three kernels as its Triton is; every cited Triton and Helion path is pinned to `v3.9.0` and `v1.6.0`; the KernelBench folders cite revision 423217d9.
- Dense convolutions (10 folders, RTX 4090): torch.compile, Triton and Helion `correct` wherever they finish; Triton and Helion lead torch by 1.4 to 1.8 times on the 3-D convolutions (054, 059, 060, 066), torch leads on the large 2-D planes (055, 063). Two folders' float64 references were the bottleneck, not the card: L1_055's single einsum over strided windows ran unblocked, 35 s an image at kb, and is now a sum over kernel taps of BLAS products (1.2 s, equal to 5e-14), and critic 3 found the same cost in the rest (L1_056 at 18 s an image would pass the campaign's 120 s test timeout in setup; the per-tap forms lacked `optimize=True`), so all ten references are BLAS per tap and match torch's float64 convolution to 3e-13; L1_063's eight checked images in float64 passed the host's 62 GB and were killed, so it checks two, the first and the last. torch's cuDNN path ran float32 convolutions in TF32 until `kbench.tensors` set them to IEEE, and torch failed 050, 054 and 066 at 4e-3 to 1e-2 before it.
- Transposed convolutions (17 folders, RTX 3090, three rerun on the RTX 4090): every finished row `correct`; gather-based implicit GEMM with no atomics. Triton and Helion lead torch 1.3 to 5 times on most 3-D and grouped ones; torch leads where cuDNN uses an algorithm of fewer FLOPs than a direct GEMM (about 40 TFLOP/s equivalent at L1_069 on the 3090). At L1_072 kb torch takes 17.4 ms on the RTX 4090 against 4.6 ms on the 3090 and 0.54 ms for Helion; `cudnn.benchmark` does not change it (17.35 ms, cuDNN 9.27), so no faster IEEE float32 algorithm exists there and the torch row is fair. Five folders (057, 061, 064, 068, 070) time out at kb on the 3090 for every language under the 3 s run bound (about 24 ms a call); they are reported at mid.
- GM_03 and GM_07 could never pass at their timed size in any language: their `[check]` tables sampled an axis that is not the output's leading one (the histogram's codes, the transpose's input rows). The tables are gone, so the whole output is checked, and kbench now refuses such a table by name (`Data.check`: the output's leading axis must have the sampled axis's length and the checked rows the reference's shape) instead of an IndexError. A CPU audit of every folder's sampled check against its full reference found no other.
- krn rows run in the krn environment only: the bench environment carries libNVVM 13.2 (`nvidia-nvvm` 13.2.86, through torch's cu132 build), which refuses krn's `-nvvm-latest` option on every card, and the krn environment carries 13.5.37, which takes it. In the krn environment 11 of 13 mechanism folders are `correct` on the RTX 5080; on the RTX 4090 krn is `correct` but slow at GM_03 (3.57 ms against Triton's 24 µs, about 150 times) and GM_07 (444 µs against 148 µs, 3 times), times out at L1_097 mid (its unfused three-launch form), and its H1, P1 and C1 versions are checked but untimed (they call no `bench`); C1 partial votes fails its own check (max error 6.35e4); C4's `_krn.py` passes a 2-D array where its kernel takes a vector.
- Feature folders (critic 3 on the mechanism lane): A1's bins were the high byte of patterns that arrive in order, so each bin's adds came from one block and nothing collided across blocks; A1 now bins by the low byte, every block reaching every bin, and every version stays `correct` on the RTX 4090, krn included (steady µs at kb: torch 43, torch.compile 67, Triton 61, Helion 295; krn untimed); Triton's cost rose from 14 µs as its 64 programs' bin adds now contend. Eight mechanism folders have only a small size, so their rows are correctness evidence, not timings; A1, G2, H1, P1 and U1 are timed but launch-bound (65536 items), where eager torch's chains of a dozen kernels a round lose to one fused kernel by launch count, which the leaderboard's launch-bound regime reports apart. M3's descriptor TMA stands in for the folder's descriptor-free bulk copy and lowers to TMA only on sm_90 and newer. A partial-mask vote is not issued in Triton because every lane runs inline PTX and `vote.sync` is undefined for a thread outside its mask; the full-warp ballot masked after is the same value.
- kbench's checks (critic 3 on the numerics lane): a `[check]` table sampled 8 rows even where the whole output fit the 2 GiB budget, so N4 and N5 checked 8 of 1,048,576 elements at kb, and 122 of 145 folders with a table took the default. Now every size class checks the whole output while it fits, and a table only samples past the budget; the 198 references that move to a whole check take at most 17 s (L1_060 kb). An exact tolerance (rtol and atol zero) now also requires the sign of every zero, which `allclose` ignored, so the N2 references give IEEE's signs of zero (ceil(-0.5) is -0.0; an exact zero sum rounded down is -0.0) and F1's decodes the -0 pattern to -0.0 (a Fraction has none), and N2's torch version, which emulates directed rounding from round to nearest, now rounds an exact zero sum down to -0.0. Rerun of the 35 exact folders, N4, N5 and three newly whole-checked folders on the RTX 4090 and 3090: every competitor row `correct` apart from E2_ndtr's torch rows. krn under the same checks on the RTX 4090 (37 folders): `correct` apart from C1 partial votes (fails its check), C4, M2 and M3 (named refusals: sm_89 has no clusters or expect-tx mbarriers) and the types F6 and F8 skip by name; its N4 and N5 rows read `loose` only because `_krn.py` passed a float64 copy, so the band counted float64 spacings, and now pass float32 and read `correct`. N4 and N5 gain a 4 ULP band, so a sine thousands of ULP off near zero reads `loose` under their absolute tolerance.
- Logged from the numerics review: N4's `_krn.py` asserts no CPU bound though krn states one; N2's toward-zero torch path and libdevice's flush of subnormal directed results differ from the reference only on inputs the folder does not draw; N3's repeatability is three launches of one kernel; F6's krn version checks only the 8-bit widths; F7_packed_quads covers 65536 words, not the pair space.
- torch.compile with max-autotune exceeds the 10 s compile bound at kb in nine matmul folders on a cold cache, and passes with the first round's lifted bound: the campaign's unrecorded first round covers it.
- Many elementwise folders have no `ulp` band, so their rows cannot read `loose`: a band pass at mid on the RTX 4090 and the M4 Pro sets them by the folders' stated rule.

### Mac languages: MLX, Mojo and Julia (opened 2026-11-25)
Owner, 2026-11-25: "For Mac, we must add MLX and mojo and Julia for all examples!" On the Mac the competitors were torch
(MPS) and torch.compile alone, since Triton and Helion need CUDA. The rule of the four holds: each version is the best
its language does, or a named refusal that says what the language lacks.
- MLX is a library language. A version calls MLX's operations only, never `mx.fast.metal_kernel` (that takes Metal
  Shading Language, which we never write), and queues its work with `mx.async_eval`; kbench waits on MLX's own stream
  (the `MLX` clock, `Host.mlx_synchronize`), as it waits on torch's MPS queue. Before that, kbench had no MLX wait and
  each version blocked in `mx.eval`, so every MLX row timed a synchronize (118 to 128 us a call on softmax and gelu,
  now 28 to 30). A graph of many elementwise steps is compiled with `mx.compile`, which fuses it into one kernel MLX
  generates (H1 1123 to 163 us, P1 1812 to 556); where MLX's fusion stops (a bitcast view, a few dozen constants) the
  form is changed until it fuses, since a 67M-element E2 call must stay inside the 3 s run bound. Convolutions take
  MLX's channels-last layout, laid out outside the timed call, and MLX's grouped convolutions in 1D and 2D only, so the
  grouped 3D transposed folders run one convolution a group. The special functions MLX lacks are written from
  published forms (FreeBSD msun's or Numerical Recipes' erfc, the Abramowitz and Stegun Bessel polynomials, a
  branch-free shift for digamma and lgamma). M1 float64 refuses by name (no float64 on the Apple GPU).
- Mojo and Julia are kernel languages, each version its own GPU kernels through kbench's child contract (inputs as
  raw float32 in `in/`, one float32 output in `out/`), and portable: Mojo through `max.gpu`, Julia through Metal.jl on
  the Mac and CUDA.jl on Linux. Two Haiku lanes write them a family at a time from briefs, each row `correct` on the
  M4 Pro before the next family.
- kbench changes: the MLX clock; a foreign child's input staging no longer counts against the compile bound (the
  build and the first call do), since a 4 GiB input took longer to load than any compile; and the steady batch is sized
  by its own time (`Protocol._batch_calls`), not by a synced warm call.
- Found on the way: the Apple GPU flushes float32 subnormals for torch's MPS kernels and MLX alike (F4 fails its exact
  check in both; the torch version's note that MPS keeps them is wrong on the M4 Pro). MLX's negation keeps a float16
  NaN's sign. Under `mx.compile` the fused kernel loses the sign of an exact zero sum, so N2 directed stays uncompiled.
  MLX passes N2's rounding modes, which krn fails on Metal.
- MLX's compile fuses a graph into one kernel only up to depth 11 and 24 input arrays (`max_compile_depth`,
  `max_compile_arrays` in mlx/compile.cpp, where every scalar constant is an input); past either it cuts the graph
  into several kernels with a full-size intermediate at each cut. A critic found the E2 special functions 3.5 to 7
  times slower than Mojo and Julia at kb for that reason (Horner chains of 7 to 10 coefficients). Rewritten with
  Estrin polynomials (a tree of depth log2 of the degree), the sign carried by a factor in place of a final select, and
  where the graph is still too deep or holds too many constants, two compiled stages with one intermediate: digamma
  12161 to 2421 us, gammaln 12335 to 2407, i0 17775 to 2447, i0e 17777 to 2404, i1 19398 to 2451, erfc 18216 to 5805,
  ndtr 20040 to 5641, j0 and j1 from over the 3 s run bound to 6051 and 6152 (Mojo 13417 and 13345), gamma 5191 to
  4052 (pairwise Lanczos sum), tan 5192 to 2437 (sin / cos fused in place of `mx.tan`), each `correct`.
- Four Haiku agents review and fix the versions (owner, 2026-11-25: "use 4 haiku subagents to do and cross check and
  critic each other"): read-only critics take a chunk of folders across MLX, Mojo and Julia against `_torch.py` and
  each other (checks C1 to C7: own kernels, the whole work in the timed call, general semantics, contract, no C,
  comments, speed), and two fixers take the confirmed findings. No critic found a major defect in the 135 non-feature
  folders' current behavior. The real ones: Mojo's `Int32` element counts wrap past 2^31 at `[grid]` sizes; Mojo's
  pooling and diagonal kernels divide 64-bit indices per element (3 to 4x slower than Julia); every Mojo and Julia
  matmul is a naive 16 x 16 tile (over the 3 s bound at mid where MLX takes 3 to 8 ms) and every convolution reads its
  taps from device memory with no threadgroup tile; Julia's L1_012 lacks `@inbounds` (9.9x MLX); L1_098's Mojo and
  Julia versions timed a normalization torch does in setup.
- State, 2026-11-25 (evening): every one of the 169 folders has an MLX, a Mojo and a Julia version, or a named
  refusal (M1 f64 in all three: no float64 on the Apple GPU). The final sweep on a quiet M4 Pro (one kbench session a
  folder, small, 2026-11-25 09:25 to 10:20 UTC) reads 167 `correct` in each language. The one other row is F4, which
  fails in every language on the flush. The fixes the critics found are in, and each fixer's work
  was cross-checked by a second critic, with no major defect left.
- Apple's 8 x 8 simdgroup matrix instructions, MLX's own path to speed, now carry the Mojo and Julia matmuls and
  convolutions. Julia reaches them through Metal.jl's `simdgroup_load`, `simdgroup_multiply_accumulate` and
  `simdgroup_store`. Mojo reaches them through `external_call` of the AIR intrinsics
  (`air.simdgroup_matrix_8x8_multiply_accumulate.v64f32...`, the loads `.p1f32` for device and `.p3f32` for threadgroup
  memory), with each pointer cast to the global address space (without it the Metal linker segfaults), and a
  compile-time dispatch on `get_gpu_target().is_apple_gpu()`, since `std.sys.is_apple_gpu()` reads False on the host.
  The other branch keeps a 64 x 64 register tile. Every Mojo version ran at small on pedro-cvlab's RTX 4090 (copied
  there by rsync while the lake is down): 162 `correct`, L1_088 `loose`, and 5 failing on Mojo's math library on NVIDIA
  (sin and cos 9.6e-6 against 5e-7, log and log2 8.4e-7 and 9.6e-7 against rtol 5e-7, and N5). F4 passes there,
  since the card keeps subnormals. The Julia versions' CUDA branches are not run yet: the host has no `julia`
  environment (`mb run --env julia julia-setup`, then `kbench-drivers-instantiate`).
- Matmul family at mid: both languages are within 1% of each other, at 1.1 to 1.8x MLX. The triangular ones beat MLX
  (2.95 against 3.59 ms).
- Convolutions: an implicit GEMM, with a reduction table built in setup, the gather staged in threadgroup memory and
  simdgroup fragments:
  - The 3D folders beat MLX at mid. L1_060 and L1_066 run in 7.4 to 9.3 ms against 18.
  - The 1D folders run at 1.4 to 2.2x MLX.
  - The transposed folders split the output by stride phase into dense GEMMs and complete at mid at 2 to 2.6x MLX
    (L1_075 beats it). L1_081 is the outlier at 8x MLX.
  - L1_073 overruns at mid for an unexplained reason, while L1_072, on the same template, completes.
- The 3 s run bound (`Protocol.run_seconds`) leaves the large folders untimed on the M4 Pro for every language: torch
  and MLX overrun it at kb on L1_002 (137 GFLOP a call) and L1_048 (8.6 GB read a call) as the Mojo versions do, since
  the series makes about 125 calls and the Mac's memory moves about 270 GB/s. Their correctness is checked at small
  and mid, where the check runs before the series. Whether the bound should scale with a call's time, or the Mac's
  timed size drop to the largest that fits it, is the owner's decision.
- kbench: a foreign version may write its output in another NumPy dtype, named before `.bin` (`y.int32.bin`), for
  values float32 cannot hold (R1's int32 sums past 2^24, H1's and P1's 32-bit hashes); work folders carry their run's
  process id and a new run removes those of dead runs (24 of them had filled the disk to 154 MiB free), and staging
  refuses below 30 GiB free. An input of another declared dtype is also staged in its own type
  (`in/<name>.<dtype>.bin`), for integer codes past 2^24. A foreign child starts in its own process group, which is
  killed when it has not quit 30 s after `quit` (a child inside an overrun kb call read `quit` only after it and kept
  the GPU busy for minutes). The first call's bound now reads "exceeded 10 s in the first call", since it covers that
  call's run as well as its compile.

### C. The compiler after the harness
W3 (argument facts in the specialization key, vector access as a pass) and W5 (reductions and scans compiled to the split form), measured on the short forms (#short-forms) and on the families as they land.
