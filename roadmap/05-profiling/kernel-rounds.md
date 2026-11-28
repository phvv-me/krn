## [ ] Kernel rounds: krn faster than the four competitors, four examples at a time {#kernel-rounds}
Refs: coverage-program.md, benchmarks.md, ../20-foundation-kernels/winning-patterns.md

Owner, 2026-11-24: "Let's build our own krn versions and improve all kernels, selecting 4 examples at a time to be
worked on and improved iteratively." Every folder has torch, torch.compile, Triton and Helion (#coverage-program); a
round makes krn's versions of four of them correct and faster, by the compiler where the cause is general.

### The tool
`mb run kbench run <examples> --on <hosts> --languages ... [--size small,kb] [--set n=4096] [--seed 7] [--profile]`
(`kbench.run`, settings in `krn/krn.py/kbench.toml`): one mb job a host, each environment's languages one after another
on the card `kbench.toml` names, rows into `tmp/bench/runs/<UTC time>-<host>/` through the lake, and a table of each
row's steady time and its ratio to the fastest correct competitor. A round's evidence is that table on the RTX 4090 and
the RTX 5080, then a campaign (`mb run kbench campaign submit <plan> --on ...`) for the BEST verdict.

### A round
1. Baseline: the four examples, krn and the four competitors, on the RTX 4090 and the RTX 5080.
2. Profile krn against the fastest competitor (`--profile`, ncu where the profile is not enough): the launch shape, the
   memory traffic, what serializes.
3. At most two krn versions a folder (plain and scheduled, #bench-warm); a cause shared by other folders is fixed in the
   compiler or the library, never in one file (general kernels only).
4. Measure with `kbench run`; a version counts when it is `correct` everywhere and its steady time is at most the best
   competitor's on both cards, then BEST over a campaign confirms it.
5. A Haiku critic reviews the round; findings are fixed before the next round starts.

### Choosing the next four
The rule, stated before any number is read: among the folders whose krn version is `correct` at small, the largest
ratio of krn's steady time to the fastest competitor's at the timed size (a timeout counts as the largest), weighted by
how many folders share the cause the profile names; one folder a family where several tie, so a round's fixes spread.

### Round 1: mean, matrix-vector, convolution, histogram (opened 2026-11-24)
The four by the rule: L1_048 mean over rows (the serial row reduction behind the norm, loss and matrix-vector
timeouts), L1_004 matrix-vector, L1_050 conv2d (the dense convolutions all time out) and GM_03 histogram (the largest
finite ratio). Baseline on the RTX 4090 (`tmp/bench/runs/20261124T091713Z-pedro-cvlab`, steady µs at kb, the fastest
competitor first):

| Folder | Fastest competitor | krn at kb | krn at small, × best |
|---|---|---|---|
| L1_048 mean | torch.compile 9058 | timeout (3 s run) | 9.25 |
| L1_004 matrix-vector | torch.compile 8979 | timeout (3 s run) | 1.23 |
| L1_050 conv2d | Triton 2141 | timeout (3 s run) | 1.60 |
| GM_03 histogram | Triton 24.4 | 3579 (146.9 ×) | 3.17 |

Round 1 work, RTX 5080 (silo) while the full baseline ran on the RTX 4090, steady µs at the timed size (mid on silo):
- L1_048 mean: the launch was `Items(batch)`, 128 threads for 128 x 4095 outputs, each summing 16.8 million values in
  series; with the launch inferred from the loop, one item an output, krn takes 1205 against Triton's 1186 (1.02 x).
  Comparable.
- L1_004 matrix-vector, L1_038 L1 norm, L1_039 L2 norm: one thread a long row read addresses a row apart across a
  warp, never coalesced. One block a row, the lanes striding along it and `cg.this_thread_block().reduce` joining
  them, gives 1.05 x (matrix-vector); the norms reached 1.36 x with 512 lanes and 1.01 x with 1024, since two blocks
  an SM keep the rows the second pass reads again inside the 64 MB L2 (336 blocks of 256 KB rows did not). Comparable.
- L1_036 RMS norm: one thread a position of the problem's own NCHW layout, the features H x W apart, in place of a
  host-side transpose and a row a thread: 2.0 x to 1.26 x. Helion reads each value once; krn reads twice. Open.
- GM_03 histogram: a shared-memory histogram a block and one global add a bin a block, in place of one global atomic a
  code: 147 x to 2.18 x (58 against 27). A copy of the bins a warp changed nothing; the loads bind it (one 4-byte code
  a thread, about 1.1 TB/s, against Triton's vector loads). Open.
- L1_050 conv2d: a direct convolution, one thread an output with runtime loop bounds and a bounds test a tap; the
  competitors run an implicit GEMM. Moved to round 2 with the nine other dense convolutions, by the tile matmul.

### The count, 2026-11-24 (night)
Owner, 2026-11-24: "Let's try to have 100 examples with krn comparable to the fastest, running 4 at a time." The rule,
set before reading numbers: krn's steady time at most 1.10 times the fastest correct competitor's at the timed size on
the RTX 4090, at every number type the folder runs, and krn `correct` at every size (`kbench.run._score`).
- Full baseline (`tmp/bench/runs/20261124T094226Z-pedro-cvlab`, 169 folders, about 4.5 h): 42 of 167.
- Confirmed on the RTX 4090 since: L1_004, L1_033, L1_034, L1_038, L1_039, L1_090, L1_091, L1_092, L1_098, L1_099,
  and the MSE, Huber and hinge losses once their kb rows were checked: 55.
- Patterns that moved them: the launch was one item a row (L1_048); one thread a long row read across a warp (block a
  row, lanes striding, a block reduction: matrix-vector, norms, triplet); an atomic a row on one address (persistent
  blocks, one atomic a block: triplet, cross entropy); a serial row scan (L1_089's block scan: cumsum variants,
  cumprod); two block reductions a short row (a warp a row: cross entropy); a long serial f32 sum read `loose` (Kahan:
  L1_047); 336 resident 256 KB rows overran L2 (1024 lanes: norms).
- kbench changes the count needed: the whole-output check now runs whenever it fits (an eighth of the machine's memory,
  2 to 8 GiB), a `[check] mean = true` loss is checked on chunks of rows past it, exact folders check the sign of zero,
  a `[check]` naming an axis other than the output's leading one is refused, and the table scores every number type.
- Open levers: krn's host launch costs 5.45 us against eager torch's 2.9 (about 80 Python calls a launch), which bars
  launch-bound folders where torch is one kernel (N4, N5); the one-item-an-output dimension reductions run 1.16 to 1.28
  times torch.compile at kb on the RTX 4090 but 1.02 to 1.06 on the RTX 5080 (last wave of long threads); the float32
  tile matmul (14 matmul folders) and the implicit-GEMM convolutions (30) need compiler work; R1's `Tensor.cumsum` is
  154 times torch.
- Later the same night: 64 of 167 on the RTX 4090 (each folder's rows from the latest run that has it): A1, C2, F4,
  F5 wrap, F9 fp4, H1, N2 directed (feature folders now timed, krn 0.50 to 1.08), L1_093, L1_095 joined. GELU's
  tile form is comparable at every type; a scalar rewrite lost 1.3 to 2.2 times on the narrow types and was undone.
  Next by the rule: the launch-bound feature folders at 1.15 to 1.48 (krn's launch path), the six dimension
  reductions at 1.16 to 1.28 on the RTX 4090 (three schedules tried; the compiler's index arithmetic and scalar loads
  bind them), GM_03 (1.26), L1_036 (1.11), then the matmul and convolution families (compiler work).

### Lever 1: the host launch path (2026-11-25)
Owner, 2026-11-24: "lets launch 1 until we find a general and consistent solution for this, maybe reusing tools and
libs." A repeated launch cost 5.4 us of host time on the RTX 4090's machine and 5.6 to 5.9 on silo's, against 2.3 to
2.9 for eager torch: about 80 Python calls through placement, the match, the replay, a prepared start that writes the
pointer slots under a lock, and `cuda.core`'s launch.
- The hot launch (`launcher.Hot`): a call that passes the very objects of the call it was made from (each tensor the
  same object, held by weak reference, each other value equal), in the same context (launch stream, device scope,
  settings snapshot, discovery generation, operation tables, no graph recording), queues a launch pinned to those
  tensors (`Prepared.pin`): C values of its own that hold the pointers, the driver's eleven arguments built once, and
  one `cuLaunchKernel` through cuda-bindings (`PinnedCall`). It keeps a start's bookkeeping: the quarantine refusal,
  the producer mark and the hold until a marker. It is built after a repeat that matched exactly, or once the same
  objects arrive twice in a row; a launch that can fail (an error buffer a start), a cluster launch and an empty grid
  get none, and while a profiling session collects launches the pinned launch starts the prepared one in its span.
- Every launch gains: the stamp test, the producer mark and the hold make no generator for the common case, and the
  hold says whether a marker is due under its one lock (`Keeper.keep`).
- A settings scope entered again is the same snapshot: `configure` keeps the snapshot it made of a snapshot for the
  same changes (64 of them), since every launch cache compares snapshots by identity. N3 times
  `with configure(reproducibility=...)` around each launch; that call took 31.9 us (5.5 to build the snapshot, the
  rest a slow path through every cache) and now takes 3.9 on silo.
- A graph replay records no marker unless `submit` asks for one (`RecordedGraph`, which the CUDA and Metal replays now
  share instead of two copies), and a stream reads its driver handle once (`CoreStream.handle` cost 0.28 us a read
  through `cuda.core`).
- Fixed on the way: `replay_of` ignored `_similar`, so a call after alternating tensors was placed again each time
  (24 us a call on the RTX 4090).
- Host microseconds a call, timed in batches of 256 between drains so a full queue never throttles the host, before
  and after, against eager torch:

  | machine | call | krn before | krn now | torch |
  | --- | --- | --- | --- | --- |
  | RTX 4090's | one launch, 1024 floats | 6.07 | 2.44 | 2.35 |
  | RTX 4090's | a two-kernel graph replay | 6.84 | 2.27 | 1.31 |
  | RTX 4090's | the same two kernels launched | 11.7 | 4.9 | |
  | silo | one launch, 1024 floats | 5.6 to 5.9 | 2.35 to 2.41 | 2.32 |
  | silo | a two-kernel graph replay | 6.9 to 7.4 | 2.1 to 2.2 | 1.3 |

  Of krn's 2.44 us on the RTX 4090's machine, 1.07 is `cuLaunchKernel` itself.
- kbench on the RTX 4090 (`tmp/bench/runs/20261124T224139Z-pedro-cvlab` and `20261124T230329Z-pedro-cvlab`, every
  language): F1 to F3, F7, F9, N2 and P1 run at 0.32 to 0.85 times the fastest competitor (1.41 to 2.25 before), G2
  at 1.05 (1.34), N4 at 1.06; the count is 75 of 167 (66 before the lever). N5 (1.11) is the kernel, not the launch:
  1M floats stay in L2, so both sides run at the card's pace, and krn's precise `sin` is slower than torch's.
- N3 (1.34) stays out by its own call: kbench times the call after the setup body returns, so the reproducibility
  scope sits inside the timed call (0.6 us), with a `Tiles` built and compared (0.25 us) and a reduction torch runs as
  one `sum`.
- The hardware suite (math table aside, which has its own gate) fails the same 11 tests on the RTX 4090 with the code
  before the launch work as after it, and the same on the RTX 5080: capability and refusal tables that lack the card,
  the e8m0 saturation, exp's route to `fast.exp` (`test_touched`, `test_operation_forms[exp]`) and the graph capture
  across threads. On the M4 Pro six fail, five of that set and k0, before and after. None is
  the launch path's; they are open on their own. A suite runs from a frozen copy of the tree: a registered body
  refuses its capture once any source it reaches is edited, so editing during a run failed 200 Metal tests.
- Next: the dimension reductions and pooling (1.15 to 1.30), GM_03 and E2_gamma, then the matmul and convolution
  families: schedules and codegen, not launches.

### Lever 1 on the Apple GPU (2026-11-25)
Owner, 2026-11-25: "We need to ensure this for several examples and on Mac too." A repeated launch cost 25 us on the
M4 Pro against 1.5 to 1.7 for torch's MPS: each launch made, encoded and committed a command buffer of its own (14 us),
and a prepared start rebuilt its dispatch twice (2.4 us).
- The device keeps one open command buffer (`CommandBatch` in `runtime/metal_backend.py`) whose serial compute encoder
  takes every stream's dispatches in launch order, binding only what the encoder does not hold yet. It is committed
  when something must follow it: a marker (the open buffer is the marker), a wait on one of its launches, a graph
  replay, a launch that prints or is profiled (each takes a buffer of its own), or 64 dispatches. Of 8 to 256, 64 gave
  the lowest drained time a launch of 1024 floats (3.58 us). All streams share the device's one queue, so the batch is
  the device's, not a stream's.
- Metal has the hot launch too: `PreparedDispatch.pin` binds the dispatch to the call's buffers once, and each repeat
  appends it (`PinnedDispatch`).
- A repeated launch now takes 3.1 us of host time, of which 0.8 to 0.9 is PyObjC's `dispatchThreadgroups` call alone.
- The M4 Pro's hardware suite fails the same six tests as before (each checked against the code before the launch
  work), and N2's rounding modes give a zero of the wrong sign on the Apple GPU with the old code as with the new.
- kbench sized a steady batch from the warm call, which waits in a synchronize of its own: about 130 us on the Apple
  GPU, so a batch made 8 launches and timed mostly the synchronize, for every language. A batch now doubles its calls
  from one until it lasts `batch_seconds` (`Protocol._batch_calls`), which the protocol always said it should. Mac runs
  keep the Apple GPU only (`[hosts.PedronoMac-mini] places`), since krn also lists the CPU, whose items failed the
  placement check.
- The 15 launch-bound folders under the corrected protocol, every language each card runs (runs
  `20261125T000330Z-pedro-cvlab`, the latest silo run and the latest Mac run of 2026-11-25):

  | card | comparable | krn at kb, against the fastest | out, and why |
  | --- | --- | --- | --- |
  | RTX 4090 | 14 of 15 | F, N2, P1 0.34 to 0.80; N4 1.00, N5 1.01, G2 1.05 | N3 1.48: its scope inside the timed call |
  | RTX 5080 | 12 of 15 | F, N2, P1 0.35 to 0.83; N4 1.09 | G2 1.33, N5 1.25: kernel time at 1M floats; N3 1.34 |
  | M4 Pro | 9 of 15 | F, P1 0.21 to 0.70 against torch.compile or torch (MPS) | N3 5.9, N4 1.45, N5 1.65: the kernels; F7 words: refused on Metal; N2: zero sign |

  At its small size G2 replays as fast as Triton on the RTX 5080 (4.10 us against 4.11); at kb Triton's kernels do
  1024 elements a program with vector loads, where krn's `items` loop does one a thread. N3's call takes 6.0 us of
  host time on the M4 Pro, so its 26.9 is the repeatable row sum on the GPU. The RTX 4090's count is 76 of 167.
