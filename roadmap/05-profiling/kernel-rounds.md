## [ ] Kernel rounds: krn faster than the four competitors, four examples at a time {#kernel-rounds}
Refs: coverage-program.md, benchmarks.md, ../20-foundation-kernels/winning-patterns.md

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

### The count, 2026-11-24 (night)
Owner, 2026-11-24: "Let's try to have 100 examples with krn comparable to the fastest, running 4 at a time." The rule,
set before reading numbers: krn's steady time at most 1.10 times the fastest correct competitor's at the timed size on
the RTX 4090, at every number type the folder runs, and krn `correct` at every size (`kbench.run._score`).
- Full baseline (`tmp/bench/runs/20261124T094226Z-pedro-cvlab`, 169 folders, about 4.5 h): 42 of 167.
- Confirmed on the RTX 4090 since: L1_004, L1_033, L1_034, L1_038, L1_039, L1_090, L1_091, L1_092, L1_098, L1_099,
  and the MSE, Huber and hinge losses once their kb rows were checked: 55.
- Patterns that moved them: the launch was one item a row (L1_048); one thread a long row read across a warp (block a

### Lever 1: the host launch path (2026-11-25)
Owner, 2026-11-24: "lets launch 1 until we find a general and consistent solution for this, maybe reusing tools and
libs." A repeated launch cost 5.4 us of host time on the RTX 4090's machine and 5.6 to 5.9 on silo's, against 2.3 to
2.9 for eager torch: about 80 Python calls through placement, the match, the replay, a prepared start that writes the
pointer slots under a lock, and `cuda.core`'s launch.
- The hot launch (`launcher.Hot`): a call that passes the very objects of the call it was made from (each tensor the
  same object, held by weak reference, each other value equal), in the same context (launch stream, device scope,
  settings snapshot, discovery generation, operation tables, no graph recording), queues a launch pinned to those

### Lever 1 on the Apple GPU (2026-11-25)
Owner, 2026-11-25: "We need to ensure this for several examples and on Mac too." A repeated launch cost 25 us on the
M4 Pro against 1.5 to 1.7 for torch's MPS: each launch made, encoded and committed a command buffer of its own (14 us),
and a prepared start rebuilt its dispatch twice (2.4 us).
- The device keeps one open command buffer (`CommandBatch` in `runtime/metal_backend.py`) whose serial compute encoder
  takes every stream's dispatches in launch order, binding only what the encoder does not hold yet. It is committed
  when something must follow it: a marker (the open buffer is the marker), a wait on one of its launches, a graph
  replay, a launch that prints or is profiled (each takes a buffer of its own), or 64 dispatches. Of 8 to 256, 64 gave
