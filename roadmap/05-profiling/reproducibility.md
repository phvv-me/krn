## [~] Record and replay {#reproducibility}
Owner, 2026-11-28: "if you check our CVPR paper, you will notice what truly matters in reproducibility is keeping track
of accumulation trees only for later replay. We need to rethink the reproducibility implementation and interface."
This item replaces the mode system krn has (native, repeatable, portable) and the diagnostics item that stood here.

### The principle {#repro-principle}
The paper (research/reproducibility/papers/cvpr-2027-numerical-error, Record and Replay): an output is fixed by its
input and its setting, and settings differ because kernels group and round their additions differently with the shape
and the hardware. Making every setting agree (wider arithmetic, one fixed order, kernels that ignore the batch) kept
about half the throughput. What an audit needs is cheaper: the kernel keeps its usual arithmetic and records a small
receipt, and the answer is reproduced only when somebody asks, on the same device type by a rerun and anywhere else
by replaying the recorded accumulation trees and rounding rules.

So in krn a kernel always runs its fastest arithmetic, and reproducibility is two things a launch can do: record what
decided its bits, and replay a record.

### What krn has today, and why it goes {#repro-today}
- A request for a class of bits: `configure(reproducibility=native | repeatable | portable, invariance=..., portable=
  ...)`, a `NumericContract` with a reduction order (routine, pinned, canonical), envelopes, portable sets of targets
  and dtypes, a per-operation requirement, candidate filters in `krn.lib`, and a `reproducibility` field on every row
  of the operation table. It is in 55 files of `src`, 12 working examples (211 to 297, 452) and 19 integration files.
- It is the constrained serving the paper measures against: it changes how kernels run to make settings agree, it
  refuses kernels that cannot promise a class, and it records nothing a later replay can use.
- What is worth keeping from it: the code that sums in one stated order (the canonical order of the IL passes), which
  is what a replay lowers to; and "no kernel fuses a multiply and an add unless told", which stays the default.

### What krn knows that a library does not {#repro-known}
- krn builds every reduction of its own kernels: the lanes of a tile, a warp or simdgroup collective, a block
  reduction, chunked partials, a matrix product's accumulation. The tree of each is a fact of the specialization
  (target, dtypes, size class, layout, launch), known at compile time with no probe.
- A vendor library call (cuBLAS, cuDNN, MPS) has a tree krn does not know. The paper's probes recover it (the study's
  `fp.forest`), once for each class of setting, stored beside the route.
- A float accumulation through atomics has no order. Its receipt says so, and a replay of it is refused by name until
  the kernel orders it (integers and exact sums replay as they are).
- Elementwise arithmetic is IEEE (add, subtract, multiply, divide, sqrt, fma) and replays anywhere. A function that
  lowers to a vendor's own routine (Metal's fast exp, libdevice) replays elsewhere only where krn holds a model of
  that routine built from IEEE operations, which `krn.math` has for part of NVIDIA's; else the receipt marks the
  function as bound to its device and a replay elsewhere is refused by name.
- A scratch array a launch writes before it reads is no input, yet a receipt digests every array the launch reads
  (`space.reads`) before it runs. Example 298 shows it (2026-12-01): `krn.la`'s `line_block` writes the partials in
  `parts`, an `empty` buffer, then reads them, so the record and the replay digest two different uninitialized
  contents and the replay refuses its own receipt (`launch 1 (line_block on apple_m4) read other bits ... in
  parts`). It passed at HEAD only because the allocator handed back the same bytes; `zeros` in `partials.allocate`
  makes it pass and costs a fill each launch. The fix is general: the receipt skips an array whose every read follows
  a store to the same place across a barrier, a fact the capture can compute, and not a fill in the library.

### The interface {#repro-interface}
Three names, no modes (built 2026-11-29: `krn.record`, `krn.replay`, `krn.Receipt`, `krn.ReplayMismatch`, and the trees
of `krn.trees`).

```python
with krn.record() as receipt:        # each launch adds its setting, its trees and its digests
    y = model(x)
receipt.save("answer.receipt")

with krn.replay(receipt) as replayed:   # on this device or any other, the whole receipt or a part of it
    again = model(x)                    # the bits of y; ReplayMismatch names the first launch that differs, and how
replayed.missing                        # the recorded launches the block did not make

kernel[device].explain(x).trees      # (the reduction, where it is written, its tree) for every reduction
```

- A receipt holds, for each launch: the kernel's name and source digest, its target, the digest of its
  specialization key, its launch geometry, the tree of each reduction the compiler built, the digest of each
  argument the kernel reads (before the launch) and of each array it writes (after it). It holds no values, so its
  size does not grow with the data, and it is one JSON file.
- A tree is a small algebra, not nodes: `chain(n)` (index order), `halving(n)` (the lane tree of a group, leaf i with
  leaf i + n/2 first), `blocks(size, inner, outer)` (consecutive blocks) and `strides(lanes, inner, outer)` (leaf i
  to lane i % lanes). A leaf a tree has no value for is the operation's identity, which changes no bit (a float sum
  starts from -0.0). A row sum of 4,096 values is `strides(128, halving(32), blocks(32, halving(32), chain(4)))` on
  the M4 Pro's GPU and `blocks(64, halving(64), chain(64))` on its CPU, and `Tree.fold` of a row on the host in that
  order gives the device's bits.
- Flexible by the owner's word (2026-11-29: "make things flexible for users"): a `record` block is whatever the user
  puts in it, one launch or a whole request, and a `replay` block may cover the whole receipt or any part (one
  layer): each launch takes the first recorded launch of its kernel it has not replayed yet that read the same bits.
- On the recorded target a replay reruns the recorded specialization and compares. On another target it builds the
  kernel with each reduction pinned to its recorded tree (`krn.trees.pinning`, part of the specialization key), folded
  by one thread: slow on purpose.

### Order {#repro-order}
1. `[x]` `explain()` names the tree of each reduction the tiles and collectives passes build (2026-11-29, `7efee81`).
   Evidence: example 298 and `tests/integration/test_record_replay.py`: the host fold of the named tree gives the
   device's bits on the M4 Pro's GPU and CPU.
2. `[x]` `krn.record()`: the receipt, written and read (`7efee81`; the same example and test).
3. `[x]` `krn.replay()` on the recorded target, with the digests, in another process: `tests/integration/receipts`
   holds one receipt a case and device, and every test session replays all of them on its own devices (`0f3e151`).
4. `[~]` Replay across devices for the reductions krn builds (`883e8ca`). Done: reductions of the tiles pass (a row
   sum, a row maximum, and a layer normalization written as a kernel: mean, variance, square root, division) recorded
   on the M4 Pro's GPU or CPU replay to the recorded bits on the other, where the device's own order differs in 694
   of 2,048 values. Open: the RTX 5080 against the M4 Pro (job `krn-receipts-silo`, queued behind the board); a
   matrix product, whose accumulation inside a matrix instruction is the hardware's; a block reduce a user writes
   with cooperative groups (its tree is named, not pinned); a kernel of krn's library whose launch configuration
   the library picks by vendor (`krn.la.normalize` picks its tile by vendor, so its recorded tile is not the other
   device's): the receipt must carry the configuration for the replay to launch with.
5. `[ ]` The mode system deleted. Measured 2026-11-29: `Reproducibility` is named in 20 source files (82 lines: the
   settings group, the contract, the operation rows and their resolution, the legal tables, the library candidates,
   capture, the IL text), 17 test files and 12 examples; with `Invariance`, `ReductionOrder`, `NumericContract`,
   envelopes and portable sets it is one change across the operation dispatch, to make with both machines free for
   the hardware suite. `.on` already takes no mode (2026-11-28).
6. `[ ]` Vendor library calls: forests from the study's probes for the routes `@` picks (cuBLAS, MPS), behind the
   same receipt. The study's instruments stay in research/reproducibility and are no dependency of krn.

### Open {#repro-open}
- A function that lowers to a vendor's own routine is not marked in the receipt yet (the route of each function
  that is not IEEE): a replay elsewhere would report its output as other bits, which is correct but does not name
  the function.
- A launch through a vendor library (cuBLASLt, cuSPARSE) does not pass krn's launcher, so a receipt does not list it.

### [ ] Sensitivity measurements {#repro-sensitivity}
The study's measurements, kept as diagnostics other items depend on; they read receipts once those exist.

#### [ ] Repeated runs {#repro-runs}

#### [ ] Input families {#repro-inputs}
Change batch, tile, alignment, streams, library choice and target one factor at a time. Report bit mismatches,
absolute, relative and ULP differences, and downstream changes such as an argmax or a solver residual.

#### [ ] Report uncertainty {#repro-interpretation}
