## [ ] Record and replay {#reproducibility}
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

### The interface {#repro-interface}
Three names, no modes.

```python
with krn.record() as receipt:        # each launch adds its setting, its trees and 2 digests
    y = model(x)
receipt.save("answer.receipt")

with krn.replay(receipt):            # on this device or any other
    again = model(x)                 # the bits of y; ReplayMismatch names the first launch whose digest differs

print(kernel[device].explain(x))     # names the tree of every reduction, with the routes it names today
```

- A receipt holds, for each launch: the kernel's source digest, the specialization key (arch, driver and library
  versions, dtypes, shapes and layout, size class, launch configuration), the tree of each reduction in closed form,
  the route of each function that is not IEEE, the input's hash and the output's digest. It holds no values, so its
  size does not grow with the data.
- A tree is written as a small algebra, not as nodes: `chain(n)`, `pairwise(n)`, `groups(k, inner)` and the lane
  exchange of a collective, with the accumulator type and how many products one rounded step adds. A sum of 4,096
  values is one line, such as `groups(4, groups(8, pairwise(32) then chain) then chain)`.
- On the recorded arch a replay reruns the recorded specialization. Elsewhere it compiles the same kernel with each
  reduction pinned to its recorded tree: one more legal form of the IL's reduce (a loop nest that walks the grouping
  in the recorded type), which every backend lowers and which is slow on purpose.

### Order {#repro-order}
1. `[ ]` `explain()` names the tree of each reduction the IL builds (the algebra and its text; nothing else changes).
   Evidence: an example prints the trees of a sum, a matrix product and a layer norm at 2 sizes on 2 devices.
2. `[ ]` `krn.record()`: the receipt, written and read. Evidence: an example saves one and reads it back.
3. `[ ]` `krn.replay()` on the recorded arch, with the digest check. Evidence: a second process reproduces the bits.
4. `[ ]` Replay across devices for the reductions krn builds: the pinned-tree form of the IL. Evidence: a sum, a
   matrix product and a layer norm recorded on the RTX 5080 replay bit for bit on the M4 Pro's GPU and CPU, and back.
5. `[ ]` The mode system deleted (`Reproducibility`, `Invariance`, `ReductionOrder`, `NumericContract`, envelopes,
   portable sets, per-operation requirements, the candidate filters, the row field), its 12 examples and 19 test
   files rewritten as record and replay. `.on` already takes no mode (2026-11-28).
6. `[ ]` Vendor library calls: forests from the study's probes for the routes `@` picks (cuBLAS, MPS), behind the
   same receipt. The study's instruments stay in research/reproducibility and are no dependency of krn.

### Open questions for the owner {#repro-open}
- Whether a receipt is one file a request (the paper's audit) or also one a kernel launch a user asks for by hand.
- Whether a replay may be asked for a part of a model (one layer) or only for what a `record` block covered.

### [ ] Sensitivity measurements {#repro-sensitivity}
The study's measurements, kept as diagnostics other items depend on; they read receipts once those exist.

#### [ ] Repeated runs {#repro-runs}
Refs: 35, 37, 38

#### [ ] Input families {#repro-inputs}
Change batch, tile, alignment, streams, library choice and target one factor at a time. Report bit mismatches,
absolute, relative and ULP differences, and downstream changes such as an argmax or a solver residual.
Refs: 35, 37, 38

#### [ ] Report uncertainty {#repro-interpretation}
Refs: 35, 37, 38
