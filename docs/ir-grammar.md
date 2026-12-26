# krn IL text

This is the text of the IL in `src/krn/_internals/il/`, the language every kernel passes through between the krn source and the printer of LLVM IR. `format_kernel` in `il/text.py` prints it, `kernel.explain()` shows the planned kernel this way, and `debug.keep` saves the last form beside the LLVM text. People read it, and nothing reads it back.

A kernel in this form reads as one program run by many threads:

```
kernel gelu(%x: ptr<global, f32>, %y: ptr<global, f32>, %n: i32) grid(%blocks) block(%threads) order(routine) {
  decision tiles: ...: why the pass chose it at line 12
  %threads: i32 = const<value=128, provenance=derived: plan(launch).threads>()
  %0: f32 = for<level=elements>(%1, %per_thread, %2, [%3]) { %i: i32, %4: f32
    %5: f32 = load(%x, %i)
    %6: f32 = add(%4, %5)
    yield([%6])
  }
  store(%y, %rank, %0)
}
```

- The header gives the parameters in ABI order, the values that count the blocks and the threads, and the order of reductions. A value of the header may be defined further down.
- A `decision` says what a pass chose and why. A `workspace` is global memory the launcher allocates and every launch of a split kernel shares.
- An operation is one line: its results with their types, its head, the attributes that differ from their defaults, its operands, and the notes a pass left on it in brackets. The head is the mnemonic, or the operation itself for arithmetic (`add`, `lt`), an index (`block.id`) and a vendor's instruction (`nv.mma_sync`). The operands of one field stand in brackets.
- A value is `%hint`, with a number behind it where two values have one hint, or a number alone.
- A constant states why it is one: `literal`, `argument` (an entry argument the specialization keys), `derived` from other constants, or a fact of the `target`.
- The regions of an operation follow it in braces, each opened by its arguments. `for` takes start, stop, step and the values it carries, and its level says whether it runs over the elements a thread holds (`elements`) or is a plain loop (`serial`). `if` has two regions that end in `yield`. `while` has a region that ends in `condition` and one that ends in `yield`.
- A launch that a grid barrier splits prints one kernel for each part, in the order they run.

The operations and what each means are the classes of `il/ops.py`. After the bridge a kernel holds tiles; the passes lower them to loops over each thread's elements; `il/legal/` then rewrites what a target does not spell itself into a `VendorOp`, whose names `il/print/spellings.py` prints. `il/verify.py` refuses a kernel whose threads can miss a barrier or whose shared memory does not fit. The types and definitions are LLVM's to check.
