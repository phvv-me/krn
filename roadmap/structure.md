# Structure map

A static pass over every module of `src/krn`. Rerun it with each
[campaign](campaigns.md), `mb run --env krn krn-structure`, and add a row to the trend. It is part of `krn-fast` and
fails when the lines, the cycle, the caches or the repeats grow past the numbers in `tests/helpers/structure_map.py`. The numbers there are
only lowered. Raising one needs the owner.

The aim (owner, December 22): "the big class is not the problem, the problem is LOC and code
size, lets make the abstractions clear and follow SOLID or good practices. Try on all machines
we have access to."

## Trend

| Date | Modules | Lines | Largest cycle | Unbounded caches | Vendor repeats |
|---|---:|---:|---:|---:|---:|
| Dec 21 | 880 | 153,630 | 612 | 74 | 58 |
| Dec 22 | 877 | 149,937 | 619 | 70 | 36 |
| Dec 24, morning | 909 | 155,016 | | | |
| Dec 24, evening | 897 | 150,720 | 637 | 76 | 36 |
| Dec 25, morning | 885 | 147,948 | 618 | 59 | 36 |
| Dec 25, evening | 941 | 154,733 | 664 | 59 | 36 |
| Dec 26, after the cut, with Cholesky | 728 | 103,341 | 551 | 42 | 34 |
| Dec 26, night | 723 | 103,296 | 549 | 41 | 34 |

## Who uses the lines

The cut of December 26 (approved by the owner that morning) dropped 51,000 lines of `src/krn` that no leaderboard folder, no
program of `krn-contact` and no rule needed, and 53,000 of tests and examples. The 74 folders of the board became 57 with the
same 212 problems. What ran each function was recorded on seven devices before the cut and on eight after it.

Kept on purpose: the functions of `krn.math` that only tests reach, 7,300 lines (owner, November 28). Some 330 lines moved
rather than went: the bench's host, peaks, timers and sensors are in `tests/bench/device`, and the checks of the code in
`tests/helpers`.

## Done in December

- **One package and one base a vendor.** The five backends share `Compiling`, the five runtimes their
  device, stream, tensor and completion, and the vendors' texts one LLVM dialect. A vendor folder
  keeps its driver calls.
- **Dead code** went: adapters no device lists, settings no operation read, and `krn.fast`, whose functions are
  now versions of `krn.math`'s.
- **One printer.** The older expression printer, which the IL's still called for every named operation, is gone. The
  text of 1,980 kernels on eight targets stayed the same.
- **One family where kernels came in pairs.** The 11 operations of `krn.data.strings` share one count
  and one fill kernel, over a `Rewrite` struct whose subclasses yield a row's bytes.
- **Finalizers never block,** `krn.cache.clear` clears both registries, and Apple's completion
  thread runs in an autorelease pool. `test_retention.py` checks resident bytes on every device.
- **A setting left at its default is not in a launch's key,** so adding or dropping a setting
  leaves kept receipts valid.

## Weak spots

1. **There are no layers.** One import cycle holds 549 modules, so no part can be read,
   tested or replaced alone. Target order: `types` < `compiler` < `backends` contracts <
   `runtime` < `frontend` < `ops` < `la`, `nn`, `math` front ends. Vendor packages sit beside
   `runtime` and import only downward.
2. **Two representations.** 33 of the 77 node classes of `compiler/ir.py` exist again under the
   same name in the IL, and `il/bridge.py` (936 lines) translates one into the other.
3. **41 caches have no bound.** Half are filled once a process and half by a finite set of keys.
4. **Tests check results, not resources.** Threads, finalizers and locks have no test.
5. **Two harnesses.** The board runs `tests/bench/harness`. Five tests of the older `packages/kbench` fail, since krn
   imports a module it lacks. Keep one.

Copied code is not the problem: bodies of 5 lines or more that share one shape add up to a few
hundred lines. Neither are the hand-written refusals. `Builder` raises 547 times with 454
different messages, and of the 1,394 lines of its plain guards 964 are the message itself, so one
table of checks saves at most 430 lines.

## The order of work

Each step ends with the board's screen and this map, and the kept IL of every example must be
identical before and after.

1. **One loop statement.** The capture writes each loop over items or a range as one statement of the typed program, with
   its counts, its indexes and its body, and a later pass deals it to threads. The four analyses of
   [the order of passes](approach.md#what-we-do-in-this-order) become one, and the search for loops in the finished
   thread code goes. First step: today's IL of every kernel, unchanged.
2. **One representation.** The rest of `compiler/ir.py` joins the IL and the bridge goes: about 2,000 lines, 28 modules to
   port, one construct at a time. Done before the loop statement, it would bury the threads deeper.
3. **Families over pairs.** Look for kernels that differ in one step, as the string pairs did, and
   make the step a struct's method or a function parameter.
4. **Load `math` and the IL on first use.** `import krn` takes 0.91 s on the M4 Pro, down from
   4.26, and loads 751 modules. `krn/__init__.py` names `math`, `la` and `ops`, and `seal_all`
   checks every operation at each import, which belongs in `krn-fast`. We stay on Python
   3.14 (owner, December 22), so 3.15's lazy imports are no answer.
5. **Break the cycle** along the target order, with a check in `krn-fast` that only lets the number
   fall.

## Every vendor on its card

ymir (M5 Ultra), odin (RTX 4090 and 5080), thor and loki (RTX 3090, R9700, Arc Pro B70) run the
suite. What loki still refuses, by name:

- **R9700.** DLPack. The errors of its approximate functions are unmeasured.
- **Arc.** bfloat16, since Intel's driver does not take SPV_KHR_bfloat16, integers under a byte, whose
  wraps LLVM's SPIR-V backend drops, `half2` words, `sleep` and DLPack.

No graph is recorded on AMD or Intel; both refuse by name. Intel's driver keeps freed memory 7 to
17 seconds, and the retention test waits for it.

Open drifts between vendors: copies check the device on AMD and NVIDIA only, and an error is taken
once on NVIDIA and Apple but persists on the others.
