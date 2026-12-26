# How we work on krn

Reviewed December 26. The owner asked for "the issues in our own development approach to krn", and then: "what is the
fundamental issue with our compilation procedure that keeps turning out so many errors? What exactly could we do to go
past all these issues? I am concerned there may be little real progress or that we might be getting good performance but
little flexibility … How can we measure these effects correctly?"

## Why errors keep coming

**krn has no program between the text and the threads.** The capture reads Python statements and writes thread numbers
and tile sizes in one walk. What a loop computes, and who shares an element, was guessed from how a statement is spelled.
An unknown spelling is refused or runs on one thread, and a misread one gives a wrong value.

An independent reader classified 234 errors of December 25:

| Cause | Errors | Example |
|---|---:|---|
| A loop is recognized by its text | 45% | `t = t + x` for `t += x` made a row sum up to 1,212 times slower |
| Nobody decided who shares an element, runs a lone statement or owns a named row | 24%, and 27 of 38 wrong values | `k = keys[i]; out[k] = out[keys[i]] + x[i]` lost updates |
| Rules of types and numbers that Python does not have | 11% | `out[i] = i` was refused where `out` holds i32 |
| Threads and tiles chosen badly | 10%, for half of the day's edits | a sum of `a[:, 1:-1]` took 452 times the best spelling |
| A value made on the way has no home | 5%, and half of the refusals of that morning | `mean = x.mean(0)` was refused |

## How we know whether it gets better

The leaderboard shows krn's own best version of 74 problems, so it cannot show inflexibility. `krn-contact`
([`tests/contact`](../tests/contact/check.py)) runs ordinary programs by writers who had one page about krn, each
computation in four styles. Python is the referee and runs the passes of a loop in four orders. The best time of any
tool, JAX, PyTorch, CuPy, Warp and Numba among them, is the yardstick.

| RTX 5080, December 25 | December 11 | That morning | That evening |
|---|---:|---:|---:|
| **192 programs that nobody read before they were scored**, at three sizes | | | |
| wrong values and crashes | 36 | 66 | 0 |
| run right | 23% | 47% | 86% |
| share of the best speed, every refusal counted as zero | 13% | 32% | 66% |
| the same for the best of the four spellings | 32% | 63% | 94% |
| computations right and near the best time in every spelling | 0 of 48 | 0 | 6 |
| **288 programs that krn was repaired for** | | | |
| wrong values and crashes | 34 | 40 | 0 |
| run right | 37% | 51% | 98% |
| share of the best speed | 27% | 39% | 89% |
| computations right and near the best time in every spelling | 0 of 72 | 2 | 37 |
| **400 random programs whose passes share elements** | | | |
| wrong values and crashes | not run | 187 | 0 |

One more run of the 288 differs from the exact result, by the same 17 values of 299,943 as NumPy in f32. Of 2,231
rewrites that Python cannot tell apart, 2,159 change nothing. The set of 192 is known now, so the next score of unseen
programs needs new writers.

**A set of programs shows only what it contains.** Until that night no program took a plain number, and `x[i - k]` read
outside its array without a word. Random programs with two such numbers found it at once: 48 of 400 were wrong. After
the repair one of 2,400 was, a fold by many threads beside a change in place that needs one. That is repaired too, and
none of 1,200 new ones is wrong. One also showed [a fault of NVIDIA's assembler](../docs/upstream-bugs.md).

## What we do, in this order

1. **Done: the gate runs programs that are not ours.** `krn-contact` fails on a wrong value, on a crash and on a refusal
   that the programs do not name. `--random` writes programs that nobody wrote, and `--rewrites` writes each again in
   ways that Python cannot tell apart.
2. **Done: sharing is decided and not guessed.** The compiler [runs the places of every pass](../src/krn/compiler/races.py)
   at small lengths with NumPy. It updates an element that passes share in one step, and refuses a loop whose order would
   show. A statement beside the loops runs once, and a named row is a view.
3. **Done: a value made on the way has a home.** A kernel of several steps becomes
   [a sequence of ordinary kernels](../src/krn/compiler/program/splitter.py), each with its own size and plan.
4. **Half done: loops are read from the typed program.** [One pass becomes one expression](../src/krn/compiler/rows/one_pass.py),
   and that decides whether a loop is a sum, a search or a running total. Next is one statement for a loop in the typed
   program that every analysis reads, and threads only after it. Four analyses now ask whether passes may run in any
   order: on the text (`whole/items.py`), by trial (`races.py`), on whole arrays (`whole/arrays.py`) and in the IL
   (`trips.py`). One should. Searches with `break`, values that a loop carries on and small loops around a long one wait
   for it, up to 3,500 times slower than they can be.
5. **Tried and lost: one learned or computed price for threads and tiles.** On 1,775 recorded cells krn's rules lose 7.4%
   to the best plan. A price from the code of each plan loses 11.7% on a device it has not seen and 13.9% on a kernel it
   has not seen, and a random forest 11.5 and 18.9%. The sweeps store no trace of the code they timed, so a new try starts
   with a sweep that does.

**We stop** adding a matcher for each refusal, tuning where rows run before the loop statement stands, and quoting a score
on programs that the fixes were made for.

## The issues in our way of working

| Issue | Evidence | What changed |
|---|---|---|
| **The goal has no score.** | krn should win 80% of the board's cells, and no full campaign ever ran. Work was chosen by what broke last. | [`choices.py`](../tests/hardware/heuristics/choices.py) prints what krn's plans lose on each device, worst first. The [campaign](campaigns.md#the-loop) is next in the order of work. |
| **The gate did not run the product.** | The leaderboard was broken in hundreds of cells by December 20, and nobody saw one refusal's damage for six days. | `krn-board` checks all 74 folders on every device here in seven minutes ([rule 32](../CONTRIBUTING.md)). |
| **Tests held old behavior.** | 91 of 350 test files named internals or asked which plan was chosen, so a better rule broke them. | 60 files are left ([rule 28](../CONTRIBUTING.md)). They compare values with an independent reference on every device. |
| **Speed was set by hand.** | 155 performance rules, 106 without a reason and 136 that name a card or a vendor. | A rule is stated in the device's own numbers and judged on kernels and devices left out of its choice. |
| **We probed where krn already said it.** | `explain()` named the cause of slow running sums, and a dozen probes went by before anybody read it. | Read `explain()` first. Every conflict it names on the leaderboard is work. |
| **Measurements spoiled themselves.** | Two source trees in one file looked like a slower device. A tool was replaced under a running sweep. A score was printed from half of its cells. A comparison of plans saw only the first launch of a kernel of several, so one that ran 120 times slower counted as unchanged. | A timing names its source, a card runs one session, no score is printed while a cell is missing, and a merge is timed as well as compared. |
| **krn is too large to hold in mind.** | 941 modules and 154,785 lines. Half of all commands read or searched code. | `krn-fast` fails when the lines, the import ring or the unbounded caches grow. It fails now, by the lines that this work added. [What to drop](structure.md#who-uses-the-lines) waits for the owner. |
| **Rules are prose.** | 60 numbered decisions fill three files of 77 KB, and programs check about six. | Proposed below. |
| **Many tracks were open at once.** | On one day the atomics, the math modes, TLX rivals, Thor's crashes and a compiler study all moved. | One track runs to its end on every device. Agents work on separate copies and files, and one check follows the merge. The first merge of six such copies held five defects that no copy had alone, and the shared programs found all five. The second merge passed all 1,440 programs and still broke six leaderboard folders, so a copy is not done before `krn-board` passes on it. |
| **Compile time had no gate.** | A repair made one hash kernel compile for 68 s instead of 4, and the convolutions 3.5 times as long. Only a time limit of the board showed it. | Both are repaired, and so is a walk that took three times as long for each choice a loop makes, 44 s at 13 of them. `krn-contact` now fails on a first call over 20 s. |
| **States were reported without a look.** | Odin and loki were reported off while both ran. "27 or more" functions without a kernel form were 48. | A state is read when it is reported, and a count comes from a script. |
| **Nothing is committed.** | The last commit is of December 11, and about 2,900 files changed since. | Waits for the owner. |

## Proposed

For the owner to decide:

1. **One text of the rules.** `CLAUDE.md` and `AGENTS.md` are generated from `CONTRIBUTING.md`.
2. **Every rule names its check.** A rule that no program checks is printed as a judgment, or goes.
3. **A device counts with a receipt.** The board's check of the current source, or the device is listed as unknown.
4. **A commit at each green gate.** Local only, and pushed on the owner's word.
