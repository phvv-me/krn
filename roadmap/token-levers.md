# [~] Fewer tokens: where they are and what removes them {#token-levers}

**From the owner, 2026-11-28.** "The goal here is to reduce the number of tokens"; "keep investigating for non trivial
paths to reduce token count of krn." This page is the measurement and the order. Tokens are bytes / 4.

## The repository, 2026-11-28 {#token-map}

| Part | Tokens | Files |
|---|---|---|
| `src/krn` | 1,500k | 1,095 |
| `tests/bench` (the leaderboard: versions and `common.toml`) | 1,188k | 1,878 |
| `roadmap` | 736k | 260 |
| `tests/integration` | 403k | 306 |
| `docs` (after the generated benchmark pages left, 317k) | 36k | 12 |
| `examples` | 217k | 223 |
| `tests/helpers`, `tests/kernels`, `tests/properties`, `tests/examples` | 70k | 90 |

Already out on 2026-11-28: modules nothing imports (42k), the math table (44k of code and a 3.4 MB ledger), the
leaderboard's CLI, campaign and report layers (67k), the generated benchmark pages (317k).

## The levers, largest first {#token-order}

1. **The leaderboard's versions, 1,188k.** Mojo alone is 373k (2.2k a file: each file repeats its GPU scaffold),
   Julia 165k, `common.toml` 149k (provenance prose a folder), Triton 117k, Helion 101k; krn's own versions are 41k.
   Inside a family the files are near copies: in the 29 elementary and special function folders a language's versions
   are 93% to 99% alike. So: one scaffold a language (the device setup, the timing call, the result check) that a
   version imports; one folder a family whose problem table names the function, the sizes and the types (the maps
   first: 29 folders and 11 activations become one); provenance once a family. Expected: 600k to 800k out.
2. **The roadmap, 736k.** `history.md` is 56k and the pages of milestone 1 are 20k to 37k each, mostly dated logs. The
   log belongs in AIZK (AGENTS: "the roadmap records state, AIZK records the dev log"); the roadmap keeps contracts,
   state and the task list. Expected: 500k out. This is task 12 of the front page.
3. **Prose in `src`, 420k** (docstrings 378k, comments 42k): comments out but `TODO` and `FIXME`, no module
   docstrings, short docstrings (task 6). Expected: 200k to 250k out.
4. **The special functions, about 160k.** Of `krn.math.core`'s 536 files, 337 public functions outside the 38 basic
   ones hold 103k and 161 private helper files 56k. The owner: "the special functions, like a Bessel function, we can
   leave that for later." They can live in a package of their own (`krn.math.special`, installed as an extra and
   registered through the same `operation` contract), so the core carries the basic functions only.
5. **`compiler/capture.py`, 150k in one file**: one class, `Builder`, of 547 methods and 10,710 lines. 143 methods
   have no family; `call_*` (44), `method_*` (20) and `stmt_*` (19) are one method a spelling. A table of spellings
   (name, operand kinds, IR node) read by one generic method would replace most of the `call_*` and `method_*`
   bodies; the rest splits by concern into modules. Needs a study before an estimate.
6. **The old printers, 75k to 100k** in `_internals/nvvm`, unreached since `806215d`; deleted by the coverage of the
   two gates (task 4).
7. **`tests/integration`, 403k.** `for device in krn.devices():` is written 1,055 times: a `device` argument that
   `pytest_generate_tests` fills from `krn.devices()` removes the loop and one indent from every such test, and
   reports each device as its own case. Tables of operands become Hypothesis strategies. Expected: 60k to 100k out.
8. **Imports in `krn.math`, 31k**: 554 files each import the same types and decorators; one prelude module a
   function file imports from. Expected: 20k out.
9. **The examples, 217k in 223 files**: merge the ones that differ by one argument; headers as short as the test of
   headers allows.

Measured and not a lever: functions of the same shape under another name (26 shapes, 5k); `typing.cast` (28 calls).

## Order {#token-plan}
The old printers (6) and the comments (3) follow the gates that are running. Then the leaderboard (1), with its move
under topics and the block-scaled types, since it is the largest and the code is ours to shape. The roadmap (2) with
task 12. The special functions (4) and `capture.py` (5) each need the owner's word on the design first.

## What the study of 2026-11-28 found {#token-findings}
Owner, 2026-11-28: "stop running code and just study the codebase and modify it to clean it up and reduce token
count and only check and verify sporadically after features are built."
- **`src` holds almost no dead code.** A reach over imports, attribute names and string names, with the methods
  dispatched by a built name kept (`visit_`, `stmt_`, `call_`, `method_`, `op_`), finds 40 definitions and 5.4k
  tokens of 1,380k, now deleted. Lever 6 was wrong: the old printer classes of `_internals/nvvm` (146k) are all
  reached, since the IL printer inherits from them (`Abi(KernelPrinter)`, `Function`). They shrink when the printer
  protocol of the backend kit replaces that inheritance, not by deletion.
- **`src` is 1,381k to 1,341k tokens** by: one prelude for `krn.math.core` (`_base`, 37 names, 10k out; lever 8),
  private docstrings cut to their first paragraph (24k), the unreached definitions (5k). Docstrings are still 270k
  in 6,831: a cap of 240 characters would take 53k more and one of 160 takes 94k, both by rewriting, not by rule.
- **Conditionals.** `x if c else y` and `where` are one select; 793 calls of `krn.math` are ternaries, and `where`
  stays where an arm is a literal, which the checkers type as `float | F`.
- **The leaderboard's Mojo versions repeat 239k of their 373k tokens verbatim.** 57k moved to 3 shared modules under
  `tests/bench/common/mojo` (`host_files`, `shared_matmul`, `shared_axis_taps`), and a version's size still counts
  the modules it imports. The other 180k (`conv_part` 3,700 tokens in 17 files, `conv_gemm` 2,974 in 7, the `Job`
  struct 281 in 29) use constants or a kernel their file defines, so they move only as generic definitions that take
  those as parameters: the next step, by family, in Mojo and then Julia.
- **By the evening**: `src` 1,264k (the docstring cap at 240 characters took 77k, the 4 Chebyshev kernels are one
  with a `kind` parameter); `tests/integration` 403k to 355k (comments and module docstrings out, 2 line markers
  kept); the Mojo versions 204k after a second pass (identical constants and `comptime` runs move with the kernels
  that read them; a small constant is copied into a module, since a module of constants alone made 133 files
  longer); Triton and Helion kernels 19k into 6 modules under `tests/bench/common/py`. A written version registers
  with `.on` alone; `add_row` stays for the tables.
- **Julia** repeated 80k of 164k tokens verbatim. A repeated top-level block that Julia's parser takes on its own is
  a file of `tests/bench/common/jl`, and the version writes `share("<name>")` where the block stood, so its top level
  is evaluated in the same order (the child defines `share` as an `include`). 33 files, 168 versions, 82k left.
- **2026-11-29.** The leaderboard is 367k tokens in 63 folders (420k in 105): a family holds the problems that
  differ by a parameter, and what the versions of merged folders repeated is said once (one generic version where
  the folders differed by constants, one file with a table by problem where each had its own kernel). `common.toml`
  is now the largest part, 87k in 63 files. Out of `src`: the `krn-round` tool (24k), `krn.lib.norms`, and the old
  printer's scan lowering in capture (which also cost minutes of capture on a large tile). In: record and replay
  (`krn.trees`, `krn.receipts`, about 5k) and the IL forms of pad, reshape, unfold and windows (about 3k); `src` is
  1,263k.

## One suite out of the leaderboard, the integration tests and the examples {#one-suite}
Owner, 2026-11-28: "merge bench and integration and examples together to be a single thing, keeping coverage more or
less the same. The benchmark is also testing the code." Today the three hold 1,808k tokens (1,188k, 403k, 217k) and say
the same thing three times: a softmax is an example file, an integration test against NumPy and a leaderboard folder
against the competitors.
- **The unit is a problem**: one folder under a topic with krn's kernel written as a user would write it (the example),
  a float64 reference (the check) and the competitors' versions (the timing). One pytest item a problem, type, size and
  device: it always checks krn against the reference, and times krn and the competitors when timing is asked
  (`--bench`). So `pytest suite/` is the integration gate and `pytest suite/ --bench` the leaderboard.
- **`common/`** holds what every problem shares: the `device` argument filled from `krn.devices()` (in place of 1,055
  written loops), the reference check in places of the type, the block-scaled codec, one scaffold a competitor
  language, the row writer. Hypothesis draws the operands where a table is written today.
- **Coverage**: an integration test of a refusal, an error or a debug feature has no competitor; it stays a plain test
  in the same tree. The census of what each integration file checks comes first, so nothing is dropped unseen.

## The special functions as families {#special-families}
Owner, 2026-11-28: "Keep the special functions, but maybe we can merge some of them into more general versions that
can get parameters to specialize into the specific versions." Measured in `krn.math.core`, public functions only:
Bessel and kin 37 functions and 17k tokens, orthogonal polynomials 43 and 9k, gamma and beta 25 and 10k, the error
function and integrals 54 and 28k, distributions 18 and 4k, everything else 198 and 62k; private helpers 56k.
- One general function a family, with the parameter that names the member: `bessel(x, kind, order, scaled)` behind
  `j0`, `j1`, `y0`, `i0e`, `k1` and the rest; `orthopoly(n, x, family)` behind the 43 polynomial names; a distribution
  by family with `cdf`, `sf` and `inverse`. The named functions stay as one line each (`j0 = bessel.on(kind="j",
  order=0)`), which is the variant graph krn already has (`@parent.on`), so nothing leaves the public surface.
- The inspection test (`--math all`) is the gate: every name must still match SciPy after each merge.

## Backends that plug in with little code {#backend-kit}
Owner, 2026-11-28: "integrate with CUDA-Python and other compiler backends more efficiently." Measured: the checked IR
and its capture are 272k tokens, the IL 155k (ops, passes 70k, legal 23k), the LLVM text printers 20k on top of 160k
of shared and old `_internals/nvvm`, and a backend's own glue 34k (`backends/`) plus 41k (`runtime/`) plus 19k
(`_internals/cuda`) or 13k (Metal). The `Backend` class has 15 methods, 5 abstract.
- **Today's obstacle**: the two backends that print a source of their own (CuTe, cuTile) read the checked IR through
  the old `lower`, not the IL, so the old lowering (`compiler/boundary.lower`, `_internals/passes.py`) stays alive for
  them and for admission. A CUDA-Python source backend written that way would be a third reader of the old IR.
- **The kit**: every backend takes one input, the legal IL (72 operation classes), and is four small parts: a legal
  table (which operations the target spells, about 2k tokens for Apple or NVIDIA today), a printer (one method an
  operation class to the backend's text: LLVM IR today, Python source for a CUDA-Python backend), a toolchain (text to
  a loaded module) and a launcher. CuTe and cuTile move onto it, the old lowering goes, and admission reads the IL's
  own verifier.
- **Order**: (1) the old printers' code out; (2) a printer protocol cut from `il/print/printer.py` (9k) so that the
  LLVM printer is its first implementation; (3) the CUDA-Python source printer as the second, on the examples the
  NVVM one already runs; (4) CuTe and cuTile as the third and fourth, then `boundary.lower` deleted.
