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
