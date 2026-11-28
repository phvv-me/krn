## [~] Development tooling {#dev-tooling}
Gate: Implementers and reviewers can run every check they are told to run, on every machine they are sent to.
Files: `src/krn/_internals/spec/build.py`, `src/krn/_internals/spec/schema.json`, `tests/spec/test_spec.py`, `tests/facts/test_dependencies.py`, `tests/facts/test_legacy_omit.py`, `tests/_internals/lease.py` (new), `tests/_internals/test_lease.py` (new), `tests/conftest.py` (one `pytest_plugins` entry), `tests/examples/test_examples.py`, `tests/data/test_sparse.py`, `tests/legacy/test_cutok.py`, `tests/frontend/test_tile_ops.py`, `tests/kernels/designs/gemm_epilogues.py`, `tests/kernels/designs/serving_engine.py`, `examples/` (topic folders, 24 `Milestone:` headers, every `Needs:`), `examples/README.md`, `examples/TRANSLATIONS.md`, `pyproject.toml` (`[tool.ruff.lint.per-file-ignores]` path, new `[tool.mcmr]`), `.github/workflows/ci.yml` (one path), `CONTRIBUTING.md` (rules paragraph, new "Run a hardware round" section), `src/krn/_internals/round/batches/cuda.toml` (new), root `mb.toml` (`krn-rules` task, `mainboard` in `[envs.krn.python.deps]`), `../krn.dev` (4 example pages, `data/spec/krn-spec-0.0.1.json`)

### [~] Green device-free suite {#tooling-green-suite}
Refs: 9

### [~] Example folders without milestone numbers {#tooling-example-folders}
Depends: #tooling-green-suite

### [x] Trustworthy rules gate {#tooling-rules-gate}

Accepted 2026-11-06 by the manager. The defects were Mainboard's, so they were fixed there instead of wrapped in krn: the gate runs Mainboard's own Ruff whatever the caller's PATH, refuses a file that does not exist (`no file src/krn/nope.py in the project at ...`), and no longer stalls in the stored relation `cuda_capacity_guarded`, whose plan made one krn run take 20 s and the next over four minutes or run out of memory (`packages/mainboard/ISSUES.md` items 1, 5 and 6).

### [~] Dataclass helpers {#tooling-dataclass-helpers}

**Do.** Give the two common dataclass shapes one name each in `krn._internals.dataclass`, so a value type or an IR node states its kind once instead of repeating decorator arguments. Asked by the owner on 2026-11-06, who confirmed PY-MODE0005 does not apply (krn has no pydantic). Run after the current build round, since it touches 151 files that other sessions edit.

### [x] Free-threaded krn environment {#tooling-free-threaded-env}

**Do.** Give krn a second environment on free-threaded Python 3.14t, so the checks that need the GIL off run (the roadmap targets 3.14 and 3.14t). Found by the round-3 reviews of #async-threads and #example-1-5 on 2026-11-06: mb.toml declares no 3.14t environment, so their free-threaded rows skip.
**Needs.** Root `mb.toml` `[envs.krn]` (its platforms and its `krn[dev,...]` install); conda-forge's free-threaded build (`python-freethreading`, or `python 3.14.* *_cp314t`); the `mainboard` skill on environments (`mb dep add`, `mb dep install --env`). The marked tests: `tests/runtime/test_async_lifetime.py` (the `free_threaded` case near line 253) and the GIL-off row of `examples/` #example-1-5.

### [~] Hosts ready for krn jobs {#tooling-hosts}

**Do.** Make every owned CUDA host take krn jobs from one batch file: silo, pedro-cvlab, crimson (GPU 1), gold and purple (an idle card only). miyabi-g is unavailable: it is not in the batch; when it answers it joins as one more `[[jobs]]` with `queue = "held"` after `mb host hold miyabi-g`.

### [~] One GPU, one job {#tooling-gpu-lease}
Depends: #tooling-hosts
Refs: 9

### [x] krn notes in AIZK {#tooling-aizk}

**Do.** Give agents durable krn context in AIZK (up and answering on 2026-11-05): the accepted decisions, the compiler route and the hardware facts, as notes the manager can recall.

### [x] Decided: Mainboard dev {#tooling-decision-mainboard-dev .decision}

mainboard joins only the krn development environment in mb.toml, for its GPU card lease; krn itself keeps no pydantic dependency. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [~] The lint system, checked {#tooling-lint-check}
Depends: #tooling-rules-gate #tooling-green-suite

#### [~] The type debt {#tooling-type-debt}
Owner, 2026-11-16: agreed, a lane campaign now, `src/krn/math` first, in one of the two agent slots.

#### [x] The ty hang, upstream {#tooling-ty-hang}
Done 2026-11-16: [astral-sh/ty#5041](https://github.com/astral-sh/ty/issues/5041), "Check time grows exponentially with the nesting depth of calls to an overloaded generic function". The cause is wider than first read: the union parameters only add to it. A valid 26-line file with no import but `typing`, eight nested calls of a generic function with two overloads, checks in 12.5 s on ty 0.0.104 (0.38 s at six calls, 96 s at nine, 0.04 s when the second overload has no union, 0.03 s as named steps). Both runs were repeated by a second reader before posting, and the tracker was searched with twelve phrasings (the nearest, #3180, is linked in the issue). The `expn` fix and the comment in root `mb.toml` name the issue, and the bound on `krn-ty` stays until a release fixes it. Also ours: `expn` passes `F | float` values to helpers that take `F`, a type error ty reports and part of #tooling-type-debt.

#### [ ] Hand-written machinery a library already does {#tooling-library-opportunities}
Owner, 2026-11-16: "let's use lark and drop our custom solutions. Look for more of these opportunities." A read-only survey of `src/krn` the same day (one reader, files and lines for each; nothing replaced yet). The IR text reader is the large one and is in a lane (#ir-text-fate). The rest, by lines removed for the least risk:
1. *Two development dependencies nothing imports:* `xxhash` and `mmh3` (no import in `src`, `tests` or `examples`). Remove them.
2. *A Markdown table built by hand* in `_internals/compat/maturity.py` (about 30 lines), where `kbench.report.markdown.table` is already used next door.
3. *`BoundedMap`* (`_internals/budget.py`, 43 lines, five users): a first-in-first-out dictionary with a lock. The standard library has no bounded map, so this stays unless `cachetools` is admitted for it alone, which is not worth a dependency.

#### [ ] A gate for the whole tree {#tooling-rules-whole-tree}
Waits on mainboard (the first three ISSUES entries of 2026-11-16). **Do.** Once the gate refuses an empty file list or reads it as the whole project against a committed baseline, `krn-rules` with no argument becomes the closing gate. **Check.** A new finding in any file makes a bare `krn-rules` exit 1 twice in a row, and fixing it makes it exit 0.
