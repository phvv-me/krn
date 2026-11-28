## [~] Development tooling {#dev-tooling}
Gate: Implementers and reviewers can run every check they are told to run, on every machine they are sent to.
Files: `src/krn/_internals/spec/build.py`, `src/krn/_internals/spec/schema.json`, `tests/spec/test_spec.py`, `tests/facts/test_dependencies.py`, `tests/facts/test_legacy_omit.py`, `tests/_internals/lease.py` (new), `tests/_internals/test_lease.py` (new), `tests/conftest.py` (one `pytest_plugins` entry), `tests/examples/test_examples.py`, `tests/data/test_sparse.py`, `tests/legacy/test_cutok.py`, `tests/frontend/test_tile_ops.py`, `tests/kernels/designs/gemm_epilogues.py`, `tests/kernels/designs/serving_engine.py`, `examples/` (topic folders, 24 `Milestone:` headers, every `Needs:`), `examples/README.md`, `examples/TRANSLATIONS.md`, `pyproject.toml` (`[tool.ruff.lint.per-file-ignores]` path, new `[tool.mcmr]`), `.github/workflows/ci.yml` (one path), `CONTRIBUTING.md` (rules paragraph, new "Run a hardware round" section), `src/krn/_internals/round/batches/cuda.toml` (new), root `mb.toml` (`krn-rules` task, `mainboard` in `[envs.krn.python.deps]`), `../krn.dev` (4 example pages, `data/spec/krn-spec-0.0.1.json`)

### [~] Green device-free suite {#tooling-green-suite}
Refs: 9

### [~] Example folders without milestone numbers {#tooling-example-folders}
Depends: #tooling-green-suite

### [~] Dataclass helpers {#tooling-dataclass-helpers}

**Do.** Give the two common dataclass shapes one name each in `krn._internals.dataclass`, so a value type or an IR node states its kind once instead of repeating decorator arguments. Asked by the owner on 2026-11-06, who confirmed PY-MODE0005 does not apply (krn has no pydantic). Run after the current build round, since it touches 151 files that other sessions edit.

### [~] Hosts ready for krn jobs {#tooling-hosts}

**Do.** Make every owned CUDA host take krn jobs from one batch file: silo, pedro-cvlab, crimson (GPU 1), gold and purple (an idle card only). miyabi-g is unavailable: it is not in the batch; when it answers it joins as one more `[[jobs]]` with `queue = "held"` after `mb host hold miyabi-g`.

### [~] One GPU, one job {#tooling-gpu-lease}
Depends: #tooling-hosts
Refs: 9

### [~] The lint system, checked {#tooling-lint-check}
Depends: #tooling-rules-gate #tooling-green-suite

#### [~] The type debt {#tooling-type-debt}
Owner, 2026-11-16: agreed, a lane campaign now, `src/krn/math` first, in one of the two agent slots.

#### [ ] Hand-written machinery a library already does {#tooling-library-opportunities}
Owner, 2026-11-16: "let's use lark and drop our custom solutions. Look for more of these opportunities." A read-only survey of `src/krn` the same day (one reader, files and lines for each; nothing replaced yet). The IR text reader is the large one and is in a lane (#ir-text-fate). The rest, by lines removed for the least risk:
1. *Two development dependencies nothing imports:* `xxhash` and `mmh3` (no import in `src`, `tests` or `examples`). Remove them.
2. *A Markdown table built by hand* in `_internals/compat/maturity.py` (about 30 lines), where `kbench.report.markdown.table` is already used next door.
3. *`BoundedMap`* (`_internals/budget.py`, 43 lines, five users): a first-in-first-out dictionary with a lock. The standard library has no bounded map, so this stays unless `cachetools` is admitted for it alone, which is not worth a dependency.

#### [ ] A gate for the whole tree {#tooling-rules-whole-tree}
Waits on mainboard (the first three ISSUES entries of 2026-11-16). **Do.** Once the gate refuses an empty file list or reads it as the whole project against a committed baseline, `krn-rules` with no argument becomes the closing gate. **Check.** A new finding in any file makes a bare `krn-rules` exit 1 twice in a row, and fixing it makes it exit 0.
