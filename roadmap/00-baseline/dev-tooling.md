## [~] Development tooling {#dev-tooling}
Gate: Implementers and reviewers can run every check they are told to run, on every machine they are sent to.
Files: `src/krn/_internals/spec/build.py`, `src/krn/_internals/spec/schema.json`, `tests/spec/test_spec.py`, `tests/facts/test_dependencies.py`, `tests/facts/test_legacy_omit.py`, `tests/_internals/lease.py` (new), `tests/_internals/test_lease.py` (new), `tests/conftest.py` (one `pytest_plugins` entry), `tests/examples/test_examples.py`, `tests/data/test_sparse.py`, `tests/legacy/test_cutok.py`, `tests/frontend/test_tile_ops.py`, `tests/kernels/designs/gemm_epilogues.py`, `tests/kernels/designs/serving_engine.py`, `examples/` (topic folders, 24 `Milestone:` headers, every `Needs:`), `examples/README.md`, `examples/TRANSLATIONS.md`, `pyproject.toml` (`[tool.ruff.lint.per-file-ignores]` path, new `[tool.mcmr]`), `.github/workflows/ci.yml` (one path), `CONTRIBUTING.md` (rules paragraph, new "Run a hardware round" section), `src/krn/_internals/round/batches/cuda.toml` (new), root `mb.toml` (`krn-rules` task, `mainboard` in `[envs.krn.python.deps]`), `../krn.dev` (4 example pages, `data/spec/krn-spec-0.0.1.json`)

Feature summary: the device-free suite is green from any working directory, example folders no longer carry milestone numbers, one rules command separates a crashed gate from a red one, and every owned CUDA host takes a krn job from one batch file with its card leased so two jobs never share it. The decisions and hardware facts agents need are kept as AIZK notes. miyabi-g is unavailable; it joins the batch when it answers.

Shared files and their order. `src/krn/_internals/spec/build.py`: #tooling-green-suite, then #tooling-example-folders, then #quality-scope (evidence feature). `src/krn/_internals/spec/schema.json`: #tooling-green-suite only. `examples/README.md`: #tooling-example-folders, then #example-case-contract. `.github/workflows/ci.yml`: #tooling-example-folders (one path) and #runner-pr (a `concurrency` block), disjoint lines. Root `mb.toml`: #tooling-rules-gate (one task line), #tooling-gpu-lease (one dependency line), each in `[envs.krn.*]`. The evidence feature (`krn-compat`, `krn-coverage`, lane tasks), #intel-gpu (one dependency line) and #coordination (`krn-round`) also edit it, each in its own entry. `tests/conftest.py`: #tooling-gpu-lease adds one `pytest_plugins` entry, after the evidence tasks that edit the file. `CONTRIBUTING.md`: #tooling-rules-gate (the rules paragraph), #tooling-hosts (a new section), disjoint sections. `pyproject.toml`: #tooling-example-folders (one path) and #tooling-rules-gate (a new table at the end).

### [~] Green device-free suite {#tooling-green-suite}
Refs: 9

**Do.** Make `mb run --env krn krn-test` exit 0, and keep the suite green when a single file is started from the workspace root, as every task Check in this roadmap does.

Measured 2026-11-05 through the task: 8 errors, all in `tests/spec/test_spec.py` (the `document` fixture raises `SpecError: m9_text/tokenization/01_cutok_tiles: Milestone: 6 but its folder m9_text is milestone 9`), and 1 failure, `tests/facts/test_dependencies.py::test_vendor_extras_are_platform_scoped` (`KeyError: 'cuda'`: the extras were renamed today to `nvidia`, `nvidia-libs`, `nvidia-dx`, `apple`, `amd`, `intel`). `tests/facts/test_legacy_omit.py` passes under the task but fails when run from the workspace root, because it opens `Path("pyproject.toml")` relative to the working directory.

**Needs.**
- `src/krn/_internals/spec/build.py`: `MILESTONES = 14`, `read_example_header`, `examples` (it sorts by the number in the folder name and requires `Milestone:` to equal it), `build`, `SCHEMA_VERSION = 2`.
- `src/krn/_internals/spec/schema.json` `$defs.example`: `id` and `group` patterns `^m(?:[0-9]|1[0-3])_...`, `milestone` maximum 13.
- `src/krn/_internals/round/roadmap.py` `Roadmap.load()`, `.milestones` (20 today: `# Baseline` ... `# Model research`), `Item.title`.
- `tests/spec/test_spec.py`: line 64 `int(example["group"].split("_")[0][1:])`, line 78 `set(range(14))`, the `Milestone: 14` parameter that must be refused, `test_a_milestone_that_disagrees_with_its_folder_stops_the_build`, `_example`.
- The examples' `Milestone:` headers. The folders still carry the old 28-milestone numbers, so 24 of the 37 headers disagree with this roadmap. New number per folder: `m0_baseline` 0 and `m1_contracts` 1 (unchanged, 13 files), `m2_primitives` 4 (8 files), `m3_profiling` 5 (5), `m4_dense_algebra` 6 (5), `m5_async_execution` 7 (3), `m9_text` 9 (1, today 6), `m10_sparse_algebra` 10 (1, today 7), `m15_attention` 13 (1, today 11).

**Deliver.**
- `build_spec.py`: delete `MILESTONES`; `build()` calls `Roadmap.load()` once and passes `len(roadmap.milestones)` to `examples(folder, milestones)` and `read_example_header(name, docstring, milestones)` (Proposed signatures); the spec gains `milestones: [title, ...]` (the roadmap's milestone titles in order) and `SCHEMA_VERSION = 3`; in `spec.schema.json` the top-level `schema` constant becomes `krn.spec/3`, and `milestones` joins `required` and `properties` (the object is closed with `additionalProperties: false`).
- The folder-equals-header rule is deleted; the rule is "`Milestone:` is a roadmap milestone", with the existing message `` `Milestone:` is a number from 0 to 19, got '20' ``. `examples()` sorts by `(milestone, group, filename)` and never parses `mN_`.
- `spec.schema.json`: `group` and `id` patterns accept any lowercase topic folder (`^[a-z0-9_]+$`, `^[a-z0-9_]+/(?:[a-z_]+/)?[0-9]{2}_[a-z0-9_]+$`), `milestone` keeps `minimum: 0` and loses its maximum, `milestones` added, version 3.
- The 24 headers edited. `tests/spec/test_spec.py` follows: the folder-mismatch test becomes an out-of-range test, the refused `Milestone: 14` becomes `Milestone: 20`, the `range(14)` test reads the roadmap.
- `tests/facts/test_dependencies.py` lists `nvidia`, `nvidia-libs` and `nvidia-dx` (other platform `darwin`), `apple` (`linux`) and `amd` (`darwin`); `intel` is excluded from the check because it is deliberately usable on both. `tests/facts/test_legacy_omit.py` reads `Path(__file__).parents[2] / "pyproject.toml"`.
- `../krn.dev/data/spec/krn-spec-0.0.1.json` regenerated with `mb run --env krn krn-spec`.

**Check.** `mb proc timeout 900 mb run --env krn krn-test` exits 0 with no error or failure. `mb proc timeout 300 mb run --env krn python -m pytest krn/krn.py/tests/facts krn/krn.py/tests/spec -q -p no:cacheprovider --no-cov` also exits 0 from the workspace root. Failure case in `tests/spec/test_spec.py`: a scratch example with `Milestone: 20` makes `examples()` raise `SpecError` ending `` `Milestone:` is a number from 0 to 19, got '20' ``.

### [~] Example folders without milestone numbers {#tooling-example-folders}
Depends: #tooling-green-suite

Amended 2026-11-07 by the manager. The topic rename below is done. The owner then asked for a second level: "maybe we could separate into like subfolders, like working examples and planned examples... It has to be a like isolated script that runs by itself." So examples/ now holds `working/<topic>/...` and `planned/<topic>/...`:
- 68 scripts that run standalone in a fresh process, from any working directory;
- 3 planned scripts, the planned sketches, and the README-only topics;
- `examples/README.md` as the index, with where each example was checked;
- `TRANSLATIONS.md`.
`tests/conftest.py` EXAMPLE_ROOT is `examples/working`. The spec reads both folders under one id space (the topic path without its class folder) and records each example's `status`.
The checks below date from the topic rename. Today's check:
- every `examples/working/**/[0-9][0-9]_*.py` exits 0 alone on the Mac (the two NVIDIA-only probes refuse by name), and on three cards in the full hardware batch;
- no example imports from tests, another example or `krn._internals`, and none writes into the tree;
- `rg --hidden` finds no example path outside examples/ that does not exist, except the historical ones the examples lane listed.
Accepted 2026-11-07 after the split's review, its fixes and the notebooks review. Final counts: 62 scripts and 3 notebooks in working/; 4 planned scripts, plus the sketches and the README-only topics, in planned/.
- On the Mac, every working example exits 0 alone, from /tmp.
- In the full card batch r5 (pedro-cvlab 1568, crimson 2179, silo 214), the example rows show 0 failures on every card.
- The fix lane's mechanical changes (two moves, the 13_rich_errors check, the README notes, the krn.spec/5 bump) were checked by these gates, not by a second review.

**Do.** Rename the 28 `examples/mN_name/` folders to topic names, so moving a feature between milestones never renames files; the `Milestone:` header (set by #tooling-green-suite) is the only link to a milestone. One mechanical task that runs alone, before any example is edited and while no worktree holds `examples/`, `tests/examples/` or `src/krn/_internals/spec/build.py`.

The `mN_` folders are untracked in git (HEAD still lists the old `examples/01_first_kernels/...`), so use plain `mv`; there is no history to follow, and the owner's next commit records the new names.

| Old folder | Topic | Old folder | Topic |
|---|---|---|---|
| m0_baseline | baseline | m14_neural_layers | neural |
| m1_contracts | contracts | m15_attention | attention |
| m2_primitives | primitives | m16_cached_decoding | decoding |
| m3_profiling | profiling | m17_state_space | state_space |
| m4_dense_algebra | dense | m18_media_kernels | media |
| m5_async_execution | async | m19_backend_qualification | backends |
| m6_distributed_basics | distributed | m20_device_networking | networking |
| m7_quantization | quantization | m21_learned_tuning | tuning |
| m8_scientific_math | scientific | m22_language_bindings | bindings |
| m9_text | text | m23_optimizer_research | optimizers |
| m10_sparse_algebra | sparse | m24_precision_training | precision |
| m11_mixed_algebra | mixed | m25_adaptive_storage | storage |
| m12_contour_solvers | contour | m26_spectral_learning | spectral |
| m13_vector_search | search | m27_shared_block_models | shared_blocks |

**Needs.** Every place that spells an old folder or an example id (`rg -n 'm[0-9]+_[a-z]' krn/krn.py` lists them):
- `tests/examples/test_examples.py` (`RUNNABLE` glob `m[0-9]*_*/**/[0-9][0-9]_*.py` becomes `*/**/[0-9][0-9]_*.py`), `tests/data/test_sparse.py` line 35, `tests/legacy/test_cutok.py` line 22, `tests/frontend/test_tile_ops.py` line 22, `tests/kernels/designs/gemm_epilogues.py` and `serving_engine.py` (`Needs:` lines), `tests/spec/test_spec.py` (header strings such as `m1_contracts/arrays/01_saxpy`).
- `pyproject.toml` (the `per-file-ignores` key for `04_print_assert_bounds.ipynb`), `.github/workflows/ci.yml` (the smoke step names `examples/m0_release/installation/01_installed_kernel.py`, a folder that does not exist, so that step fails on GitHub today; it becomes `examples/working/baseline/installation/01_installed_kernel.py`), `CONTRIBUTING.md` (the sentence about `examples/mN_name/topic/`), `src/krn/_internals/spec/build.py` (docstring of `examples`).
- `examples/README.md` topic list, `examples/TRANSLATIONS.md` local-source links, each folder's `README.md` (drop the `M<n>` prefix of its title, since the number now lives only in headers), and the `Needs:` line of every example header (ids lose the `mN_` prefix: `contracts/arrays/01_saxpy`).
- `../krn.dev/src/content/docs/examples/{gemm,elementwise,softmax,online-attention}.md`, each naming one `examples/mN_...` path.

`tests/data/test_sparse.py` points at `m10_sparse_algebra/01_sparse.py` while the file is at `m10_sparse_algebra/formats/01_sparse.py`, so the whole module skips silently today ("research examples are absent"); the new path must make it run.

**Deliver.**
- The 28 renamed folders, `Needs:` ids, tests, `ci.yml`, docs and site pages above.
- Not this task: `roadmap/` (manager-only). It still names old paths in `03-compiler/intel-gpu.md` (4), `02-runtime/devices.md` (2), `01-language/numerics.md` (1) and this file; the report lists them and the manager rewrites them from the table, then checks the roadmap.

**Check.**
- `mb proc timeout 900 mb run --env krn krn-test` exits 0.
- `rg -n 'm(0_baseline|0_release|1_contracts|2_primitives|3_profiling|4_dense_algebra|5_async_execution|6_distributed_basics|7_quantization|8_scientific_math|9_text|10_sparse_algebra|11_mixed_algebra|12_contour_solvers|13_vector_search|14_neural_layers|15_attention|16_cached_decoding|17_state_space|18_media_kernels|19_backend_qualification|20_device_networking|21_learned_tuning|22_language_bindings|23_optimizer_research|24_precision_training|25_adaptive_storage|26_spectral_learning|27_shared_block_models)\b' krn/krn.py krn/krn.dev/src -g '!CHANGELOG.md' -g '!roadmap/**' -g '!node_modules'` prints nothing.
- `mb run --env krn python -m pytest krn/krn.py/tests/data/test_sparse.py -q -p no:cacheprovider --no-cov` reports passes and no skip.
- `find krn/krn.py/examples -name '[0-9][0-9]_*.py' | wc -l` prints 37 before and after.
- Failure case: a `Needs:` left as `m1_contracts/arrays/01_saxpy` makes `krn-test` fail in `tests/spec` with `SpecError` ``... `Needs:` names ['m1_contracts/arrays/01_saxpy'], which are not examples``.

### [x] Trustworthy rules gate {#tooling-rules-gate}

Accepted 2026-11-06 by the manager. The defects were Mainboard's, so they were fixed there instead of wrapped in krn: the gate runs Mainboard's own Ruff whatever the caller's PATH, refuses a file that does not exist (`no file src/krn/nope.py in the project at ...`), and no longer stalls in the stored relation `cuda_capacity_guarded`, whose plan made one krn run take 20 s and the next over four minutes or run out of memory (`packages/mainboard/ISSUES.md` items 1, 5 and 6).

- Root `mb.toml`: `krn-rules = { run = "mb code rules gate --root . --new", dir = "krn/krn.py" }`. No krn wrapper; exit 0 is no new finding, 1 a new finding or a refusal, told apart by the printed line.
- `pyproject.toml`: `[tool.mcmr.rules."ALL-PARA0001"]` excludes `src/krn/arithmetic.py`, whose positional `ceildiv` and `align_up` the Rust and JavaScript starters mirror.
- `CONTRIBUTING.md`: `mb run --timeout 300 --env krn krn-rules <file>` and `... krn-rules --fix <file>`.

**Check.** `mb run --timeout 300 --env krn krn-rules src/krn/arithmetic.py` exits 0 in about 20 s with no `ALL-PARA0001` line; `... krn-rules src/krn/nope.py` exits 1 with the `no file` line and no traceback.

State, 2026-11-16: the gate holds for named files. Called with no file it inspects none and exits 0, and it ran out of memory once at the 2 GB default: #tooling-lint-check items 4 and 5.

### [~] Dataclass helpers {#tooling-dataclass-helpers}

**Do.** Give the two common dataclass shapes one name each in `krn._internals.dataclass`, so a value type or an IR node states its kind once instead of repeating decorator arguments. Asked by the owner on 2026-11-06, who confirmed PY-MODE0005 does not apply (krn has no pydantic). Run after the current build round, since it touches 151 files that other sessions edit.

**Needs.**
- Measured 2026-11-06 over `src/`: `@dataclass(frozen=True, kw_only=True)` 257 times (the value types of AGENTS.md), `@dataclass(frozen=True, slots=True)` 139 times (IR nodes and small records), and 26 other spellings (`frozen=True` alone 9, `slots=True` 7, `eq=False` forms 5, a few combinations), in 151 files.
- `typing.dataclass_transform` (PEP 681), so ty and pyrefly read a helper as a dataclass (keyword-only construction and frozen assignment are still checked). AGENTS.md: no pydantic, `functools.cached_property` for derived facts (so value types take no `slots`), `__post_init__` for invariants. The owner's rule of 2026-10-09: define functions directly, never from a factory or table.
**Deliver.**
- `src/krn/_internals/dataclass.py` with two plain functions, each decorated with `dataclass_transform` and calling `dataclasses.dataclass` with its fixed arguments: `value` (frozen, keyword-only: the value types) and `node` (frozen, slotted: IR nodes). The module docstring says which to use when. The 26 unusual spellings keep their explicit `@dataclass(...)`.
- A mechanical rewrite of the 396 sites (an AST-based script in `/tmp`, imports adjusted per file), and one line in krn's AGENTS.md: "value types are `@value`, IR nodes `@node`".
**Check.** `mb run --env krn krn-ci` passes; `rg -c "@dataclass\(frozen=True, (kw_only|slots)=True\)" krn/krn.py/src` prints nothing; `krn-ty` and `krn-pyrefly` report no new diagnostic. Failure case: a test in `tests/_internals/` shows that a `@value` class refuses a positional argument (TypeError) and a field assignment (FrozenInstanceError), and that a `@node` instance has no `__dict__`.

Triage, 2026-11-12: built, its proof to redo. src/krn/_internals/dataclass.py defines value, node and Record as the Deliver says, and AGENTS.md states @value and @node. Residue: explicit @dataclass(frozen=True, kw_only=True) at src/krn/compiler/capture.py:325, 334 and 344 and in src/stubs/cuda/pathfinder.pyi:10, so the item's rg check prints f…. Next proof: Rewrite the three capture.py lines to @value and exempt src/stubs from the check; run mb run --env krn krn-ci (not run by me).

### [x] Free-threaded krn environment {#tooling-free-threaded-env}

**Do.** Give krn a second environment on free-threaded Python 3.14t, so the checks that need the GIL off run (the roadmap targets 3.14 and 3.14t). Found by the round-3 reviews of #async-threads and #example-1-5 on 2026-11-06: mb.toml declares no 3.14t environment, so their free-threaded rows skip.
**Needs.** Root `mb.toml` `[envs.krn]` (its platforms and its `krn[dev,...]` install); conda-forge's free-threaded build (`python-freethreading`, or `python 3.14.* *_cp314t`); the `mainboard` skill on environments (`mb dep add`, `mb dep install --env`). The marked tests: `tests/runtime/test_async_lifetime.py` (the `free_threaded` case near line 253) and the GIL-off row of `examples/` #example-1-5.
**Deliver.** `[envs.krn-ft]` in the root `mb.toml` with the same packages on 3.14t and the krn tasks it needs (`krn-test` at least, under the same names with an `-ft` suffix if tasks are per environment); the free-threaded tests run in it and skip elsewhere with a reason naming the environment. Packages without a 3.14t wheel are named in the report and left out of that environment, never pinned back.
**Check.** `mb run --env krn-ft python -c "import sys; assert not sys._is_gil_enabled()"` exits 0, and `KRN_HARDWARE=1 mb run --env krn-ft python -m pytest krn/krn.py/tests/integration/test_signpost_refusal.py -k free_threaded -q -p no:cacheprovider --no-cov` passes (1 passed on the Mac, 2026-11-13). Failure case: the same command in `mb run --env krn` skips with "the signpost refusal applies only on a free-threaded build with the GIL off".

Triage, 2026-11-12: built, its proof to redo. Root mb.toml [envs.krn-ft] exists (line 695). Run here: mb run --env krn-ft python reports 3.14.10 with the GIL disabled. M0-logs/krn-ft-test.log reads 85 passed, 1 skipped, 686 deselected. tests/runtime/test_async_lifetime.py is gone. The GIL-off test (tests/integration/test_signpost_refusal.py) s…. Next proof: mb run --env krn-ft krn-hardware -k free_threaded on the Mac (Metal lane).

Verdict, 2026-11-13: Re-run by the manager 2026-11-13 on the Mac: krn-ft reports 3.14.10 free-threading with the GIL off, and the signpost test passes in krn-ft (1 passed). Accepted.

### [~] Hosts ready for krn jobs {#tooling-hosts}

**Do.** Make every owned CUDA host take krn jobs from one batch file: silo, pedro-cvlab, crimson (GPU 1), gold and purple (an idle card only). miyabi-g is unavailable: it is not in the batch; when it answers it joins as one more `[[jobs]]` with `queue = "held"` after `mb host hold miyabi-g`.

**Needs.**
- `mb host list` (today all five are `provisioned`; purple reports `disk: 15 GB free at /home/pedro/.mb-jobs, a target wants 20`), `mb host list <host> --facts|--gpus`, `mb host setup <host> --env krn`, `mb host sync <host> --env krn`, `mb job submit --batch FILE [--estimate] [--wait] [--only a,b] [--set name=value]` (TOML: `name`, `[vars]`, `[defaults]`, `[[jobs]]` with `target`, `command`, `fetch`, `runtime_s`, `env`; `packages/mainboard/src/mainboard/batch/spec.py`), `mb job show <batch id> --wait --timeout`, `mb job list --batch <id> --json` (rows carry `state`, `host`, `name`, `handle`).
- Root `mb.toml` `[envs.krn]` (platforms `osx-arm64`, `linux-64`, `linux-aarch64`; Linux installs `krn[dev,nvidia,perf]`), the host exports (crimson and purple set `CUDA_VISIBLE_DEVICES` to a card UUID), `krn-hardware` (`pytest -m hardware --require-hardware`, `KRN_HARDWARE=1`), pytest options `--junitxml` and the plugin option `--compat-out DIR` (`tests/_internals/compat/plugin.py`).
- The mainboard skill, `.agents/skills/mainboard/SKILL.md` ("Dispatch and settle").

**Deliver.**
- Each of the five hosts set up (first time) or synced with `--env krn`, and `mb host list <host> --facts` free of a blocking finding. Stop rule: if a finding blocks setup (purple's disk today), drop that host from the batch, say why in the runbook, and do not clean a host's disk without the owner.
- `src/krn/_internals/round/batches/cuda.toml` (Proposed path): `name = "krn-cuda"`, `[vars] select = "cuda"`, `[defaults] env = "krn"`, `runtime_s = 900`, `fetch = "krn/krn.py/tmp/cuda"`, and one `[[jobs]]` per host whose `command` is `mb run --env krn krn-hardware -k '{{ vars.select }}' --junitxml=tmp/cuda/<host>.xml --compat-out=tmp/cuda/<host>` with `<host>` written out per job (paths are relative to `krn/krn.py`, the task's `dir`; the single quotes keep the TOML string valid). One file runs the device tests of any feature through `--set select="cuda and sparse"`.
- `CONTRIBUTING.md` section "Run a hardware round": check idle cards (`mb host list purple --gpus` before including purple), `--estimate`, submit, watch with `mb proc timeout 3600 mb job show <batch id> --wait --timeout 3500` in the background, `mb data lake ingest krn/krn.py/tmp/cuda` then `mb data lake evict`, and the miyabi-g rule above.

**Check.** `mb job submit --batch krn/krn.py/src/krn/_internals/round/batches/cuda.toml --estimate` lists one row per host and no spend. Then `mb job submit --batch krn/krn.py/src/krn/_internals/round/batches/cuda.toml --yes --wait` settles one job per host, and `mb job list --batch <id> --json` shows every row settled with `tmp/cuda/<host>.xml` fetched. Failure case: `... --only 'nothing*' --estimate` exits non-zero with `no job named 'nothing*' in this batch; it declares silo, pedro-cvlab, crimson, gold, purple`.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): clear silo's and gold's stale queues after checking each run is dead; purple stays out until its disk and card are checked.

State, 2026-11-13: silo, pedro-cvlab and crimson (GPU 1) took krn jobs in card round 15 (95 of 95 examples each) after `mb host sync`. Open: gold and purple, and every dispatch since the lake drive failed on 2026-11-13.

### [~] One GPU, one job {#tooling-gpu-lease}
Depends: #tooling-hosts
Refs: 9

**Do.** Make krn's CUDA hardware tests hold Mainboard's card lease for the whole run, so two jobs queued on one card run one after the other instead of measuring beside each other. Collection and `--collect-only` never take it.

**Needs.**
- `mainboard.trials.CardLease.acquire(card, *, home=None, ttl=...)` and `Busy` (`packages/mainboard/src/mainboard/trials/running/lease.py`): one lease file per physical card UUID per host in the user's cache, a stale lease reclaimed, a live one refused with `Busy` (pid and age in the message); `release()`. It refuses at once and does not wait.
- `krn.hw.system.System.detect().default_gpu` (`Device.uuid`, `Vendor.NVIDIA`): the card the `gpu` fixture opens. `tests/conftest.py` (`pytest_plugins`, the `cuda` and `hardware` markers added in `pytest_collection_modifyitems`, `--require-hardware`).
- `mainboard` is not importable in the `krn` environment today (`ModuleNotFoundError`). Workspace packages an environment imports are named in it (`mainboard = "*"` in root `mb.toml`).
- pytest-timeout applies to fixture setup (`timeout = 300`), so the wait cannot live in a fixture.

**Deliver.**
- Root `mb.toml` `[envs.krn.python.deps]`: `mainboard = "*"`. Edit it in a quiet window (no other `mb run --env krn`), then `mb dep install --env krn`, and `mb host sync <host> --env krn` for the five hosts. GitHub's standalone job installs no Mainboard and still guards the "no pydantic" rule of AGENTS.md.
- `tests/_internals/lease.py`: `hold(card: str, *, wait_s: float, poll_s: float, home: Path | None = None) -> CardLease`, retrying `CardLease.acquire` while `Busy`, logging `waiting for the card lease held by pid N (S s)` every 60 s and raising `Busy` when `wait_s` passes; and a plugin whose `pytest_runtestloop` hook wrapper (outside any test timeout) calls it with the default card UUID when `KRN_HARDWARE=1`, the run is not `--collect-only` and any selected item carries the `cuda` marker, logs `card lease <uuid> acquired after S s`, and releases in `finally`. Proposed: `wait_s = 7200`, `poll_s = 5`; on expiry the session ends with `pytest.UsageError(str(busy))`, never a skip. If `mainboard` cannot be imported (`try/except ImportError` at module top) and CUDA tests are selected, the plugin raises `pytest.UsageError("CUDA hardware tests take Mainboard's card lease; run them through mb run --env krn krn-hardware")`. No card visible: it does nothing and the `gpu` fixture skips as today.
- `tests/conftest.py`: `pytest_plugins` gains `"tests._internals.lease"`.
- `tests/_internals/test_lease.py`: a lease held in the test blocks `hold(..., wait_s=0.5, poll_s=0.05, home=tmp_path)` with `Busy` naming the holder's pid, and is acquired after release; the plugin does nothing under `--collect-only`.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/_internals/test_lease.py -q -p no:cacheprovider --no-cov` passes. On silo, `mb job submit --on silo --name lease-a --yes -- mb run --env krn krn-hardware -k cuda` and the same as `lease-b`, both at once: `mb job logs lease-b` shows `waiting for the card lease` and then `acquired`, the `acquired` line of `lease-b` is later than the end of `lease-a`, and both exit 0. Failure: the unit test's `Busy` after the wait, and the `UsageError` text when `mainboard` is hidden.

### [x] krn notes in AIZK {#tooling-aizk}

**Do.** Give agents durable krn context in AIZK (up and answering on 2026-11-05): the accepted decisions, the compiler route and the hardware facts, as notes the manager can recall.

**Needs.** The aizk skill (`.agents/skills/aizk/SKILL.md`: specific titles, repository paths, corrections recorded as notes), the `mcp__aizk__keep` and `mcp__aizk__find` tools, the 19 accepted Decision items (`rg -o '#[a-z0-9-]+ \.decision' krn/krn.py/roadmap`), `krn/krn.py/roadmap/route.md`, `~/.aizk-pending/devlog-krn-hw-2026-11-02.md`, and the machine facts of this date: Mac mini Apple M4 Pro (CPU and Metal), silo RTX 5080 sm_120a with an Intel UHD 770, Level Zero loader 1.33.1 and Intel's GPU driver 26.35, pedro-cvlab RTX 4090 sm_89, crimson RTX 3090 sm_86 (GPU 1 only), gold GB10 sm_121 aarch64, purple RTX A5000 (shared, check it is idle), miyabi-g GH200 sm_90a unavailable. Recall already holds a 2026-11-05 note on the roadmap review; do not repeat it.

**Deliver.** Five notes kept with `mcp__aizk__keep` (private scope), each titled as below, one paragraph per item with its roadmap id in `#id` form, one sentence of the decision as the roadmap states it, and the file path under `krn/krn.py/roadmap/`:
- "krn workflow, release and names decisions, 2026-11-05": `workflow-authority`, `release-scope`, `release-identities`, `decision-compute`.
- "krn language and numerics defaults, 2026-11-05": `api-literal-decision`, `decision-native`, `acc-f32-decision`, `error-delivery-decision`, `error-output-decision`, `error-admission-decision`, `error-lane-decision`, `launch-placement-decision`.
- "krn compiler route and backends, 2026-11-05": the Decision and the backend table of `route.md`, citing `done-compiler`.
- "krn later-milestone directions, 2026-11-05": `text-units`, `bindings-order`, `decision-bindings-runtime`, `serve-research-direction`, `la-forward`, `decision-index-lifecycle`, `async-direction-decision`.
- "krn hardware and hosts, 2026-11-05": the machine facts above and the lessons of the 2026-11-02 devlog (pyhwloc is sdist-only and belongs to the opt-in `probe` extra; tests must be hermetic per platform), each stated as a dated observation to verify with `mb host list --facts`.
Keep the 2026-11-02 devlog itself as a sixth note. Write the five bodies to `/tmp/krn-aizk/<n>.md` first so the check can read them.

**Check.** `mcp__aizk__find` with `web: "off"` for "krn compiler route" returns the compiler note, and for "krn numerics defaults" returns the language note, each as a `Source excerpt` with its document id. From the workspace root, `for id in $(rg -o '#[a-z0-9-]+ \.decision' krn/krn.py/roadmap -N --no-filename | cut -d' ' -f1 | tr -d '#'); do rg -q "#$id\b" /tmp/krn-aizk || echo "missing $id"; done` prints nothing. Failure: a decision id that no note names prints `missing <id>` and the task is not done.

### [x] Decided: Mainboard dev {#tooling-decision-mainboard-dev .decision}

mainboard joins only the krn development environment in mb.toml, for its GPU card lease; krn itself keeps no pydantic dependency. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [~] The lint system, checked {#tooling-lint-check}
Depends: #tooling-rules-gate #tooling-green-suite

**Owner, 2026-11-16: "check the lint system clearly to ensure it works."** Checked the same day on the Mac: every task of `krn-fast` and `krn-rules` run alone with a bound, then each tool run on a file of deliberate violations. Logs are in the session folder `/tmp/krn/lint`.

**What works.**
- *Ruff.* `krn-ruff` and `krn-format` pass over 1,826 files in under a second. On the canary file ruff reported 21 findings: unsorted and unused imports, every banned `typing` name, `from __future__ import annotations`, `typing.get_type_hints`, an `Any` annotation, `print`, a bare `except`, a blind `except Exception`, an unused local and a blanket `type: ignore`.
- *The type checkers catch a wrong type.* ty and pyrefly both report an `int` returned as `str`. pyrefly does so only under krn's configuration: on a file outside the project it falls to its `basic` preset and reports nothing.
- *`mb run --timeout` ends a whole task chain.* A timed-out `krn-ty` exits 124 and leaves no process.

**What did not work.**
1. *`ty` never finished, so `krn-fast` and `krn-ci` never did.* ty 0.0.101 spins on one function: `expn` in `src/krn/math/exponential_integrals.py`, a new file of the math lanes, whose parameters are `F | float` and whose body returned four nested `math.where` calls. Found by timing ty on each of the 1,774 files (one timeout, and `math/information.py` at 12 s), then on each function, then on edits of `expn`: with plain `F` parameters it checks in 0.6 s, and with the selects written as named steps in 0.1 s. Edits of the loop it calls change nothing.
2. *Eleven `ty` processes were still alive* from earlier `krn-fast` runs whose sessions had ended, with launchd at the root of each chain. The oldest was 2 days 15 hours old, and three were using a whole core each for 10 to 14 hours. They were stopped.
3. *The type gate is red and nobody saw it,* because ty ran before pyrefly and never returned. pyrefly: 1,304 errors in 3.7 s (364 in `src/krn/math`, 144 in `src/krn/frontend`, the rest mostly in tests and examples; 197 on 2026-11-07). ty, once it finishes: 1,176 diagnostics in 15 s (445 `invalid-argument-type`, 138 `invalid-assignment`, 134 `invalid-return-type`). The last full pass of `krn-fast` on record is 2026-11-12.
4. *`krn-rules` called bare inspects no file.* The task is `mb code rules gate --root . --new` and is meant to be given files, as #tooling-rules-gate says. With none, the gate has nothing to report and exits 0, so a closing round that runs it bare is always green. Over two named files it printed 75 lines and exited 1. `mb code rules check` lists 17,745 findings of 97 rules in the tree (3,304 absolute imports of krn's own modules, 2,718 docstring findings) and always exits 0, so no command gates the whole tree.
5. *The rules engine ran out of memory once in three whole-tree runs* at its 2 GB default, the behavior #tooling-rules-gate closed on 2026-11-06, in another relation. With `--memory 6GB` it finishes.
6. *The rules engine skips ten files* ("the Python grammar misreads 10 valid files"), `frontend/kernel.py`, `tensor.py` and `tile.py` among the five it names.
7. *The Stop hook passed a gate that had not finished.* `.agents/hooks/refactor_new.py` runs `krn-fast` when a turn edited krn, under `mb run --timeout 240` and a Python timeout of the same 240 s, and it read a timeout as a pass. When the Python timer won it killed only `mb`, which left the checker running: the shape of the eleven processes of item 2 (a `mainboard run` with no parent, then `pixi`, then `ty`). So from the day the math file landed, every krn turn stopped with the gate unchecked, which is how item 3 gathered. Its rules half also passed on a timeout, and on a crash that printed only to stderr.
8. *Not caught by ruff on the canary,* and left to the rules gate, which could not be tried on a file outside the tree: a `-> object` annotation, parameters with no annotation, a separator comment, and a `nvidia` identifier.

**Done the same day.**
- `expn` writes its selects as named steps, with the signature unchanged. `ty check` now finishes on the whole tree in 15 s, and `tests/integration/test_math_special_exponential_integrals.py` passes on `apple_m4` and `neon` (2 passed).
- Root `mb.toml`: `krn-ty` runs under `mb proc timeout 600`, and `krn-fast` runs pyrefly before ty, so one hung checker cannot hide the other. Checked: the bounded task exits 124 after 600 s on the old file and leaves no process.
- The Stop hook waits 30 s longer than `mb run`'s own bound, and holds the turn on a timeout or on any failing exit. While the type debt was open it held every turn that edited krn once, showing pyrefly's count; since 2026-11-16 (late) `krn-fast` exits 0 and it holds only a turn that adds a finding.
- Five entries in `packages/mainboard/ISSUES.md` (the bare gate, the memory limit, the skipped files, a task that outlives its caller, the hook).

#### [~] The type debt {#tooling-type-debt}
Owner, 2026-11-16: agreed, a lane campaign now, `src/krn/math` first, in one of the two agent slots.

State, 2026-11-16. A triage of `src/krn/math` (one reader; `type-debt-math.md` in the session study) placed all of its 364 pyrefly errors and 353 ty diagnostics in 15 groups by cause. The first group is fixed: 21 `@kernel` helpers declared an unbounded `[F]` and now declare `[F: FloatingPoint]`, which took pyrefly from 1,304 to 1,089 and ty from 1,176 to 1,014, the 215 and 162 the triage counted. Checked on the Mac's devices for eight of the nine files: each of their test files passes in 5 to 15 s, and the texts of the 192 working examples are unchanged. The ninth, `test_math_zeros.py`, does not finish in 150 s with or without the change, which is why a run of all nine never ended: a stack taken at 70 s is inside capture, about a hundred frames deep in nested `where` calls (`where_call`, `arm`, `expr`, `visit_Call`, ending in `fresh`). These are the zero-finding compile timeouts already on the Mac suite's list, a defect of capture and not of a checker, and one more case for #ir-operation-functions and #ir-values. Not diagnosed further. The groups left in the folder, largest first:
- *`F | float` parameters passed to operations that take `F`* (`abs`, `pow`, `isfinite`, the unary and binary forms; 81 pyrefly and 83 ty, 49 functions). Owner, 2026-11-16: "Can't we just use the T: R (Real) for these types?" Yes: `krn.types` has the number sets (`R` is `Float | Z | float`), and no signature uses one as a bound today. Tried on one operation: with the scalar overload of `abs` bounded by the reals, its 25 findings in each checker go to 0, and the totals fall by 12 and 10, the rest moving on to the next operation that takes `F` only. So the fix is the bound on the scalar forms of `abs`, `pow`, `isfinite` and the unary and binary forms, with no new overload. In `math/__init__.py` the letter `R` is the rank parameter of 75 signatures, so the set is imported there under its double-struck spelling or the rank parameter is renamed: decided while building. The trial was put back; the lane applies it.
- *ty widens a type parameter to its bound in a return* (40, ty only) and *host arrays passed to a kernel typed `Vector[F]`* (20, ty only): checker limits, for an upstream report after a reduction with no krn import.
- *A float literal in a conditional joins `F`* (`directed.py`; 14 and 12).
- *Five unary forms whose result is not the operand's type* (`isinf`, `signbit`, `modf`, `frexp`, `sincos`; 8 and 8): a wrong contract, not a wrong result.
- Smaller ones: a scalar overload for `bitcast` (6 and 6), `square` on a union bound (11 and 1), a kernel ty sees as a bare function (12, ty only), literals into typed parameters (7 and 4), `Kernel`'s host call typed `Return | None` (9, pyrefly only), `launch_rule`'s tuple (4 and 4), `_reduce` compared with float32 constants (7), `isfinite`'s narrower implementation (2), a NumPy stub (1).
Next in the lane: the literal and contract groups, then the same triage for `src/krn/frontend` (144 pyrefly errors), `lib`, the tests and the examples.

State, 2026-11-16 (night; the manager alone, owner: "Let's try to fix all lint and type issues now, understanding the problem and looking for a general solution"). Whole tree: pyrefly 1,075 to 547, ty 1,008 to 594, with no ignore added and one cast, stated at its site (`Placed.__call__`). The method: group the findings by cause (`type_groups.py` in the session study), run the construct in a kernel on `apple_m4` against NumPy, then make the annotation say what the compiler does. Three groups were compiler bugs, not typing:
- *A literal had no type inside a composed operation.* The rule that keys a call (M-4: a Python number takes the type of the typed operand beside it) was not applied to the body the call expands, so `math.yn(2.0, x)` failed with "floor has no portable form" and `math.gcd(x, 12)` with "type parameter `X` is unbound". `lower_operation` now hands the body its literals in the type of the key (`adopted_literals`, the helper rule, which now also ignores a condition as the key does). A call with Python numbers only is refused by that reason ("`floor` is called with Python numbers only ... give one a type, as in T.f32(2.5)"). With that, a body under `@Binary` takes `F`, not `F | float`: 37 definitions, and `jv` and `yv` take the form (their manifest kind is now a value).
- *A Python integer on the left of a shift printed invalid IR.* Capture typed `1 << n` as a Python int and the printer as the count's type, so metal-as refused the text. Capture now gives it the count's type, as every other operator gives a literal.
- *`krn.simd` declared tiles it refuses.* The five functions take packed words and give a word (`(a: P, b: P) -> P`), and `abs_diff`'s overloads named dtype objects where the types belong. The text of example 460 gains one named slot for each argument (a store and a load the vendor compiler removes) and no other change.
The typing fixes, each general:
- *`Placed[P, R]`* carries the kernel's result type through a placement (`kernel[device](...)`), bound through `self` as `Kernel.__call__` binds it (102 findings).
- *Indexing.* `Tensor.__getitem__` takes a tuple of any rank for a scalar, and `__setitem__` its scalar form (109).
- *`empty_like`* by overloads on `dtype`, and *`items(tensor)`* by overloads on the rank (74).
- *Integer operators on `Tile`* (`& | ^ << >> % //`, their reflected forms and `~`), one typed declaration that each operator names; kernels took them already, the class did not say so. A shift count on a scalar is any integer.
- *A parameter may be a number type or its tile*, `u32 | Tile[u32]`: capture binds it as it binds `U | Tile[U]` and refuses another element type by name. `philox4x32` and `dropout` now say u32, where they declared any integer and refused all but one, and philox's body converts with `.to`, which a scalar and a tile both have (about 170 findings; the three philox examples differ in line tables only).
Gates on the combined tree: ruff and format clean, the public manifest regenerated, the 1,010 texts of the 192 working examples unchanged in code except example 460 above, `krn-test` 231 passed, and the hardware suite on the Mac: 1,809 passed, 306 skipped and 7 failed of 2,123. Five failures are timeouts of `tests/integration/test_math_zeros.py`, the capture hang that was open before this round; one was a refusal that no longer said "float" after the bounds were renamed to `fp` (the bound's word and its `.to(T.f32)` hint are fixed, and the test passes); one was a torch `AcceleratorError` on MPS in `test_torch_interop.py`, which passes when its file runs alone (19 passed). Second reader and a card run on NVIDIA pending.
Later the same day: two test typings fixed (547 to 544), and the reductions typed as rank-0 tensors with one backend hook (#scalar-number-sets; 544 to 527, ty 573). The reduction line below is closed but for a helper declared `-> F` that returns `x.sum()` (#tower-decisions, 2).
Evening of the same day: a kernel call's keyword is typed as an argument or a number type that binds a type parameter (`A=T.f16`), and a type under a name that is no type parameter is refused by that name; `Tensor.prod` is declared as the kernel form it is. Totals after T1 and T2 of #number-tower and these: pyrefly 523, ty 569.
State, 2026-11-16 (late; the manager, with two Haiku lanes for the tests and the examples). `mb run --env krn krn-fast` exits 0: ruff and format clean, pyrefly 0 errors, ty 0 errors and 0 warnings, from 523 and 569. No ignore, no cast and no `object` was added. ty moved to 0.0.104, which fixes our own ty#4983. What closed the rest, by cause:

State, 2026-11-16 (evening, after the number tower's T3 and T4). `krn-fast` exits 0 on the whole tree: ruff, the format check, pyrefly with 0 errors and ty with all checks passed, with no ignore, no cast and no new scoped exception. The new tests showed 4 typed forms the surface lacked, each now stated: the parts and the conjugate of a complex tile, `hypot` of tiles, a Python `complex` as a launch argument, and a complex number as a compiler operand. The house rules gate on the files of the day leaves findings of 4 kinds, each by design: a row module holds one function a row, so it passes the member ceiling; a kernel body reads no module variable, so its thresholds are literals at their use, as in `directed.py`; `krn.math` reads its own private machinery; and 5 complex bodies hold 11 or 12 statements of arithmetic.

State, 2026-11-16 (late evening, after the conversion with a rounding mode, the complex literal and the review's fixes). `krn-fast` still exits 0 on the whole tree, with no ignore, cast or scoped exception added. The typed surface grew where the new tests asked: `to` takes a rounding mode on a scalar, a tile and a tensor; the operators of a float and of a complex value take a `complex`; a store and `pow` take one; `div` has a form closed over the complex numbers. One program the compiler refuses has no test, because the checkers refuse it first: a local integer named `rd` passed as the mode of `to`.
- *Catalog intrinsics are objects.* `atomic_block`, `atomic_system`, `cache`, `half2`, `bfloat162`, `mbarrier`, `async_copy`, `bulk` and `dsmem` are typed namespaces in `krn.lang.nv`, imported by the ten files that used the bare names, and the `# noqa: F821` comments are gone.
- *Number sets are classes.* `ℤ = Integer`, `ℝ = Ordered`, `ℕ = uint`: a union as a bound made both checkers refuse the arithmetic of a body. `Ordered` states `+ - *` and negation on its own type, so a function bounded by ℝ computes in its body. The forms take ℝ, and three more forms say what a function gives: `Predicate` (a `u1`), `Pair` (two values) and `Scaled` (a value and an `i32`).
- *A typed literal has a spelling.* `x.dtype(1.0)` is `1.0` in the element type of `x` (capture's `method_dtype`, same lowered code as the bare literal), and `math.where(c, a, 1.0)` types where `a if c else 1.0` cannot; the twelve conditionals of `directed.py` are nested `where`.
- *The kernel decorator has three overloads*: an entry kernel is a `Kernel[P, R]`, a scalar or generator callee keeps its own function type, and anything else is a `Kernel`. `Kernel.__getitem__` binds the result through `self` as `__call__` does, and takes a `TileShape`.
- *The host factories agree with their overloads.* The first parameter of `zeros`, `eye` and `arange` is positional only, since the kernel form and the host form name it differently and neither name ever worked as a keyword. `empty(n)` with one length is a vector. An overloaded implementation is typed with bare containers, and its overloads carry the public types (`tensor`, `asarray`, `lib.matmul`, `spmv`, `spmm`, `Device._full`).
- *Operators read the rank pairs first.* `Tile.mul` and its seven siblings listed the same-rank form before the (2, 1) and (1, 2) forms, so a matrix times a vector joined the two ranks into a union and lost the rank of the sum after it. f64 and integer tiles have their `@`, and a generic float product is a `Tile[fp]`.
- *Real defects the checkers found.* `Device` has no `name` (two call sites read `device.name` on a refusal path; now `device.adapter.name`). `Builder.shared_names` was declared twice with two key types and used as both; it is now `shared_names` (by first path element, for bounds messages) and `shared_first` (by path, for the lifetime check). `launcher(type_arguments=)` named the dtype class of `krn.facts.targets` where the compiler's is meant. The CPU backend called `stream.launched()`, which only its own stream class had; it calls `record()`. `HOST.triple` was a property over a class attribute; the dialect declares both as abstract properties.
- *Signatures that refused what the compiler takes*: a runtime integer as a shuffle source, delta or lane mask; a comparison as a warp predicate; `bitcast` of a Python number and `Scalar.view`; `Tensor.permission`, `strides` and `map`; `Tile.ein` with an operand and `op=`; `dropout` by overloads; `debug.capture` of a kernel that returns; `requires` keeps the kernel's type; `assert_close` of a NumPy scalar; `math.where` with the literal first. `math.avg` is a declaration over `Integer | Packed`: every integer and packed type has a row, and its body never ran, on the host or in a kernel.
- *Stubs*: `Buffer.from_handle` in `cuda.core` and `newBufferWithBytesNoCopy_length_options_deallocator_` in `Metal`.
- *Typed spellings in tests and examples*, where the spelling was not the subject: `T.f32(9.0)` for a literal bound to a typed parameter of a plain helper, `T.u1(v > 0.5)` for a comparison returned as `u1`, `T.i64` for the loop index a helper takes, an annotated `krn.Matrix` for the result of `krn.tensor`, a full DLPack signature on two producers.
- *Scoped exceptions, the owner's to confirm.* 47 files keep findings that are correct: 37 show code krn refuses, written wrong on purpose, and 10 use an idiom Python's type system cannot state (a Python number for a typed scalar parameter through `functools.partial` or a `@struct` constructor, a comprehension returned as an array, a kernel passed as an argument, a block template registered at run time, a full reduction returned as its scalar, and one test that keeps a miscompile's body as it was found). `pyproject.toml` relaxes, for each file, only the rules it trips, in each checker, with the reason above each block: the form the refusal-set test already used for ty. `/tmp/krn/study/exceptions_config.py` in the session study wrote them from the checkers' own table.
A trial that was undone: scalar comparisons typed `-> u1`, as a kernel gives, removed 10 findings and added about 60 (`max`, `sorted` and every `x if a < b else y` over a NumPy protocol), so comparisons stay `bool` and a predicate parameter takes `u1 | bool`.
Gates on the combined tree: `krn-fast` exits 0; the public manifest matches; the text gate has 1,010 texts of 192 examples, none failed and none changed in code (three examples moved in their line tables only); `krn-test` 230 passed and 1 skipped; the hardware suite on the Mac 1,788 passed, 306 skipped, 1 expected failure and 1 failed (`test_torch_interop` opcheck on MPS, which fails in a full run and passes alone, as before), with `test_math_zeros.py` deselected for its standing capture hang; the capture census has 16,677 cells, of which 21 moved from admitted to refused, every one a call with Python integers only: `avg` (3, refused as every declaration refuses a call with no typed operand) and the six directed `add_r*` and `mul_r*` (18, where `where` refuses an int arm beside a float arm that the conditional took). Second reader and a card run on NVIDIA pending.
Open after this round: a literal for a typed scalar parameter has no typed form short of `T.f32(...)`; `krn.tensor(x)` has a free rank that pyrefly pins to any rank when nothing names one; the class-level rank parameter is still `R` in `Tile` and `Tensor` (#scalar-number-sets).
What is left (547 and 594 when this was written), by cause, largest first:
- *Catalog intrinsics have no Python object* (72: `atomic_block`, `cache`, `half2`, `bfloat162`, `mbarrier`, `async_copy`, `dsmem`, `bulk`, `atomic_system`). A kernel writes a bare name that capture resolves, so every use carries `# noqa: F821`. Owner decision: give them importable typed names under `krn.lang.nv`.
- *A full reduction is a scalar in a kernel and a rank-0 device tensor on the host* (about 40: `out[0] = x.sum()`, `-> f32: return x.sum()`). One annotation cannot say both. Owner decision: type the full reduction as `Tensor[E, L[0]]` and let an element store take it, or split the kernel form.
- *A conditional with a literal arm returned as `F`* (`a if c else 1.0`, 13 in `directed.py` and the `recip_*` helpers), and *examples that show a refusal on purpose* (about 20): correct findings, they stay.
- *Functions that return `X | Tile[X]` whatever they are given* (`checked_*`, `math.max`, `math.min`, `clip`, `square`, `bitcast`): overloads or a form per bound, since a bound cannot be a parameter of a form.
- Small groups: `Sensors.__replace__` with an unpacked mapping (19, one line), a test attribute `permission` (14), the two `Placed` overload findings, `where` with mixed arms (6), nine overload sets whose implementation is narrower than an overload.
**Do.** Triage the 1,304 pyrefly errors and the 1,176 ty diagnostics into the four classes of 2026-11-07 (a missing package or stub, a checker limit, a real defect, test typing), with a second reader, then fix by folder: `src/krn/math` first, since new math files are still being written against it. **Check.** `mb run --env krn krn-fast` exits 0, and every lane's closing gate is the whole `krn-fast`, not ruff on its own files.

#### [x] The ty hang, upstream {#tooling-ty-hang}
Done 2026-11-16: [astral-sh/ty#5041](https://github.com/astral-sh/ty/issues/5041), "Check time grows exponentially with the nesting depth of calls to an overloaded generic function". The cause is wider than first read: the union parameters only add to it. A valid 26-line file with no import but `typing`, eight nested calls of a generic function with two overloads, checks in 12.5 s on ty 0.0.104 (0.38 s at six calls, 96 s at nine, 0.04 s when the second overload has no union, 0.03 s as named steps). Both runs were repeated by a second reader before posting, and the tracker was searched with twelve phrasings (the nearest, #3180, is linked in the issue). The `expn` fix and the comment in root `mb.toml` name the issue, and the bound on `krn-ty` stays until a release fixes it. Also ours: `expn` passes `F | float` values to helpers that take `F`, a type error ty reports and part of #tooling-type-debt.

**Do.** Reduce the `expn` case to a file with no krn import (a bounded type parameter in a union with `float`, passed through nested calls of an overloaded generic function) and file it by the rules of the `upstream-issues` skill, after a second reader reruns it. The 54 other `F | float` parameters in `src/krn/math` are the same shape at a smaller depth. **Check.** The issue link is recorded here.

#### [ ] Hand-written machinery a library already does {#tooling-library-opportunities}
Owner, 2026-11-16: "let's use lark and drop our custom solutions. Look for more of these opportunities." A read-only survey of `src/krn` the same day (one reader, files and lines for each; nothing replaced yet). The IR text reader is the large one and is in a lane (#ir-text-fate). The rest, by lines removed for the least risk:
1. *Two development dependencies nothing imports:* `xxhash` and `mmh3` (no import in `src`, `tests` or `examples`). Remove them.
2. *A Markdown table built by hand* in `_internals/compat/maturity.py` (about 30 lines), where `kbench.report.markdown.table` is already used next door.
3. *`BoundedMap`* (`_internals/budget.py`, 43 lines, five users): a first-in-first-out dictionary with a lock. The standard library has no bounded map, so this stays unless `cachetools` is admitted for it alone, which is not worth a dependency.
4. *An exclusive file lock by `flock`* in `_internals/artifacts.py` (about 20 lines), which `filelock` does; the shared lock of `device_locks.py` has no equivalent there. Not worth a dependency either.
5. *Float bit helpers* in `nvvm/literal.py` and `profile/precision.py` (about 20 lines) that `ml_dtypes` and NumPy's spacing give. The ones in `facts/catalog.py` stay: they are the independent oracles.
6. *Hand-written `to_dict` and `from_dict`* (31 definitions in 13 files, 150 to 250 lines by estimate): output is `dataclasses.asdict`; typed loading would want a new library. They hold on-disk schemas with versions, so each is checked by a byte-equal round trip of stored receipts before it goes.
7. *The index-string parser of `frontend/ein.py`* (about 80 of its 268 lines): a second grammar for Lark, once Lark is weighed as a core dependency, since `.ein()` is public. Its hand-written error guidance must survive.
8. *The `asyncio` window, slots and drain* (161 lines) against the standard library's semaphore and task group, to read before deciding.
9. *Apple counters through `ctypes`* (`hw/apple`, 60 to 80 lines) that PyObjC, already in the `apple` extra, reaches.
10. *The `native_*` half of `_internals/cuda`* (7 files, 288 lines) beside the `core_*` half: to check on a card whether cuda.core now covers it. The package docstring there still says its tests run "against a fake device", which the rules forbid: stale text to fix.
Not taken: the LLVM text container of `_internals/nvvm` (300 to 400 generic lines of 11,432) onto `llvmlite.ir`. It would change every printed byte, and whether llvmlite spells AIR's typed pointers and the NVVM and AIR metadata is unknown; it is a question for step L4, not a cleanup.
**Check.** Each replacement names its gate before it starts (the working examples' texts unchanged, a byte-equal round trip, or a device test), and states the lines before and after.

#### [ ] A gate for the whole tree {#tooling-rules-whole-tree}
Waits on mainboard (the first three ISSUES entries of 2026-11-16). **Do.** Once the gate refuses an empty file list or reads it as the whole project against a committed baseline, `krn-rules` with no argument becomes the closing gate. **Check.** A new finding in any file makes a bare `krn-rules` exit 1 twice in a row, and fixing it makes it exit 0.
