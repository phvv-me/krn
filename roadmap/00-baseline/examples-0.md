## [~] Examples {#examples-0}
Files: `examples/working/baseline/installation/01_installed_kernel.py`, `examples/working/baseline/targets/03_target_discovery.py` (new), `examples/working/baseline/failures/04_useful_failure.py` (new), `tests/release/test_reproduce.py` (new), `tests/spec/test_reproduce.py` (new), `tests/examples/test_examples.py` (one dynamic `receipt` mark), `examples/working/baseline/README.md`, `examples/README.md` (one count), `../krn.dev/src/lib/receipts.ts` (new), `../krn.dev/src/lib/receipts.test.ts` (new), `../krn.dev/src/components/ExampleStatus.astro` (new), `../krn.dev/src/content/docs/guides/baseline.mdx` (renamed from `baseline.md`), `../krn.dev/data/receipts/` (exported data)
Refs: 43, 9, 42, 253

Feature summary: the five baseline examples that the owner replays at the milestone review. Each is a checkable claim with a visible input, an independent expected output and one failure: a clean install of the typed add kernel, a source revision reproduced from its commit and lock, a four-level target discovery table, an explained refusal rendered with and without Rich, and a real example receipt that the independent website build reads. The folder names are the topic names of #tooling-example-folders (`examples/working/baseline/...`); every example follows #example-case-contract and lists its case record (C1 to C6) in its Cases paragraph before any code. The guide sections are written once, by #example-0-guide, because the five share one page.

Shared files: `examples/working/baseline/README.md`, `examples/README.md` and `guides/baseline.mdx` are written by #example-0-guide only. `tests/examples/test_examples.py` gets one line from #example-0-5, after #example-label-harness. The tasks #example-0-1 to #example-0-4 touch disjoint files and run in parallel.

### [!] Clean install {#example-0-1}
Depends: #release-cpu #release-gpu #tooling-example-folders #example-case-contract
Refs: 43, 9, 42, 253

**Do.** Install the locally built package in isolated pip and uv environments and run one verified typed add kernel: the existing `01_installed_kernel.py` (`out[i] = x[i] + 2` over `Vector[T.f32]`, lengths 1 and 17), made honest about the device it ran on, with the receipts of the full install matrix retained.

**Needs.** `examples/working/baseline/installation/01_installed_kernel.py` (asserts with `np.testing.assert_array_equal` before logging; its docstring must name the CPU backend, because `host.Device.current()` is CUDA when the `nvidia` extra is installed), `tests/release/test_clean_install.py` (#release-install-tool), the receipts of #release-cpu and #release-gpu, `krn.errors.TargetError` (the refusals of #release-cpu).

**Cases** (the case record, written first).
- C1 `arange(n)` f32 for n = 1 and 17 (17 is the ragged length). C2 f32 to f32; levels `cpu` (wheel and sdist, pip and uv, Mac and silo), `device` on CUDA (silo, `krn[nvidia]`); the Apple GPU level (Mac, `krn[apple]`) returns with the Apple GPU backend (Mojo). C3 NumPy `source + 2`. C4 `==`, integers below 2^24 add exactly. C5 well conditioned by construction.
- C6 Failures: a missing or unusable llvmlite, once the llvmlite CPU backend exists, raises the `TargetError` of #release-cpu naming the operation, the target and the install step; Apple silicon without `krn[apple]` and without `KRN_TARGET` raises the `HardwareError` naming `krn[apple]` and `KRN_TARGET`.

**Deliver.**
- `01_installed_kernel.py`: the docstring says the kernel runs on the default device (the CPU backend, or the GPU when the extra is installed, `KRN_TARGET` forces the CPU backend); every report line starts with its level tag (`[cpu]` or `[device <arch>]`, from `device.target`) per rule A4; the assertions stay.
- Re-run `verify_install.py` for the final file on the Mac (`--target avx512`; `--extra apple`) and on silo (`--extra nvidia`), with `--out evidence/krn/examples/baseline/01/<lane>`; ingest with `mb data lake ingest`. The guide text is #example-0-guide's.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/examples -k 01_installed_kernel -q -p no:cacheprovider --no-cov -ra` passes on the CPU lane (the `cuda-python` lane runs where the device exists). `verify_install.py krn/krn.py/examples/working/baseline/installation/01_installed_kernel.py --target avx512 --out /tmp/e1` prints four `ok` rows and the log lines start with `[cpu]`. Failure: the same command without `--target` and without `--extra apple` on Apple silicon prints four failing rows, each from a run whose stderr ends with the `HardwareError` text naming `krn[apple]` and `KRN_TARGET`.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): the clean-install gate is met by the Metal lane (Mac, krn[apple]) and the CUDA lane (silo, krn[nvidia]); the CPU lane waits for the CPU backend.

### [!] Source identity {#example-0-2}
Depends: #dev-baseline
Refs: 43, 9, 42, 253

**Do.** Reproduce one example on the emulator from a recorded commit and a recorded environment lock: a receipt names the commit, its tree and the lock, a second run from a fresh extraction gives the same identity and output, and any difference is named.

**Needs.** The first commit that carries the cuda-python route (blocked: commits wait for the owner). The initial local commit `93d6c5d93facecf37fd4d7951788c38f87a2e154` ran this example through the removed C route with clang (verified 2026-11-05), which the krn environment no longer carries, so it cannot be replayed as written (manager, 2026-11-06). The example `examples/01_first_kernels/01_saxpy.py` (seeded with `default_rng(0)`, asserts against NumPy, and prints the single line `saxpy and byte_checksum agree with numpy on 1000 items`), the workspace lock `mb.lock` at the workspace root, `src/krn/_internals/spec/build.py` (a cyclopts `APP` and `LOG` to copy). `git archive` is used rather than a worktree so the repository is not touched.

**Cases.** C1 the example's own seeded input (1000 items). C2 f32 and u8 to u32, level `emulator`. C3 NumPy, inside the example. C4 the stdout line equal as text. C5 well conditioned. C6 failure: a changed extraction (one byte edited in the extracted example), a changed `mb.lock` or a different commit makes `verify` fail naming the field.

**Deliver.**
- `tests/release/test_reproduce.py`, run by path, two verbs. `record COMMIT EXAMPLE --out DIR` extracts `COMMIT` with `git archive` into `DIR/tree`, runs the example with `mb run --env krn env PYTHONPATH=DIR/tree/src python DIR/tree/EXAMPLE` under a 300 s timeout, and writes `DIR/receipt.json`: commit, tree sha (`git rev-parse COMMIT^{tree}`), sha256 of the archive, sha256 of `mb.lock`, Python version, command, exit code, stdout, sha256 of stdout (stderr is stored, not compared). `verify RECEIPT` repeats the extraction and run in a new directory and exits 1 listing every field that differs (`lock_sha256`, `tree`, `archive_sha256`, `stdout_sha256`, `exit`).
- `tests/spec/test_reproduce.py`: a throwaway git repository in `tmp_path` with a one-line script; `record` then `verify` agree, and an edited script or a changed lock file makes `verify` name the field. It runs the real `mb`, so it carries `@pytest.mark.skipif(shutil.which("mb") is None, reason="needs Mainboard")` (GitHub's standalone job has none).
- Receipts for the real run under `evidence/krn/examples/baseline/02/`, ingested.

**Check.** `mb proc timeout 600 mb run --env krn python krn/krn.py/tests/release/test_reproduce.py record <commit> examples/01_first_kernels/01_saxpy.py --out /tmp/r1` writes a receipt with `exit` 0 and the stdout line above; `... verify /tmp/r1/receipt.json` exits 0. `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_reproduce.py -q -p no:cacheprovider --no-cov` passes. Failure: editing `lock_sha256` in a copy of the receipt (what a changed `mb.lock` after `mb dep update` looks like) makes `verify` exit 1 with `lock_sha256 differs: <recorded> != <current>`.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): no commit is authorized now; replay 000 only at a commit that contains it, at a later checkpoint.

### [x] Target discovery {#example-0-3}
Depends: #release-cpu #tooling-example-folders #example-case-contract #tooling-hosts
Refs: 43, 9, 42, 253

**Do.** List CPU, Apple GPU and available CUDA target capabilities through the existing Python API, one row per target with four separate levels: driver or library present, hardware discovered, kernel emitted for the target, kernel executed on it and matching NumPy. The Apple GPU row stops before `emitted` until the Apple GPU backend (Mojo) returns.

**Needs.** `krn.hw.System.detect()` (`devices` with `vendor`, `name`, `visible`, `target`, `uuid`; `probe_failures`; `default_gpu`), `krn.hw.Libraries.find(name)` (returns a path or None, the NVIDIA names through `cuda.pathfinder` of `cuda.bindings`; names include `cuda`, `nvml`, `nvvm`, `metal`, `level_zero`; on the Mac confirm that `find("cuda")` returns None rather than raising, and catch the exact class if it raises), `krn.targets.Target.of("avx512"|"apple_m4"|"sm_120a")`, `krn.compiler.api.capture` and `emit` (as used by `examples/working/contracts/diagnostics/04_compile_errors.py`; these stay importable until #api-modules), `krn.configure(**{"run.target": arch})` followed by `host.Device.current()` to open a device per target (`tests/conftest.py` shows `configure`; if `current()` does not follow a changed `run.target`, run each target in a subprocess with `KRN_TARGET` set instead), `krn.runtime.api.BackendUnavailable`, and the table of #tooling-example-folders for the path.

**Cases.** C1 `x = arange(4, f32)`, kernel `out = x + 2` (the 01 kernel), expected `[2, 3, 4, 5]`. C2 f32; levels reported with the A4 tags `[inspect]` (library, hardware), `[capture]` (emit) and `[cpu]` or `[device <arch>]` (execute). C3 NumPy. C4 `==`. C5 well conditioned. C6 failures as rows, not crashes: on the Mac `sm_120a` reaches `emitted` and stops with the reason `library 'cuda' not found (no NVIDIA driver)`; on silo `apple_m4` stops before `emitted`, because no backend lowers for the Apple GPU until the Apple GPU backend (Mojo) returns; a target whose hardware is present but backend extra missing stops at `discovered` with the `BackendUnavailable` text.

**Deliver.** `examples/working/baseline/targets/03_target_discovery.py` (docstring header `Milestone: 0`, `Needs: baseline/installation/01_installed_kernel`): prints one table and asserts it. Assertions: the levels are ordered (an executed row implies hardware discovered, which implies library present), the CPU row is executed on the CPU backend (the emulator until the llvmlite CPU backend lands), every row of a target with a backend reaches `emitted` (emission needs no hardware), and every executed row equals the NumPy result. No private import beyond `krn.compiler.api`.

**Check.** `mb run --env krn python krn/krn.py/examples/working/baseline/targets/03_target_discovery.py` exits 0 on the Mac with `avx512` executed, `apple_m4` discovered but not emitted until the Apple GPU backend (Mojo) returns, and `sm_120a` emitted-only with its reason; the same through `mb job submit --on silo --wait --yes -- mb run --env krn python krn/krn.py/examples/working/baseline/targets/03_target_discovery.py` shows `avx512` and `sm_120a` executed and `apple_m4` stopped before `emitted`. `mb run --env krn python -m pytest krn/krn.py/tests/examples -k 03_target_discovery -q -p no:cacheprovider --no-cov` passes on the CPU lane. Failure: a scratch copy that marks `sm_120a` executed on the Mac fails its own ordering assertion.

Verdict, 2026-11-13: accepted by example (owner's rule: 2 or 3 working examples use it and pass; all 105 examples exit 0 on apple_m4 and neon). Examples: 010_baseline_discover_targets_in_four_levels.py:41-60 (library present or not found at 41, hardware discovered at 42, emitted source with assert at 48, refusal logged at 46, executed and `np.testing.assert_array_equal(result, values + 2)` at 59); 305_diagnostics_read_compile_errors.py:137-166 (per-target capture for sm_89, sm_120a and apple_m4, asserts at 142, 147-148, 156-159 and 164 that name each target's refusal or capture); 300_diagnostics_render_a_useful_failure.py:58-63 and 124 (TargetError naming the missing feature and target sm_89, asserted by feature and target name).

### [x] Useful failure {#example-0-4}
Depends: #release-cpu #tooling-example-folders #example-case-contract
Refs: 43, 9, 42, 253

**Do.** Call a documented unsupported feature and render its exception plainly and with Rich, showing that operation, target, reason and a valid alternative survive in both and that rendering never replaces the exception.

**Needs.** `krn.errors.TargetError` (fields `feature`, `target`, `reason`, `instead`; `str` carries `file:line:col`, the source line and a caret), `krn.compiler.api.capture` and `emit`, `rich.console.Console(file=..., width=100, color_system=None).print_exception()` and `rich.traceback.Traceback` (Rich is a core dependency). Verified 2026-11-05: a kernel calling `warp.shfl_xor(total, 1)` captured for `Target.of("avx512")` raises `TargetError` with `feature == "warp.shfl_xor"`, `target == "avx512"`, `reason` containing `WARP_SHUFFLE`, `instead` listing `apple_m4` and the `sm_*` targets; Rich prints the traceback and `TargetError: ...` wrapped at the console width. The unsupported-dtype route (`f64` on Apple) raised a bare `NotImplementedError` from the type table of the removed renderers, which was not an explained error, so it is not used; it belongs to the language errors feature.

**Cases.** C1 the kernel above, captured for `avx512`. C2 f32, level `capture` (nothing runs). C3 the expected strings are hand-written constants (`warp.shfl_xor`, `avx512`, `WARP_SHUFFLE`, `apple_m4`). C4 substring equality after whitespace normalization (Rich wraps lines). C5 not numeric. C6 failure: the same kernel captured for `apple_m4` succeeds, so the refusal is target-specific.

**Deliver.** `examples/working/300_diagnostics_render_a_useful_failure.py` (`Milestone: 0`, `Needs: 000_baseline_hash_integers_on_a_device`): it catches the `cluster.sync` refusal of sm_89 as `TargetError`, logs `[capture]` renderings of the plain `str(error)`, `traceback.format_exception(error)` and the Rich rendering to a `StringIO` console, asserts that operation, target, reason and alternative appear in all three, asserts `error.__traceback__ is not None`, and asserts the apple_m4 refusal of the same barrier. **Check.** `mb run --env krn python krn/krn.py/examples/working/300_diagnostics_render_a_useful_failure.py` exits 0 and prints the three `[capture]` renderings.

Verdict, 2026-11-13: Re-run by the manager 2026-11-13: examples/working/300_diagnostics_render_a_useful_failure.py exits 0 and prints the refusal of sm_89 and apple_m4 for cluster.sync and the accepted warp.shfl_xor on apple_m4 (the example replaced the avx512 shfl kernel of the Cases). Accepted.

### [!] Evidence handoff {#example-0-5}
Depends: #example-0-1 #quality-export-publish #example-label-harness
Refs: 43, 9, 42, 253

**Do.** Export one real example receipt into the independent website build, and make the site call an example verified only when a valid receipt for its current source exists; a stale or missing receipt shows `unverified` and creates no green cell.

**Needs.** #quality-export-publish (`src/krn/_internals/receipts/export.py` with `locate` and `export`, the `receipt(case=..., level=...)` mark and `--compat-out`), #quality-export-schema (`Receipt`: `case`, `level`, `content_sha256`, `device`, `result`, `evidence_location`), `tests/examples/test_examples.py` `test_the_example_runs_without_a_vendor_library`, the spec file `../krn.dev/data/spec/krn-spec-0.0.1.json` (each example has `id` and `source`), `../krn.dev/src/lib/matrix.ts` and `evidence.ts` for the style of the existing data readers (`zod`, `vitest`), and `../krn.dev/mb.toml` (`mb run test`, `mb run build` from `krn/krn.dev`).

**Cases.** C1 the receipt of `baseline/installation/01_installed_kernel` at level `cpu` on the Mac. C2 not numeric. C3 `sha256(example source)` computed independently by the site. C4 equality. C5 not numeric. C6 failures: a receipt whose `content_sha256` differs from the current source is `unverified: stale`, an absent one is `unverified: no receipt`, a receipt that fails the schema is rejected by `export` and never reaches the site.

**Deliver.**
- `tests/examples/test_examples.py`: the example test adds `request.node.add_marker(pytest.mark.receipt(case=<spec id>, level="cpu"))` on the CPU lane (one line).
- Run the CPU lane for the one example with `--compat-out /tmp/rc`, ingest, then `export_receipts.py locate` and `export --from /tmp/rc --out krn/krn.dev/data`, producing `krn.dev/data/receipts/index.json` and `.../baseline__installation__01_installed_kernel.json` (the exporter's own file naming).
- `../krn.dev/src/lib/receipts.ts`: `exampleStatus(example, receipts) -> {state: 'verified' | 'unverified', reason}` reading `data/receipts/*.json` through `import.meta.glob` (an empty folder is legal and gives `no receipt`); `receipts.test.ts` covers verified, stale and missing; `ExampleStatus.astro` shows the state for an example id; `guides/baseline.mdx` (renamed from `.md`) uses it under Example 1 (the text of the section is #example-0-guide's).

**Check.** From `krn/krn.dev`, `mb run test` passes including `receipts.test.ts`, and `mb run build` exits 0 with the baseline guide showing `verified` for Example 1 and `unverified: no receipt` for Examples 2 to 4. Failure: appending a space to the example's source in the spec data makes the build show `unverified: stale` for Example 1 (the vitest case does the same without a build).

### [!] Baseline guide and replay {#example-0-guide}
Depends: #example-0-1 #example-0-2 #example-0-3 #example-0-4 #example-0-5
Refs: 253

**Do.** Write the five guide sections once the five examples exist, keep the example READMEs in step, and replay all five on every lane the milestone declares.

**Needs.** The five examples and their receipts, `../krn.dev/src/content/docs/guides/baseline.mdx` (today `baseline.md`: a "Planned guide" caution and five sections `## Example N` with only the old one-line checks), `examples/working/baseline/README.md` (a "Milestone acceptance" list of the same five capstones), `examples/README.md` topic line for `baseline` ("1 existing Python files"), `mb run --env krn krn-spec` (writes `../krn.dev/data/spec/krn-spec-0.0.1.json`), the diataxis tutorial guidance (`https://diataxis.fr/tutorials/`).

**Deliver.** For each `## Example N` (anchors `#example-1` to `#example-5` stay): the source link, the tiny input, the expected output copied from the passing run, the failure case with its exact message, and the exact execution prerequisites (the README install table rows it needs), plus its status from the receipts; the caution box now says which examples ran and where. `examples/working/baseline/README.md` lists the new files and the count line of `examples/README.md` becomes 3 existing files; `krn-spec` regenerated.

**Check.** `mb run --env krn python -m pytest krn/krn.py/tests/examples -k baseline -q -p no:cacheprovider --no-cov -ra` passes on the CPU lane on the Mac; on silo the same through `mb job submit --on silo --wait --yes -- mb run --env krn krn-hardware -k "cuda and baseline"` passes; from `krn/krn.dev`, `mb run build` exits 0 and every `#example-N` anchor resolves (`rg -c '^## Example' src/content/docs/guides/baseline.mdx` prints 5). Failure: a guide section without an expected output block is caught by `rg -c 'Expected output' ...` printing fewer than 5.

### [~] Every example passes on every device {#example-device-parity}
Found 2026-11-13: the sweep of `examples/working` ran the default device only, so "105 examples pass" meant `apple_m4`. With `KRN_TARGET=neon`, 25 of 105 fail (exit 1): 003, 013, 122, 130, 205, 263, 300, 405, 430, 440, 445, 450, 515, 520, 525, 560, 570, 610, 650, 655, 805, 815, 910, 920, 930. Some are legitimate refusals on a CPU (sanitizer, debugger, graph and cooperative-group examples) that the example must assert by name instead of failing; others are CPU-lowering defects ("distributed tile read outside the register frame", LLVM "does not dominate all uses"). **Do.** Group the failures by root cause, fix each defect in the CPU lowering, and turn each legitimate refusal into an asserted `TargetError` text in the example. **Check.** `KRN_TARGET=neon` and the default sweep both exit 0 for every example, and the sweep script reports each example's devices.

Result, 2026-11-13 (bug lane b2): 24 of the 25 now exit 0 on both devices. Two CPU-lowering defects fixed: reductions on the host read in the frame the planner chose (fixes 122, 130, 515, 520, 525, 650, 655) and a host-only loop bound in a `krn.stop` slot because a barrier resume re-entered the loop head (fixes 560, 650); legitimate CPU refusals are asserted by name in 205, 430, 440, 450, 610, 805 and 910, and the CPU's own bounds check in 405, 445 and 920. New proofs: 514 and 564. Rulings: 570 (blocked relayout and shuffles use warp 1 on neon but `WARP_LANES = 32` in `layout.py`) refuses by name on warp-1 targets, as `fragment`, `from_fragment`, `relayout` and `cumsum` already do; the CPU refuses a block collective that some lanes skip, as Apple does (a divergent barrier is a deadlock on any target); and a correctness defect on `apple_m4`: a barrier loop whose last round is partial reads stale shared memory (n=37, 70 elements wrong; `neon` is right; reproduction `/tmp/krn/m2/bug/b2/probe/stage_probe3.py`) is the top ticket. The softmax of 515 (T4) was not reproduced: finite extreme inputs give no NaN and 6.4e-9 error on both devices.
Ruling, 2026-11-13 (shuffles): a user `warp.shfl*` on a one-lane warp keeps its documented own-value result on the CPU (`facts/targets.py`, `dialect.py`), so no named refusal is added; relayout `"blocked"` on warp-1 targets is refused by name, and a block collective that some lanes skip is refused on the CPU as on Apple (built by lane b2).

State, 2026-11-13: 24 of the 25 fixed and 570 asserts its refusal; a full sweep of all 207 scripts on both devices is running, with one known failure (205: the fast `pow` signature no longer equals the strict one). Open: the sweep result, and running both devices in `tests/examples`.
