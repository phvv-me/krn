## [~] Installation source safety and 0.0.1 {#release}
Gate: Gate the small verified CPU/CUDA subset, not every later milestone. Document exclusions explicitly.
Files: `tests/release/test_clean_install.py` (new), `tests/spec/test_verify_install.py` (new), `src/krn/runtime/api.py` (`device_of` message only), `src/krn/hw/system.py` (`System.target` fix text only), `tests/hw/test_system.py`, `README.md`, `CHANGELOG.md`, `../krn.dev/src/content/docs/start/install.md`, `../krn.dev/src/content/docs/start/prerequisites.md`; at publication only `pyproject.toml` (the `version` line)

Feature summary: the published 0.0.1 is an experimental CPU, CUDA and Metal release, and this feature turns that into checked statements. One tool builds the tree, installs it in clean throwaway environments with pip and with uv, and writes a receipt per lane; the CPU, Apple, NVIDIA, Intel and AMD rows of the README install table are each run on the machine that owns them; the docs say what the published 0.0.1 contains and what only the source tree contains. Publication itself waits for the owner.

Measured 2026-11-05. Published 0.0.1 (PyPI, uploaded 2026-11-04) names its extras `cuda`, `cuda-libs`, `cuda-dx`, `metal`, `hip`, `intel`, `perf`, `probe`, `refs`, `dev`; the source tree and the README name them `nvidia`, `nvidia-libs`, `nvidia-dx`, `apple`, `amd`, `intel`, so `pip install 'krn[nvidia]'` on 0.0.1 only warns and installs the base package. A plain install on Apple silicon (no `krn[apple]`) fails on the first launch with `HardwareError: No supported compiler target for arm64` unless `KRN_TARGET` names a CPU target (CI sets `KRN_TARGET=avx512`).(empty) crates.io and npm both answer 404 for `krn`, so neither name is taken. Shared files: `README.md` is written by #release-cpu, then #release-gpu, then #release-docs; `tests/release/test_clean_install.py` only by #release-install-tool.

### [x] Small first release {#release-scope .decision}
Refs: 43, 9, 42

Accepted owner decision: publish 0.0.1 as an experimental development release with explicitly scoped verification and unfinished APIs; the reliable contract release remains 0.0.2.

### [!] Keep installation simple {#release-install}
Refs: 41, 9

Verify isolated pip and uv installs from a locally built source package through first JIT execution without distributing precompiled krn kernel binaries; document external drivers, SDKs, native dependencies and offline cache requirements honestly. Delivered by the three subtasks below: the tool, the CPU lane and the device lanes.

#### [~] Clean-install tool {#release-install-tool}
Refs: 41, 9, 203

**Do.** One command builds the tree, installs it into clean throwaway environments with pip and with uv, runs a script from an empty directory against the installed package, and writes a receipt, so every install claim in this roadmap is a rerun of the same command.

**Needs.** `uv build` and `uv venv --python 3.14` (what `.github/workflows/ci.yml` already does: wheel, venv, `uv pip install`, smoke from `$RUNNER_TEMP`), `python -m venv` and pip for the pip rows, `pyproject.toml` (hatch sdist allowlist `src/krn`, `README.md`, `LICENSE`, `pyproject.toml`, `roadmap`, `CONTRIBUTING.md`), `src/krn/_internals/spec/build.py` (a cyclopts `APP` and `LOG` to copy), the script `examples/working/baseline/installation/01_installed_kernel.py` (the new folder name after #tooling-example-folders is only an argument, so no dependency). This task runs the installed package's own interpreter in a throwaway environment outside the checkout; it is the one place the "only the Mainboard environment's Python runs" rule does not apply, pending the owner's confirmation (question 2).

**Deliver.** `tests/release/test_clean_install.py` run by path (`mb run --env krn python krn/krn.py/tests/release/test_clean_install.py ...`, it imports nothing from `tests`), plus `tests/spec/test_verify_install.py`. Proposed interface:
```
verify_install.py SCRIPT --out DIR [--install local|PIP_SPEC] [--extra NAME]... [--target ARCH]
```
- `--install local` (default) builds one wheel and one sdist of the checkout into `DIR/dist` and tests both, so 4 rows (wheel or sdist, times pip or uv); `--install 'krn==0.0.1'` installs from the index, 2 rows. `--extra` adds `[nvidia]`-style extras to the requirement.
- Each row: a fresh venv under `DIR/work/<row>`, install, then `python -I SCRIPT` twice from an empty directory with a clean environment (`PATH`, a fresh `TMPDIR`, and `KRN_TARGET` only when `--target` is given), then a probe run with `-I`. The probe prints JSON: `krn.__file__` (must sit under `site-packages`), the class and `target.arch` of `host.Device.current()` (or the refusal text when it raises), the devices of `host.System.detect().devices` as `[vendor, name, has_target]`, and the GPU-library roots found in `sys.modules` (`cuda`, `pyzes`, `openvino`, `hip`, `Metal`, `nvidia`).
- `receipt.json` per run: krn version, git HEAD with the dirty-file hashes of `src/`, artifact sha256, Python, uv and pip versions, host name and machine, and per row the frozen package list (`pip freeze` or `uv pip freeze`), seconds per phase, the number of new files under `TMPDIR` after run 1 and after run 2 (the cache evidence), stdout and stderr tails and the exit codes.
- A row fails when the installer warns that a requested extra does not exist (pip: `does not provide the extra`; uv: `does not have an extra named`).
- Exit 0 only when every row passes: both script runs exit 0 and the probe agrees.
- `tests/spec/test_verify_install.py` covers the pure parts: the row verdict and the receipt round trip.

**Check.** `mb proc timeout 900 mb run --env krn python krn/krn.py/tests/release/test_clean_install.py krn/krn.py/examples/working/baseline/installation/01_installed_kernel.py --target avx512 --out /tmp/vi` prints four `ok` rows (wheel-pip, wheel-uv, sdist-pip, sdist-uv) and leaves `/tmp/vi/receipt.json`; `mb run --env krn python -m pytest krn/krn.py/tests/spec/test_verify_install.py -q -p no:cacheprovider --no-cov` passes. Failures: a script that exits 3 (a scratch file) prints `wheel-pip: exit 3` for each row and the tool exits 1; `... --install 'krn==0.0.1' --extra nvidia` exits 1 on both rows with the missing-extra warning quoted, because 0.0.1 has no such extra.

#### [ ] CPU-only installation {#release-cpu}
Depends: #release-install-tool
Refs: 41, 9

**Do.** A plain `pip install krn` imports without any GPU dependency and runs a CPU kernel with no system compiler or other native tool; an Apple-silicon machine without a CPU target produces an explained error instead of a bare one.

**Needs.**
- The CPU backend: the emulator until the llvmlite CPU backend lands, which needs numpy only; llvmlite brings its own LLVM in its wheel, so no system compiler is involved either way.
- `krn.compiler.errors.TargetError(feature, target, reason, instead)` (public as `krn.errors.TargetError`; its message reads `<feature> is not available on <target>: <reason>. Instead: <instead>.`).
- `src/krn/hw/system.py` `System.target` (raises `HardwareError("No supported compiler target for arm64", "Install a supported GPU backend or set KRN_TARGET for cross-compilation")`) and `src/krn/runtime/api.py` `device_of` (`BackendUnavailable`, whose text names `KRN_TARGET` but not the extra).
- The README install table and `tests/hw/test_system.py` (asserts the current text).

**Deliver.**
- Once the llvmlite CPU backend exists, an `ImportError` from `llvmlite` is raised as a `TargetError("compiling CPU kernels", target.name, "llvmlite cannot be imported", "reinstall krn, or run on a GPU target")` `from` the original (Proposed text; it repeats the README row). Until then the CPU backend has no tool to miss.
- `System.target` fix text becomes `Install a GPU backend extra such as krn[apple], or set KRN_TARGET to a CPU target such as avx2 to use the CPU backend`; `device_of` appends the extra for the vendor (`krn[apple]`, `krn[nvidia]`, `krn[amd]`). `tests/hw/test_system.py` follows. These two edits are one string each; the Runtime milestone (#devices) edits the same files later.
- `README.md`: the CPU row and the paragraph under the table state the Apple-silicon rule in one sentence ("without `krn[apple]`, set `KRN_TARGET=avx2`; a native Arm target is planned in the Runtime milestone").
- Receipt: `verify_install.py` on the Mac with `--target avx512` and `--out evidence/krn/release/candidate/mac-cpu`, four rows `ok`, ingested with `mb data lake ingest`. The silo CPU lane is run by #release-gpu, which has the host.

**Check.** The updated test passes (`mb run --env krn python -m pytest krn/krn.py/tests/hw/test_system.py -q -p no:cacheprovider --no-cov`). `mb run --env krn python krn/krn.py/tests/release/test_clean_install.py <script> --target avx512 --out /tmp/vi-cpu` on the Mac passes all four rows, and no row needs a system compiler. Failure: the same command without `--target` on the Mac exits 1 and the row's stderr ends with the new `HardwareError` fix text naming `krn[apple]` and `KRN_TARGET`.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): defer the CPU-only install to the CPU backend (M3); correct the error text now (m0-cpu-error-text).

#### [!] Backend extras {#release-gpu}
Depends: #release-cpu #tooling-hosts
Refs: 41, 9

**Do.** Run every row of the README install table on the machine that owns the hardware, and correct the README wherever the measured behavior differs: prerequisites, first JIT execution and cache reuse for the candidate's declared CUDA path, install-only for the rest (the Apple GPU path returns with the Apple GPU backend (Mojo)), excluded targets named.

**Needs.** The README table (CPU, Apple GPU `krn[apple]`, NVIDIA GPU `krn[nvidia]`, Intel GPU `krn[intel]`, AMD GPU `krn[amd]`), `pyproject.toml` extras (`nvidia`, `nvidia-libs`, `nvidia-dx`, `apple`, `amd`, `intel`, `perf`, `probe`), `tests/release/test_clean_install.py` (`--extra`, `--target`), the Mac mini (Apple M4 Pro), silo (RTX 5080 sm_120a, Level Zero loader 1.33.1, Intel GPU driver 26.35, UHD 770; run as `mb job submit --on silo --wait --yes --fetch evidence/krn/release/candidate/<lane> -- mb run --env krn python krn/krn.py/tests/release/test_clean_install.py ... --out evidence/krn/release/candidate/<lane>`, since job hosts have no lake and `--fetch` brings the receipt home; needs #tooling-hosts), and the libNVVM reference (`https://docs.nvidia.com/cuda/libnvvm-api/index.html`). miyabi-g is unavailable and not part of this task.

**Deliver.** Receipts under `evidence/krn/release/candidate/<lane>` (`--out`), ingested, one run per lane:
- silo, no extras and no target: the CPU lane of the Linux machine (with no NVIDIA extra the host falls back to a CPU target).
- Mac, `--extra apple` and no target: the example runs on the CPU backend and the probe names the Apple GPU as discovered; no Apple GPU execution is claimed until the Apple GPU backend (Mojo) returns.
- silo, `--extra nvidia` and no target: the example runs on the RTX 5080 (probe: CUDA, `sm_120a`). This verifies the cuda-python stack the extra brings (cuda.core, cuda.bindings, libNVVM and nvJitLink) and the "NVIDIA driver for CUDA 13" prerequisite.
- silo, `--extra intel`: the install resolves, the probe's device list shows whether `krn.hw` finds the UHD 770 and whether it has a `target` (no Intel target exists in `krn.facts.targets` today, so nothing can select it for a launch); the README sentence "launching on it raises an error naming the missing backend" is kept only if that is what happened, else corrected to what the receipt shows ("listed, not launchable until the Intel backend lands" is the expected result).
- silo, `--extra amd`: left out of the candidate; the AMD lane returns with the AMD backend (hip-python and FlyDSL).
- The cache evidence of each lane (new files after run 1 and run 2) stated in one README sentence per backend, whichever was measured: for CPU run 2 creates none; for CUDA, say what the receipt shows, including "recompiled in every process" if that is the result.
README corrections only; no behavior change.

**Check.** The four lane receipts exist (silo CPU, Mac apple extra, silo CUDA, silo Intel), `mb data query "SELECT path FROM lake.evidence WHERE path LIKE 'evidence/krn/release/candidate/%'"` lists them, and each `receipt.json` row names the device and arch the probe found. Failure: `verify_install.py <script> --install 'krn==0.0.1' --extra nvidia --out /tmp/x` exits 1 on every row, because the published 0.0.1 has no `nvidia` extra and the installer only warns (`does not provide the extra` or `does not have an extra named`); this is the trap the README table would set for a 0.0.1 user.

### [~] Versioned public contract {#release-docs}
Depends: #release-candidate
Refs: 203, 253

**Do.** Say in the README and the site install pages what the published 0.0.1 contains and refuses, and what only the source tree contains, with every future installation claim tied to a clean-install receipt.

**Needs.** The 0.0.1 release record in git history (`git -C krn/krn.py show HEAD:development/RELEASE-0.0.1.md`: scope, test counts, hashes, what stayed unverified), `CHANGELOG.md` (a flat list without version headings; entries up to commit `7484e19` are 0.0.1, find them with `git diff 7484e19 -- CHANGELOG.md`), the PyPI metadata of 0.0.1 (`https://pypi.org/pypi/krn/0.0.1/json`: upload 2026-11-04T06:42:30Z, extras listed above), the receipts of #release-candidate, `../krn.dev/src/content/docs/start/install.md` (its extras table still lists `cuda`, `metal`, `hip` and says "the first PyPI release remains a roadmap task") and `prerequisites.md`.

**Deliver.**
- No changelog (owner, 2026-11-08: none before 0.1). The README states 0.0.1's known refusals, taken from the release record (Rust and npm unpublished, Intel backend absent, AMD code generation only, no x86 ISA claim from the Arm smoke).
- `README.md`: one paragraph "Extras" saying the vendor-named extras exist in the source tree and the next release, and that 0.0.1 names them `cuda`, `cuda-libs`, `cuda-dx`, `metal`, `hip`, `intel` (Proposed wording until the owner names the version, see the question file).
- `krn.dev` install and prerequisites pages: the table rewritten from the README table, each row citing its receipt date and machine.

**Check.** `rg -n "krn\[(cuda|metal|hip)\]|first PyPI release remains" krn/krn.py/README.md krn/krn.dev/src/content/docs/start` prints exactly the two mapping sentences (README and install page) and nothing else; `rg -c "receipt" krn/krn.dev/src/content/docs/start/install.md` is at least 5 (one per table row); `mb run --env krn krn-test` passes. Failure: a stray `krn[cuda]` in a table row adds a third line to the first command.

Triage, 2026-11-12: partly built. Missing: table rows citing receipt date and machine (blocked on release-candidate); README known-refusals paragraph; published extra names.

### [!] Publish only when authorized {#release-publish}
Depends: #release-candidate #review-m-baseline
Refs: 43

**Do.** After the owner names the next version, publish the PyPI release only through the existing trusted-publishing workflow and prove the public artifact; crates.io and npm are separate (#release-registry-receipt). Packaging is never publication.

**Needs.** `.github/workflows/publish.yml` (a push to `main` runs the CI gate, then builds, uploads with trusted publishing from environment `pypi`, tags `v<version>` and creates the GitHub release; an unchanged version is a no-op), `pyproject.toml` `version`, the owner's explicit approval of a commit and a push, `mb git commit` and `mb git push` (never a hand-pushed tag, never a force-push), `tests/release/test_clean_install.py --install`.

**Deliver.** After approval: the `version` bump and the `## <version>` changelog heading as one commit, `mb git push`, the workflow run, then a receipt of `verify_install.py <script> --install 'krn==<version>' --target avx512 --out ...` on the Mac and on silo, ingested. No step runs without the owner's approval naming the version.

**Check.** `curl -s https://pypi.org/pypi/krn/<version>/json` lists `nvidia`, `apple` and `amd` under `provides_extra`, the tag `v<version>` exists on the remote, and the two public-wheel receipts pass. Failure: pushing again with the same version ends the workflow with `v<version> already released — nothing to do` and uploads nothing.

### [!] Candidate verification {#release-candidate}
Depends: #dev-baseline #release-cpu #release-gpu #tooling-hosts
Refs: 43, 9, 42

**Do.** Freeze the candidate: the sdist and wheel of the current tree, their sha256, the clean-install receipts of every declared lane and one frozen test subset, in one ingested folder. The candidate is the source tree, not the published 0.0.1 (the version string is the same, the tree has moved on), so nothing here is uploaded.

**Needs.** Receipts of #release-cpu and #release-gpu; the frozen subset: `mb run --env krn krn-ci` (lint and types) and `mb run --env krn krn-test --junitxml=tmp/candidate-test.xml` on the Mac, and the batch `src/krn/_internals/round/batches/cuda.toml` (#tooling-hosts) with `--only silo` (its junit file is fetched); `mb.lock` (its sha256), `tests/release/test_clean_install.py` receipts for the tree identity.

**Deliver.** `evidence/krn/release/candidate/` containing the artifacts' sha256, the four lane receipts, the junit files of the two test commands (device-free suite on the Mac, CUDA on silo) and the output of `krn-ci`, the git HEAD with dirty-file hashes and the `mb.lock` digest, plus a `SUMMARY.md` that names declared lanes (CPU on the Mac and silo, CUDA on silo) and excluded targets (Apple GPU launch, Intel launch, AMD execution, the other CUDA cards, miyabi-g), with counts of passed, skipped and failed. Ingest with `mb data lake ingest`, then `mb data lake check`. Blocks only on the declared lanes.

**Check.** `mb data query "SELECT path FROM lake.evidence WHERE path LIKE 'evidence/krn/release/candidate/%'"` lists `SUMMARY.md`, the four lane receipts and the two junit files; `SUMMARY.md` states passed, skipped and failed for each of the two test commands; `mb data lake check` exits 0. Failure: a lane receipt whose git HEAD or dirty-file hashes differ from the others' fails the review (one tree, one digest).

### [x] Rust and JavaScript names {#release-identities .decision}
Refs: 44, 45

Use package name `krn` in Python, Rust and npm while keeping repository folders krn.py, krn.rs and krn.js; registry publication, not a local folder or pending publisher, establishes the name.

### [!] Language starters {#release-starters .contract}
Refs: 171, 172, 44, 45

Prepare independently useful 0.0.1 host utilities without claiming that Rust or JavaScript already compiles kernels.

#### [x] Rust sizing {#release-rust-starter .contract}
Refs: 171, 172, 44, 45

Provide checked no_std ceildiv and align_up over u64 with explicit zero-divisor and overflow errors, then verify the packaged crate.

#### [x] JavaScript sizing {#release-js-starter .contract}
Refs: 171, 172, 44, 45

Provide typed ESM ceildiv and align_up over nonnegative safe integers with exact intermediates and explicit RangeError failures, then verify the installed tarball.

#### [~] Python artifact {#release-python-artifact .verify}
Refs: 171, 172, 44, 45

Built allowlisted wheel and source artifacts and verified separate uv and pip installations with an affine CPU kernel on local Arm64; this packaging check does not certify all backends or clear the remaining release gates.

#### [!] Registry access {#release-registry-auth .verify}
Refs: 171, 172, 44, 45

PyPI trusted publishing succeeded for phvv-me/krn through publish.yml and environment pypi; authenticate and verify separate npm and crates.io ownership before their publication.

**Do.** The owner, the only holder of the credentials, logs in to both registries on the Mac: `cargo login` with a crates.io token and `npm login`. No token goes into a chat, a file or a brief.
**Needs.** Both names `krn` are unclaimed today (the crates.io API and the npm registry answer 404, 2026-11-05); `krn/krn.rs/Cargo.toml` and `krn/krn.js/package.json` carry the name and version 0.0.1.
**Deliver.** Nothing in the repository; the manager sets this item open when the check passes.
**Check.** `npm whoami` prints the owner's account, and `cargo publish --dry-run` in `krn/krn.rs` and `npm publish --dry-run --access public` in `krn/krn.js` both exit 0. Failure: before login, `npm whoami` exits non-zero with `ENEEDAUTH`.

#### [ ] Registry receipt {#release-registry-receipt .verify}
Depends: #release-registry-auth #release-receipt-pypi
Refs: 171, 172, 44, 45, 203

**Do.** After the owner approves each publication, publish the Rust crate and the npm package one registry at a time and retain a receipt of each public artifact before marking the name acquired.

**Needs.** The PyPI receipt of #release-receipt-pypi as the template, `krn/krn.rs/Cargo.toml` (name `krn`, version 0.0.1, `include = [src, Cargo.toml, README.md, LICENSE]`), `krn/krn.js/package.json` (name `krn`, `files`, ESM `exports`), the unblocked login of #release-registry-auth, `https://doc.rust-lang.org/cargo/reference/publishing.html` and `https://docs.npmjs.com/policies/disputes`.

**Deliver.** For each registry after approval: `cargo publish` or `npm publish --access public`; the registry's JSON for the version (`https://crates.io/api/v1/crates/krn/0.0.1`, `https://registry.npmjs.org/krn/0.0.1`) saved with its checksum; a public-artifact check from an empty directory (`cargo add krn` into a scratch crate that calls `ceildiv`/`align_up` and runs, and `npm install krn` followed by an ESM import that calls both functions); everything ingested under `evidence/krn/release/registry/`.

**Check.** The registry JSON names version 0.0.1 and a checksum equal to the one in the local package (`cargo package` and `npm pack` digests), and both scratch checks print `ceildiv(7, 2) = 4`. Failure: before publication the same `curl` returns 404 and the task stays open.

### [!] Retain the PyPI receipt {#release-receipt-pypi}
Depends: #release-install-tool #tooling-hosts
Refs: 200, 201, 202, 203

**Do.** Keep the PyPI side of the registry receipt now, independent of the blocked Rust and npm steps: the registry record of 0.0.1 and the public-wheel install result on both machines.

**Needs.** `https://pypi.org/pypi/krn/0.0.1/json`, `tests/release/test_clean_install.py` (`--install 'krn==0.0.1'`), the 0.0.1 release record (wheel sha256 `4aeff2d9a250a9db94de35886970e705e7767ea6efda8c3fbe61890c55629cdb`, source sha256 `b2203213ae58d8fb0b76fdf8d9b56a076894aa217def46ad0d9c16df9e3871e8`), `https://github.com/phvv-me/krn/actions/runs/41786394375`.

**Deliver.** `evidence/krn/release/pypi-0.0.1/` with the saved JSON, the two digests recomputed (`curl -L` the wheel and sdist named in the JSON `urls`, then `shasum -a 256`), and the `verify_install.py` receipts from the Mac (`--target avx512`) and from silo (no extras), ingested with `mb data lake ingest`.

**Check.** The recomputed sha256 values equal the two above and both receipts show `ok` for the pip and uv rows; `mb data query "SELECT path FROM lake.evidence WHERE path LIKE 'evidence/krn/release/pypi-0.0.1/%'"` lists the files. Failure: a digest that differs from the release record is reported with both values and the task fails.

### [~] Python publication {#release-pypi-published .verify}
Refs: 200, 201, 202

Published krn 0.0.1 from source 7484e19 through trusted publishing after clean Linux and macOS CI; installed the public wheel with uv in a fresh Python environment and executed the CPU affine smoke at lengths 1 and 17.

### [x] One dependency declaration {#release-root-environment}
Refs: 207, 208

Keep Python extras in pyproject.toml and native tools and task execution in the parent Mainboard krn environment; verify a registry-only wheel outside the checkout before publishing.

### [x] Decided: Extras {#release-decision-extras .decision}

Hardware extras are vendor-named: nvidia (nvidia-libs, nvidia-dx), apple, amd, intel. Done in code on 2026-11-05. On 2026-11-06 the `nvidia` extra is the cuda-python stack (cuda.core, cuda.bindings and libNVVM), and the `nvidia-cccl` extra becomes a cuda.compute extra (Proposed name `nvidia-compute`). Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Old extras {#release-decision-old-extras .decision}

The published 0.0.1 keeps the old extra names (cuda, cuda-libs, cuda-dx, metal, hip, intel); the vendor names ship with the next release, and the README says so. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Install venv {#release-decision-install-venv .decision}

The clean-install check may run the interpreter of a throwaway pip or uv venv as a subprocess of tests/release/test_clean_install.py; that is the only exception to "only the Mainboard environment runs Python". Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
