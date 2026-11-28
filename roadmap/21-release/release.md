## [~] Installation source safety and 0.0.1 {#release}
Gate: Gate the small verified CPU/CUDA subset, not every later milestone. Document exclusions explicitly.
Files: `tests/release/test_clean_install.py` (new), `tests/spec/test_verify_install.py` (new), `src/krn/runtime/api.py` (`device_of` message only), `src/krn/hw/system.py` (`System.target` fix text only), `tests/hw/test_system.py`, `README.md`, `CHANGELOG.md`, `../krn.dev/src/content/docs/start/install.md`, `../krn.dev/src/content/docs/start/prerequisites.md`; at publication only `pyproject.toml` (the `version` line)

### [x] Small first release {#release-scope .decision}
Refs: 43, 9, 42

### [!] Keep installation simple {#release-install}
Refs: 41, 9

#### [~] Clean-install tool {#release-install-tool}
Refs: 41, 9, 203

#### [ ] CPU-only installation {#release-cpu}
Depends: #release-install-tool
Refs: 41, 9

#### [!] Backend extras {#release-gpu}
Depends: #release-cpu #tooling-hosts
Refs: 41, 9

### [~] Versioned public contract {#release-docs}
Depends: #release-candidate
Refs: 203, 253

### [!] Publish only when authorized {#release-publish}
Depends: #release-candidate #review-m-baseline
Refs: 43

### [!] Candidate verification {#release-candidate}
Depends: #dev-baseline #release-cpu #release-gpu #tooling-hosts
Refs: 43, 9, 42

### [x] Rust and JavaScript names {#release-identities .decision}
Refs: 44, 45

### [!] Language starters {#release-starters .contract}
Refs: 171, 172, 44, 45

#### [x] Rust sizing {#release-rust-starter .contract}
Refs: 171, 172, 44, 45

#### [x] JavaScript sizing {#release-js-starter .contract}
Refs: 171, 172, 44, 45

#### [~] Python artifact {#release-python-artifact .verify}
Refs: 171, 172, 44, 45

#### [!] Registry access {#release-registry-auth .verify}
Refs: 171, 172, 44, 45

#### [ ] Registry receipt {#release-registry-receipt .verify}
Depends: #release-registry-auth #release-receipt-pypi
Refs: 171, 172, 44, 45, 203

### [!] Retain the PyPI receipt {#release-receipt-pypi}
Depends: #release-install-tool #tooling-hosts
Refs: 200, 201, 202, 203

### [~] Python publication {#release-pypi-published .verify}
Refs: 200, 201, 202

### [x] One dependency declaration {#release-root-environment}
Refs: 207, 208

### [x] Decided: Extras {#release-decision-extras .decision}

Hardware extras are vendor-named: nvidia (nvidia-libs, nvidia-dx), apple, amd, intel. Done in code on 2026-11-05. On 2026-11-06 the `nvidia` extra is the cuda-python stack (cuda.core, cuda.bindings and libNVVM), and the `nvidia-cccl` extra becomes a cuda.compute extra (Proposed name `nvidia-compute`). Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Old extras {#release-decision-old-extras .decision}

The published 0.0.1 keeps the old extra names (cuda, cuda-libs, cuda-dx, metal, hip, intel); the vendor names ship with the next release, and the README says so. Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.

### [x] Decided: Install venv {#release-decision-install-venv .decision}

The clean-install check may run the interpreter of a throwaway pip or uv venv as a subprocess of tests/release/test_clean_install.py; that is the only exception to "only the Mainboard environment runs Python". Taken by the manager on 2026-11-05 under the owner's rule to decide details while building; the owner may reverse it at the milestone review.
