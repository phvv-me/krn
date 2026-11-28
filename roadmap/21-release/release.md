## [~] Installation source safety and 0.0.1 {#release}
Gate: Gate the small verified CPU/CUDA subset, not every later milestone. Document exclusions explicitly.
Files: `tests/release/test_clean_install.py` (new), `tests/spec/test_verify_install.py` (new), `src/krn/runtime/api.py` (`device_of` message only), `src/krn/hw/system.py` (`System.target` fix text only), `tests/hw/test_system.py`, `README.md`, `CHANGELOG.md`, `../krn.dev/src/content/docs/start/install.md`, `../krn.dev/src/content/docs/start/prerequisites.md`; at publication only `pyproject.toml` (the `version` line)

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

### [!] Language starters {#release-starters .contract}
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
