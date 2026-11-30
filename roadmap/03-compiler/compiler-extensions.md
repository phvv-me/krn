## [~] Compiler extensions {#compiler-extensions}
Gate: Private compiler contracts first; no mandatory Triton dependency or public plugin API is implied.

### [x] Pass boundaries {#compiler-hooks}
Depends: #ir-validation #ir-lowering

### [!] Compilation identity {#compiler-extension-cache}
Depends: #num-config-snapshot #compiler-hooks

### [!] uTLX study {#compiler-plugin-admission .research}
Depends: #compiler-hooks #compiler-extension-cache

### [x] Pass checks {#compiler-extension-checks .verify}
Depends: #ir-async-effects #compiler-extension-cache
