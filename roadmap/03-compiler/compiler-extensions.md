## [~] Compiler extensions {#compiler-extensions}
Gate: Private compiler contracts first; no mandatory Triton dependency or public plugin API is implied.

### [x] Pass boundaries {#compiler-hooks}
Depends: #ir-validation #ir-lowering
Refs: 355, 356, 61

### [!] Compilation identity {#compiler-extension-cache}
Depends: #num-config-snapshot #compiler-hooks
Refs: 356, 358

### [!] uTLX study {#compiler-plugin-admission .research}
Depends: #compiler-hooks #compiler-extension-cache
Refs: 355, 357, 358, 359

### [x] Pass checks {#compiler-extension-checks .verify}
Depends: #ir-async-effects #compiler-extension-cache
Refs: 356, 61, 355
