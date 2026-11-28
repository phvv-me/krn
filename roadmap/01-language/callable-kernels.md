## [~] Callable kernels {#callable-kernels}
Gate: Compile known behavior with the caller; retain runtime data and effect checks, without promising compulsory inlining or dynamic device function pointers.

### [~] Callable types {#callable-signature}
Depends: #api-shapes #api-values
Refs: 387, 384

### [x] Typing probe {#callable-typecheck-probe .research}
Depends: #callable-signature
Refs: 387, 389

### [x] Function binding {#callable-binding}
Depends: #callable-signature
Refs: 389, 387

### [x] Captured operands {#callable-captures}
Depends: #api-capture-effects #callable-binding
Refs: 385, 388, 408

### [x] Effect admission {#callable-effects}
Depends: #error-policy #callable-signature
Refs: 384, 360

### [x] Bound methods {#callable-methods}
Depends: #callable-captures
Refs: 388, 387

### [x] Composition cache {#callable-cache}
Depends: #callable-captures #callable-effects
Refs: 386, 385

### [x] Composition cases {#callable-cases}
Depends: #callable-methods #callable-cache
Refs: 387, 384
