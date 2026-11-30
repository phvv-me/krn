## [~] Callable kernels {#callable-kernels}
Gate: Compile known behavior with the caller; retain runtime data and effect checks, without promising compulsory inlining or dynamic device function pointers.

### [~] Callable types {#callable-signature}
Depends: #api-shapes #api-values

### [x] Typing probe {#callable-typecheck-probe .research}
Depends: #callable-signature

### [x] Function binding {#callable-binding}
Depends: #callable-signature

### [x] Captured operands {#callable-captures}
Depends: #api-capture-effects #callable-binding

### [x] Effect admission {#callable-effects}
Depends: #error-policy #callable-signature

### [x] Bound methods {#callable-methods}
Depends: #callable-captures

### [x] Composition cache {#callable-cache}
Depends: #callable-captures #callable-effects

### [x] Composition cases {#callable-cases}
Depends: #callable-methods #callable-cache
