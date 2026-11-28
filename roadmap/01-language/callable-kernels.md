## [~] Callable kernels {#callable-kernels}
Gate: Compile known behavior with the caller; retain runtime data and effect checks, without promising compulsory inlining or dynamic device function pointers.

### [~] Callable types {#callable-signature}
Depends: #api-shapes #api-values
Refs: 387, 384

Extend the existing FunctionVal representation with checked Kernel parameter/result types, shape relations and a transitive effect summary instead of creating a second callable IR.

### [x] Typing probe {#callable-typecheck-probe .research}
Depends: #callable-signature
Refs: 387, 389

Prototype type-checker fixtures for Kernel signatures, ordinary named callback calls, generic functions and bound methods before freezing decorator overloads, reporting lost parameter or result information instead of hiding it behind Callable ellipsis.

- Resolve the current scalar-decorator function type versus proposed Kernel-parameter mismatch.
- Preserve standard Python argument names and runtime signature validation.
- Arbitrary partial-binding type inference is a separate optional API problem and must not block ordinary calls.

### [x] Function binding {#callable-binding}
Depends: #callable-signature
Refs: 389, 387

Done (manager, 2026-11-11): kernel values and `functools.partial` arguments run on the M4 Pro; examples 155, 660 and 720 are working examples (their planned pages are deleted). The NVIDIA cards have not run them yet.

Bind functions, keyword-only callback parameters and admitted partials using Python argument rules before specialization, rejecting missing names, duplicate binding and unsupported placeholders.

Admitted partials (manager, 2026-11-06, under the owner's rule to decide details while building): a `functools.partial` whose `func` is a krn kernel or device function, or another admitted partial, which is flattened first. Its positional and keyword arguments bind by Python's own rules, `functools.Placeholder` positions included (3.14). Each bound value is checked exactly as the same value passed at the call would be: a dtype, or a scalar that reaches a constant place and is never stored (W3), specializes, and a tensor stays a runtime operand. Refused with a `TypeError` that names these accepted forms: `functools.partialmethod`, a partial over any other callable, and a placeholder Python itself rejects (trailing, or given as a keyword).

### [x] Captured operands {#callable-captures}
Depends: #api-capture-effects #callable-binding
Refs: 385, 388, 408

Lift read-only tensor captures and typed receiver fields into runtime operands with explicit lifetimes while specializing only callable code and constant values (W3).

### [x] Effect admission {#callable-effects}
Depends: #error-policy #callable-signature
Refs: 384, 360

Infer reads, writes, allocation, checked exceptions and collective participation through callback calls, and reject effects that a template cannot safely schedule.

### [x] Bound methods {#callable-methods}
Depends: #callable-captures
Refs: 388, 387

Compile concrete struct receivers with self calls and single-inheritance overrides, resolving super statically and rejecting unsupported descriptors or multiple inheritance instead of silently merging bases.

### [x] Composition cache {#callable-cache}
Depends: #callable-captures #callable-effects
Refs: 386, 385

Key composed artifacts by transitive source identity, normalized constants, capture metadata and semantic settings while excluding runtime buffer contents and preserving source-aware diagnostics. Verify that separately constructed closures with equivalent code, constants and capture metadata share compatible code while differing declared constants invalidate it; Python object identity alone is not the semantic key.

### [x] Composition cases {#callable-cases}
Depends: #callable-methods #callable-cache
Refs: 387, 384

Verify named functions, two callbacks, partial defaults, captured-buffer updates, bound receivers and rejected recursive or effectful callbacks with independent expected outputs. Check declared effects against the transitive body rather than trusting user annotations, and keep unsupported higher-order forms out of public supported-type claims.
