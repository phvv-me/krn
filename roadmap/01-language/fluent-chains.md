## [~] Fluent chains {#fluent-chains}
Gate: A tile chain written in one statement, or through helpers, compiles to one expression per element on CPU and CUDA with the same bits as the unfused reference (the Apple GPU backend (Mojo) joins when it returns), and every fusion boundary names its step.
Files: src/krn/compiler/capture.py, src/krn/compiler/ir.py, src/krn/compiler/emit.py, src/krn/frontend/memory.py, src/krn/frontend/tile.py, src/krn/frontend/tensor.py, src/krn/errors.py, src/krn/compiler/debug.py, tests/frontend/test_fluent_*.py, tests/compiler/test_fluent_binding.py, tests/typing/chains_*.py, examples/working/contracts/arrays/13_fluent_chain.py
Depends: #api-values #lang-return-capture

### [x] Method steps {#fluent-method-steps}

**Do.** `x.map(f)` and `x.where(c, y)` expand through the same path as `f(x)` and `where(c, x, y)`. Each step's error span points at its method name, not at the start of the chain.

### [~] Helper binding {#fluent-helper-binding}
Depends: #fluent-method-steps #callable-binding

### [~] Tile typing and conditionals {#fluent-tile-typing .contract}
Depends: #api-shapes #fluent-method-steps

### [x] Fused contract {#fluent-fused}
Depends: #callable-effects #fluent-helper-binding

### [~] Chain cache {#fluent-cache}
Depends: #callable-cache #fluent-helper-binding

### [~] Lambda steps {#fluent-lambdas}
Depends: #lang-closures #fluent-method-steps

### [~] In-place twins {#fluent-inplace}
Depends: #fluent-method-steps #fluent-tile-typing

### [x] Replace helpers {#fluent-replace}
Depends: #fluent-method-steps

### [~] Backend parity {#fluent-parity}
Depends: #num-fma #checked-error-boundary #fluent-helper-binding #fluent-inplace

### [~] Explain and examples {#fluent-examples}
Depends: #fluent-cache #fluent-parity #fluent-fused

### [x] Decided: Whole tile map {#fluent-decision-whole-tile .decision}

`x.map(f)` applies `f` to the whole tile, exactly as `f(x)`, through one expansion path for helpers, lambdas (after #lang-closures), krn math functions and intrinsics. The scalar-function wording in `memory.py:90` and the planned quadrature example (`science-translations.md`) are respelled with tile types. Taken by the manager on 2026-11-05 from the owner's description of fluent chains as inlined helper calls; reversible at the milestone review.

### [x] Decided: Sum without axis {#fluent-decision-sum-all .decision}

`.sum()` with no axis reduces every element, as numpy, torch and polars do, once rank-0 results exist (#reduce-native). Until then the explicit axis stays required. Taken by the manager on 2026-11-05; reversible at the milestone review.

### [x] Decided: Hand-written fluent surface {#fluent-decision-handwritten .decision}

The fluent methods of tiles and tensors are declared by hand in `src/krn/frontend/tile.py` and `src/krn/frontend/tensor.py`, each as its own `def` with its signature, overloads and docstring, and krn keeps no generator of functions or methods (the owner's rule of 2026-10-09; the generator `krn._internals.codegen.ops` was removed with the owner on 2026-11-06, "simpler, more general"). A generator of data tables from a pinned standard, such as `src/krn/data/_unicode_codegen.py`, generates no functions and stays. They live in two classes, `Tile` (`src/krn/frontend/tile.py`) and `Tensor` (`src/krn/frontend/tensor.py`), one class per module with members in alphabetical order. Mainboard no longer limits a module's length (owner, 2026-11-06), and krn turns ALL-CLAS0003 off, since it counts every overload. The two classes become one when #module-tensor makes `Tile` an alias of `Tensor`.
