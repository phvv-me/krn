## [~] Fluent chains {#fluent-chains}
Gate: A tile chain written in one statement, or through helpers, compiles to one expression per element on CPU and CUDA with the same bits as the unfused reference (the Apple GPU backend (Mojo) joins when it returns), and every fusion boundary names its step.
Files: src/krn/compiler/capture.py, src/krn/compiler/ir.py, src/krn/compiler/emit.py, src/krn/frontend/memory.py, src/krn/frontend/tile.py, src/krn/frontend/tensor.py, src/krn/errors.py, src/krn/compiler/debug.py, tests/frontend/test_fluent_*.py, tests/compiler/test_fluent_binding.py, tests/typing/chains_*.py, examples/working/contracts/arrays/13_fluent_chain.py
Depends: #api-values #lang-return-capture

### [~] Helper binding {#fluent-helper-binding}
Depends: #fluent-method-steps #callable-binding

### [~] Tile typing and conditionals {#fluent-tile-typing .contract}
Depends: #api-shapes #fluent-method-steps

### [~] Chain cache {#fluent-cache}
Depends: #callable-cache #fluent-helper-binding

### [~] Lambda steps {#fluent-lambdas}
Depends: #lang-closures #fluent-method-steps

### [~] In-place twins {#fluent-inplace}
Depends: #fluent-method-steps #fluent-tile-typing

### [~] Backend parity {#fluent-parity}
Depends: #num-fma #checked-error-boundary #fluent-helper-binding #fluent-inplace

### [~] Explain and examples {#fluent-examples}
Depends: #fluent-cache #fluent-parity #fluent-fused
