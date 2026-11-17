## [~] Reusable blocks {#reusable-blocks}
Gate: Reuse the callable and layout contracts; add no second template language or mandatory binary distribution.

### [~] Block contracts {#blocks-contract}
Depends: #callable-effects #callable-cache #layout-ir-abi
Refs: 532, 533, 384, 360, 386, 385

Define reusable source-level tile operations through ordinary typed kernel callables, declaring shape/layout, dtype, effects, participant scope, scratch lifetime and target requirements before composing them.

- Case: study CUTLASS thread/warp/block operators and ThunderKittens register/shared tiles, retaining their useful contracts without importing vendor-specific scopes into every krn program.
- Failure: reject incompatible layouts, unsafe source/destination aliasing and mismatched collective participants at the composition call site.

### [x] Composition cases {#blocks-composition}
Depends: #blocks-contract
Refs: 532, 533, 384, 360, 386, 385

Compile a caller-supplied pointwise epilogue into a tiled update and compare it with the same unfused operations, exposing any required layout conversion and retaining callback source locations.

- Case: for A=\[\[1,2],\[3,4]], B=I and bias=\[-2,1], relu(A@B+bias) must produce \[\[0,3],\[1,5]] with and without composition.
- Cache: changing runtime input values reuses compatible code; changing callback code, declared constants or semantic settings invalidates affected artifacts.
- Scope: this portable fixture precedes optional async load/MMA/epilogue pipelines; it does not require every vendor adapter.
