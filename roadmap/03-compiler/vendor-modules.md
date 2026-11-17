## [~] Vendor modules under `krn.lang` {#vendor-modules}

Owner decision of 2026-11-08 (CONTRIBUTING rule 14). What only one vendor has (the Neural Engine, a vendor's matrix instructions, CUDA graphs, clusters, raw intrinsics) lives in `krn.lang.nv`, `krn.lang.apple`, `krn.lang.amd`, `krn.lang.intel` or `krn.lang.qc`, never in the portable core. The vendor key is `nv` everywhere. Audit: AIZK "krn vendor-module audit".

State, 2026-11-13: active: see #vendor-modules-move and #vendor-catalog.

### [~] Move vendor-only code {#vendor-modules-move}
**Do.** Move every vendor-only public name into its `krn.lang.<vendor>` module, with no alias left behind. **Check.** The public surface lists no vendor name outside `krn.lang`; the examples pass on NVIDIA and Apple.

State, 2026-11-13: started by earlier lanes: `krn.lang.nv` holds the NVIDIA-only N:M sparse products (`nm_matmul`) and the 94 SIMD instructions on packed words, used by `krn.lib` and `test_nm_mixed_inputs.py`. A move of the root name `cluster` there was tried and reverted the same night: it made examples and tests depend on `krn.lang`, which imports the whole CUDA backend, and the stable-dependencies rule (ALL-ARCH0003) refused it. Open: a vendor module that loads no backend until a device is used, then `cluster`, `Blocks(cluster=...)`, the vendor members of `Feature` and `Space`, the NVIDIA runtime and profile modules, `krn.lang.apple`, and listing the vendor modules in the public manifest.

### [~] Catalog matches lowerings {#vendor-catalog}
**Do.** The catalog's "lowered" column agrees with what each printer really lowers. **Check.** A property that walks the catalog and compiles each admitted row per target.

State, 2026-11-13: `tests/integration/test_catalog_libm_rows.py` walks the public libm rows and compiles and checks each on both Mac devices against SciPy or NumPy (erfinv, erfcinv and erfcx run through operation bodies on Apple). Open: the non-libm rows, and the NVIDIA column on a card.
