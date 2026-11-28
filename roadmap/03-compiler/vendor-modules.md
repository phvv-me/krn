## [~] Vendor modules under `krn.lang` {#vendor-modules}

Owner decision of 2026-11-08 (CONTRIBUTING rule 14). What only one vendor has (the Neural Engine, a vendor's matrix instructions, CUDA graphs, clusters, raw intrinsics) lives in `krn.lang.nv`, `krn.lang.apple`, `krn.lang.amd`, `krn.lang.intel` or `krn.lang.qc`, never in the portable core. The vendor key is `nv` everywhere. Audit: AIZK "krn vendor-module audit".

### [~] Move vendor-only code {#vendor-modules-move}
**Do.** Move every vendor-only public name into its `krn.lang.<vendor>` module, with no alias left behind. **Check.** The public surface lists no vendor name outside `krn.lang`; the examples pass on NVIDIA and Apple.

### [~] Catalog matches lowerings {#vendor-catalog}
**Do.** The catalog's "lowered" column agrees with what each printer really lowers. **Check.** A property that walks the catalog and compiles each admitted row per target.
