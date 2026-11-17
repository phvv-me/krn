## [~] PyTorch operators {#torch-operators}
Gate: Optional integration uses Torch’s dispatcher and differentiation engine; core krn remains independent of Torch.

### [~] Operator schema {#torch-schema}
Depends: #return-structure #framework-memory
Refs: 454

Register one fresh-output krn operator with a truthful mutation schema and the current custom_op no-output-alias restrictions, refusing unsupported devices or types instead of hidden copies and admitting in-place adapters only through an allowed mutation and return contract.

Triage, 2026-11-12: built, its proof to redo. lib/torch_ops.py register() builds custom_op with mutates_args, refuses non-tensor parameters and bad mutates, and returns torch.Tensor for fresh outputs or None for in-place; _admitted refuses devices outside cpu, cuda and mps, multi-device and non-contiguous inputs before the body runs; no opchec…. Next proof: torch.library.opcheck on one fresh-output and one in-place krn op, plus refusal tests, in the krn-interop environment.

### [~] Fake tensors {#torch-fake}
Depends: #return-metadata #torch-schema
Refs: 454

Provide shape, stride, dtype, device and offset propagation without running a kernel so torch.compile and export can reason about admitted outputs.

### [x] Autograd registration {#torch-grad-registration}
Depends: #torch-schema
Refs: 455

Register a tiny selected backward through torch.library.register_autograd with saved-tensor context and Torch-understood operations or separately registered krn backward kernels.

### [~] Interop checks {#torch-interop-checks}
Depends: #torch-fake #torch-grad-registration
Refs: 454, 455, 453

Verify eager and compiled forward, opcheck, gradcheck, stream handoff and missing-backward errors, then inject a checked forward failure immediately before a plain Torch consumer, backward and graph replay, admitting asynchronous exposure only when errors propagate or otherwise synchronizing and checking at the adapter boundary or refusing that mode.

State, 2026-11-13: `tests/integration/test_torch_interop.py` holds the opcheck and gradcheck cases.
