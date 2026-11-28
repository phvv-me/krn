## [~] PyTorch operators {#torch-operators}
Gate: Optional integration uses Torch’s dispatcher and differentiation engine; core krn remains independent of Torch.

### [~] Operator schema {#torch-schema}
Depends: #return-structure #framework-memory
Refs: 454

### [~] Fake tensors {#torch-fake}
Depends: #return-metadata #torch-schema
Refs: 454

### [x] Autograd registration {#torch-grad-registration}
Depends: #torch-schema
Refs: 455

### [~] Interop checks {#torch-interop-checks}
Depends: #torch-fake #torch-grad-registration
Refs: 454, 455, 453
