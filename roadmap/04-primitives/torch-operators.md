## [~] PyTorch operators {#torch-operators}
Gate: Optional integration uses Torch’s dispatcher and differentiation engine; core krn remains independent of Torch.

### [~] Operator schema {#torch-schema}
Depends: #return-structure #framework-memory

### [~] Fake tensors {#torch-fake}
Depends: #return-metadata #torch-schema

### [x] Autograd registration {#torch-grad-registration}
Depends: #torch-schema

### [~] Interop checks {#torch-interop-checks}
Depends: #torch-fake #torch-grad-registration
