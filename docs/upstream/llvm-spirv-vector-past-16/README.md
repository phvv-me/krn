# LLVM 22.1's SPIR-V backend ends the process on a vector of more than 16 elements

llvmlite 0.50.0 (LLVM 22.1.0), `spirv64v1.5-unknown-unknown`: a module that puts a vector of 32 bytes together from its
elements makes the backend stop with "unable to legalize instruction … G_BUILD_VECTOR", at level 0 and at level 2. The
same module with 16 elements compiles. OpenCL has no vector of more than 16 elements, and other LLVM backends split a
wider one.

`build_vector.ll` reproduces it, and `output.txt` holds what both forms do.

krn met it on December 25 through softmax and GELU of 8-bit floats on an Arc Pro B70, once an access there moved 32
bytes. An access of krn now holds at most 16 values on every device.

## State

Not filed. The tracker of LLVM is not searched yet.
