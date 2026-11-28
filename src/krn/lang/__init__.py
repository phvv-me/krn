"""The vendor-unique code, one module per vendor. `krn.lang.nv` holds the NVIDIA products that have no portable form
(the sparse tensor-core product) and the PTX instructions, one function per opcode: lane exchanges, matrices,
asynchronous copies, approximate math and narrow-float conversions. `krn.lang.apple` holds Metal's simdgroup
instructions, spelled as Metal spells them: lane exchanges, the 8x8 matrix unit and approximate math. A host call takes
device tensors, runs on their device's stream and says in its refusal which target lacks what it needs; an instruction
is called inside a kernel, which refuses it by name on every target that is not its vendor's."""
