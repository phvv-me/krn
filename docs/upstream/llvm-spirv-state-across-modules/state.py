"""Write one module MANY times in one process with LLVM's SPIR-V backend, setting -spirv-ext once (`once`) or before
each emission (`each`), and keep each binary as OUT<i>.spv, to find which state makes later binaries invalid."""

import sys
from pathlib import Path

import llvmlite.binding as llvm

source, mode, out = Path(sys.argv[1]).read_text(), sys.argv[2], sys.argv[3]
llvm.initialize_all_targets()
llvm.initialize_all_asmprinters()
option = "-spirv-ext=+SPV_INTEL_subgroups,+SPV_KHR_bit_instructions"
if mode == "once":
    llvm.set_option("krn", option)
for i in range(8):
    if mode == "each":
        llvm.set_option("krn", option)
    machine = llvm.Target.from_triple("spirv64v1.5-unknown-unknown").create_target_machine(opt=0)
    parsed = llvm.parse_assembly(source)
    parsed.verify()
    Path(f"{out}{i}.spv").write_bytes(machine.emit_object(parsed))
