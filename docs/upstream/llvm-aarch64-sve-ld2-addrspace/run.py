import sys
from pathlib import Path

import llvmlite
import llvmlite.binding as llvm

llvm.initialize_native_target()
llvm.initialize_native_asmprinter()
print("llvmlite", llvmlite.__version__, "LLVM", llvm.llvm_version_info, flush=True)
target = llvm.Target.from_triple("aarch64-unknown-linux-gnu").create_target_machine(opt=2)
module = llvm.parse_assembly(Path(sys.argv[1]).read_text())
module.verify()
print(target.emit_assembly(module).count("ld2"), "ld2 instructions", flush=True)
