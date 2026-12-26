"""Compile `repro.ll` for this machine at levels 0 and 2 and call it on 1, 1 and -1, whose exact sum is zero."""

import ctypes
import logging
from pathlib import Path

import llvmlite
import llvmlite.binding as llvm

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("fnmadd")

llvm.initialize_native_target()
llvm.initialize_native_asmprinter()
log.info("llvmlite %s, LLVM %s, %s", llvmlite.__version__, llvm.llvm_version_info, llvm.get_process_triple())
for level in (0, 2):
    module = llvm.parse_assembly(Path(__file__).with_name("repro.ll").read_text())
    machine = llvm.Target.from_default_triple().create_target_machine(opt=level)
    body = [line.strip() for line in machine.emit_assembly(module).splitlines() if "madd" in line or "fneg" in line]
    engine = llvm.create_mcjit_compiler(module, machine)
    engine.finalize_object()
    signature = ctypes.CFUNCTYPE(*(ctypes.c_float,) * 4)
    negated = signature(engine.get_function_address("negated"))
    log.info("O%d: -(1 * 1 - 1) = %s, expected -0.0, from %s", level, negated(1.0, 1.0, -1.0), body)
