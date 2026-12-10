"""Optimizes repro.ll for this host at speed 3 with llvmlite alone, counts the vector instructions of its assembly,
checks the result against zlib and logs the best of five calls over 16 MiB. argv: `scalar` (SLP off, llvmlite's
default), `slp` (SLP on, as clang runs it from -O2) or `vertical` (SLP on, horizontal reductions off). One mode a
process, since LLVM's options are global."""

import ctypes
import logging
import pathlib
import re
import sys
import time
import zlib

import llvmlite.binding as llvm

logging.basicConfig(level=logging.INFO, format="%(message)s")
mode = sys.argv[1]
if mode == "vertical":
    llvm.set_option("run", "-slp-vectorize-hor=false")
llvm.initialize_native_target()
llvm.initialize_native_asmprinter()
triple = llvm.get_default_triple()
machine = llvm.Target.from_triple(triple).create_target_machine(
    cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten(), opt=3, jit=True
)
module = llvm.parse_assembly((pathlib.Path(__file__).parent / "repro.ll").read_text())
module.triple = triple
tuning = llvm.create_pipeline_tuning_options(speed_level=3)
tuning.slp_vectorization = mode != "scalar"
builder = llvm.create_pass_builder(machine, tuning)
builder.getModulePassManager().run(module, builder)
text = machine.emit_assembly(module)
vector = len(re.findall(r"\bv\d+\.\d*[bhsd]\b", text))
engine = llvm.create_mcjit_compiler(module, machine)
engine.finalize_object()
crc32 = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_char_p, ctypes.c_int64)(engine.get_function_address("crc32"))
data = bytes(range(256)) * (1 << 16)
assert crc32(data, len(data)) == zlib.crc32(data), "the JIT's CRC differs from zlib's"
best = float("inf")
for _ in range(5):
    start = time.perf_counter()
    crc32(data, len(data))
    best = min(best, time.perf_counter() - start)
logging.info("%s: llvm %s, %s, %d vector operands, %.2f ms", mode, llvm.llvm_version_info, triple, vector, best * 1e3)
pathlib.Path(__file__).with_name(f"repro-{mode}.s").write_text(text)
