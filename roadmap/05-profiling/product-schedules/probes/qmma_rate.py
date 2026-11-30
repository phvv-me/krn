"""The rate of the fp8 matrix instruction with nothing else in the loop (raw PTX, fragments in registers, accumulators in place):
what the pipe can do at a given number of warps a multiprocessor. python qmma_rate.py <blocks per SM> <threads> [independent accumulators]"""

import ctypes
import sys
import time

import numpy as np
from cuda.bindings import driver as cu
from cuda.core import Program, ProgramOptions


def check(result):
    code = result[0]
    if code != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{code}: {cu.cuGetErrorString(code)}")
    return result[1] if len(result) == 2 else result[1:]


import os

SHAPE, TYPES = ("m16n8k16", "f16.f16") if os.environ.get("FORM") == "f16" else ("m16n8k64", "e2m1.e2m1") if os.environ.get("FORM") in ("mxf4", "nvf4") else ("m16n8k32", os.environ.get("TYPES", "e4m3.e4m3"))

FORM = {"kind": ".kind::f8f6f4", "plain": "", "scaled": ".kind::mxf8f6f4.block_scale.scale_vec::1X", "f16": "", "mxf4": ".kind::mxf4.block_scale.scale_vec::2X", "nvf4": ".kind::mxf4nvf4.block_scale.scale_vec::4X"}[os.environ.get("FORM", "kind")]
TAIL = ", sa, {0, 0}, sb, {0, 0}" if os.environ.get("FORM") in ("scaled", "mxf4", "nvf4") else ""
SUFFIX = {"scaled": ".ue8m0", "mxf4": ".ue8m0", "nvf4": ".ue4m3"}.get(os.environ.get("FORM", ""), "")


def ptx(accs: int) -> str:
    regs = "\n".join(f"    mov.f32 d{i}_0, 0f00000000;\n    mov.f32 d{i}_1, 0f00000000;\n    mov.f32 d{i}_2, 0f00000000;\n    mov.f32 d{i}_3, 0f00000000;" for i in range(accs))
    body = "\n".join(
        f"    mma.sync.aligned.{SHAPE}.row.col{FORM}.f32.{TYPES}.f32{SUFFIX} {{d{i}_0, d{i}_1, d{i}_2, d{i}_3}}, {{a0, a1, a2, a3}}, {{b0, b1}}, {{d{i}_0, d{i}_1, d{i}_2, d{i}_3}}{TAIL};"
        for i in range(accs)
    )
    decls = "\n".join(f"    .reg .f32 d{i}_<4>;" for i in range(accs))
    sink = "\n".join(f"    add.f32 s, s, d{i}_0;" for i in range(accs))
    return f"""
.version 8.8
.target sm_120a
.address_size 64
.visible .entry rate(.param .u64 out, .param .u32 n)
{{
    .reg .b32 a<4>, b<2>, i, count, sa, sb;
    .reg .f32 s;
    .reg .b64 op;
    .reg .pred p;
{decls}
    ld.param.u64 op, [out];
    ld.param.u32 count, [n];
    mov.b32 a0, 0x3c3c3c3c; mov.b32 a1, 0x3c3c3c3c; mov.b32 a2, 0x3c3c3c3c; mov.b32 a3, 0x3c3c3c3c;
    mov.b32 b0, 0x3c3c3c3c; mov.b32 b1, 0x3c3c3c3c;
    mov.f32 s, 0f00000000;
    mov.b32 sa, 0x7f7f7f7f; mov.b32 sb, 0x7f7f7f7f;
{regs}
    mov.u32 i, 0;
L:
{body}
    add.u32 i, i, 1;
    setp.lt.u32 p, i, count;
    @p bra L;
{sink}
    st.global.f32 [op], s;
    ret;
}}
"""


per_sm, threads = int(sys.argv[1]), int(sys.argv[2])
accs = int(sys.argv[3]) if len(sys.argv) > 3 else 16
check(cu.cuInit(0))
dev = check(cu.cuDeviceGet(0))
ctx = check(cu.cuDevicePrimaryCtxRetain(dev))
check(cu.cuCtxSetCurrent(ctx))
sms = check(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev))
cubin = Program(ptx(accs), "ptx", ProgramOptions(arch="sm_120a")).compile("cubin")
module = check(cu.cuModuleLoadData(cubin.code))
kernel = check(cu.cuModuleGetFunction(module, b"rate"))
out = check(cu.cuMemAlloc(4))
count = 20000
args = [ctypes.c_uint64(int(out)), ctypes.c_uint32(count)]
holder = (ctypes.c_void_p * 2)(*(ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args))
blocks = sms * per_sm
for _ in range(2):
    check(cu.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, 0, holder, 0))
check(cu.cuCtxSynchronize())
start = time.perf_counter()
for _ in range(5):
    check(cu.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, 0, holder, 0))
check(cu.cuCtxSynchronize())
seconds = (time.perf_counter() - start) / 5
warps = blocks * threads // 32
flops = 2 * 16 * 8 * {"f16": 16, "mxf4": 64, "nvf4": 64}.get(os.environ.get("FORM", ""), 32) * accs * count * warps
print(f"{per_sm} blocks of {threads} threads, {accs} accumulators: {seconds * 1e3:8.2f} ms  {flops / seconds / 1e12:7.1f} TFLOPS  ({sms} SMs)")
