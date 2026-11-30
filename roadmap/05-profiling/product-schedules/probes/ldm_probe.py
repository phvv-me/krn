"""Does ldmatrix with b8 elements exist on this card, and what fragment does a lane get? A 16 x 16 byte matrix whose
byte is its own index (16 * row + col) is read by one warp, lane l naming the row `l & 15`, and each lane's registers
are printed as (row, col) pairs."""

import ctypes
import faulthandler
import sys

import numpy as np
from cuda.bindings import driver as cu
from cuda.core import Program, ProgramOptions

faulthandler.enable()


def check(result):
    code = result[0]
    if code != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{code}: {cu.cuGetErrorString(code)}")
    return result[1] if len(result) == 2 else result[1:]


TEMPLATE = """
.version 8.8
.target {arch}
.address_size 64

.visible .entry probe(.param .u64 src, .param .u64 out)
{{
    .reg .b32 lane, r<4>, addr, rowa, row;
    .reg .b64 sp, op, ap, gp;
    .shared .align 16 .b8 tile[1024];
    ld.param.u64 sp, [src];
    ld.param.u64 op, [out];
    mov.u32 lane, %tid.x;
    and.b32 row, lane, 15;
    mul.wide.u32 gp, row, 16;
    add.s64 gp, sp, gp;
    mov.u32 addr, tile;
    shl.b32 rowa, row, 4;
    add.u32 rowa, rowa, addr;
    ld.global.v4.b32 {{r0, r1, r2, r3}}, [gp];
    st.shared.v4.b32 [rowa], {{r0, r1, r2, r3}};
    bar.sync 0;
    {load}
    mul.wide.u32 ap, lane, 16;
    add.s64 op, op, ap;
    st.global.v4.b32 [op], {{r0, r1, r2, r3}};
    ret;
}}
"""


def attempt(arch: str, load: str, count: int) -> None:
    regs = ", ".join(f"r{i}" for i in range(count))
    text = TEMPLATE.format(arch=arch, load=load.format(regs=regs))
    name = load.split()[0]
    try:
        cubin = bytes(Program(text, "ptx", ProgramOptions(arch=arch)).compile("cubin").code)
    except Exception as error:  # noqa: BLE001
        print(f"{name}: refused: {error!r}"[:300])
        return
    module = check(cu.cuModuleLoadData(cubin))
    function = check(cu.cuModuleGetFunction(module, b"probe"))
    matrix = np.arange(256, dtype=np.uint8).reshape(16, 16)
    src = check(cu.cuMemAlloc(256))
    out = check(cu.cuMemAlloc(32 * 16))
    check(cu.cuMemcpyHtoD(src, matrix.ctypes.data, 256))
    check(cu.cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, ((int(src), int(out)), (ctypes.c_void_p, ctypes.c_void_p)), 0))
    check(cu.cuCtxSynchronize())
    got = np.zeros((32, 4), np.uint32)
    check(cu.cuMemcpyDtoH(got.ctypes.data, out, got.nbytes))
    print(name, "accepted")
    for lane in (0, 1, 2, 3, 4, 5, 8, 9):
        words = [[divmod(b, 16) for b in got[lane, i].tobytes()] for i in range(count)]
        print(f"  lane {lane}: {words}")


def main() -> None:
    check(cu.cuInit(0))
    device = check(cu.cuDeviceGet(0))
    context = check(cu.cuDevicePrimaryCtxRetain(device))
    check(cu.cuCtxSetCurrent(context))
    major = check(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device))
    minor = check(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device))
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    print("compiling for", arch)
    forms = [
        ("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {{{regs}}}, [rowa];", 1),
        ("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {{{regs}}}, [rowa];", 1),
        ("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {{{regs}}}, [rowa];", 2),
        ("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {{{regs}}}, [rowa];", 4),
    ]
    for form, count in forms:
        attempt(arch, form, count)


if __name__ == "__main__":
    main()
