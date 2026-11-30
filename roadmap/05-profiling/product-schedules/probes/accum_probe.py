"""How many bits does the fp8 matrix instruction keep when it adds a product to a larger one, or to its accumulator?
One instruction, one output element: D = 1 * 1 + 2^-j (two products), and D = C + 2^-j (the accumulator C = 1)."""

import ctypes
import sys

import numpy as np
from cuda.bindings import driver as cu

import mma_probe as p


def run_once(function, a_bytes: np.ndarray, b_bytes: np.ndarray, c_value: float) -> float:
    regs = p.fragments(a_bytes, b_bytes)
    c = np.zeros((32, 4), np.float32)
    c[:, :] = 0.0
    # the accumulator element (row 0, col 0) lives in lane 0, register 0
    c[0, 0] = c_value
    regs_d = p.check(cu.cuMemAlloc(regs.nbytes))
    c_d = p.check(cu.cuMemAlloc(c.nbytes))
    out_d = p.check(cu.cuMemAlloc(c.nbytes))
    p.check(cu.cuMemcpyHtoD(regs_d, regs.ctypes.data, regs.nbytes))
    p.check(cu.cuMemcpyHtoD(c_d, c.ctypes.data, c.nbytes))
    args = (int(regs_d), int(c_d), int(out_d)), (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    p.check(cu.cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, args, 0))
    p.check(cu.cuCtxSynchronize())
    out = np.zeros((32, 4), np.float32)
    p.check(cu.cuMemcpyDtoH(out.ctypes.data, out_d, out.nbytes))
    for pointer in (regs_d, c_d, out_d):
        p.check(cu.cuMemFree(pointer))
    return float(out[0, 0])


def ptx(arch: str, form: str, a: str, b: str) -> str:
    """The probe's PTX with the accumulator read from memory rather than zeroed."""
    text = p.ptx_text(arch, form, a, b)
    text = text.replace(".param .u64 regs, .param .u64 out", ".param .u64 regs, .param .u64 cin, .param .u64 out")
    text = text.replace("ld.param.u64 op, [out];", "ld.param.u64 op, [out];\n    ld.param.u64 cp, [cin];")
    text = text.replace(".reg .b64 rp, op, ap;", ".reg .b64 rp, op, ap, cp;")
    zero = "\n".join(f"    mov.f32 d{i}, 0f00000000;" for i in range(4))
    load = "    mul.wide.u32 ap, lane, 16;\n    add.s64 cp, cp, ap;\n" + "\n".join(
        f"    ld.global.f32 d{i}, [cp+{4 * i}];" for i in range(4)
    )
    return text.replace(zero, load)


def main() -> None:
    p.check(cu.cuInit(0))
    device = p.check(cu.cuDeviceGet(0))
    context = p.check(cu.cuDevicePrimaryCtxRetain(device))
    p.check(cu.cuCtxSetCurrent(context))
    major = p.check(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device))
    minor = p.check(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device))
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    form = sys.argv[1] if len(sys.argv) > 1 else "plain"
    from cuda.core import Program, ProgramOptions

    cubin = bytes(Program(ptx(arch, form, "e4m3", "e4m3"), "ptx", ProgramOptions(arch=arch)).compile("cubin").code)
    module = p.check(cu.cuModuleLoadData(cubin))
    function = p.check(cu.cuModuleGetFunction(module, b"probe"))
    one = np.uint8(0x38)  # e4m3 1.0
    print(f"{arch} {form}: D(0,0) for 1*1 plus 2^-j from a second product, and for C=1 plus 2^-j")
    for j in range(1, 27):
        # second product 2^-j as 2^-x * 2^-y with x + y = j, each an e4m3 power of two down to 2^-9 (subnormal)
        x = min(j, 9)
        y = j - x
        if y > 9:
            break

        def code(power: int) -> np.uint8:
            """The e4m3 byte of 2^-power: normal down to 2^-6, subnormal to 2^-9."""
            if power <= 6:
                return np.uint8((7 - power) << 3)
            return np.uint8(1 << (9 - power))

        a = np.zeros((16, 32), np.uint8)
        b = np.zeros((32, 8), np.uint8)
        a[0, 0], b[0, 0] = one, one
        a[0, 1], b[1, 0] = code(x), code(y)
        two = run_once(function, a, b, 0.0)
        a[0, 1] = 0
        a1, b1 = np.zeros((16, 32), np.uint8), np.zeros((32, 8), np.uint8)
        a1[0, 1], b1[1, 0] = code(x), code(y)
        acc = run_once(function, a1, b1, 1.0)
        print(f"  j={j:2d}: two products {two - 1.0:.6e} (exact {2.0**-j:.6e}), accumulator {acc - 1.0:.6e}")


if __name__ == "__main__":
    main()
