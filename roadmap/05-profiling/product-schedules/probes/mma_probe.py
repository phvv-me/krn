"""Raw PTX probe of the narrow float matrix instructions: the fragment layouts, the 4 and 6-bit containers, and the
exactness against the decoded values. One warp, registers given straight from global memory, so nothing but the
instruction is under test.

python mma_probe.py [form ...]   forms: plain (sm_89 style e4m3/e5m2), kind (kind::f8f6f4)
"""

import ctypes
import faulthandler
faulthandler.enable()
import itertools
import sys

import ml_dtypes
import numpy as np
from cuda.bindings import driver as cu
from cuda.core import Program, ProgramOptions

KINDS = {
    "e4m3": ml_dtypes.float8_e4m3fn,
    "e5m2": ml_dtypes.float8_e5m2,
    "e3m2": ml_dtypes.float6_e3m2fn,
    "e2m3": ml_dtypes.float6_e2m3fn,
    "e2m1": ml_dtypes.float4_e2m1fn,
}
BITS = {"e4m3": 8, "e5m2": 8, "e3m2": 6, "e2m3": 6, "e2m1": 4}


def check(result):
    code = result[0]
    if code != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{code}: {cu.cuGetErrorString(code)}")
    return result[1] if len(result) == 2 else result[1:]


def ptx_text(arch: str, form: str, a: str, b: str) -> str:
    kind = ".kind::f8f6f4" if form == "kind" else ""
    version = "8.8"
    return f"""
.version {version}
.target {arch}
.address_size 64

.visible .entry probe(.param .u64 regs, .param .u64 out)
{{
    .reg .b32 a<4>, b<2>, c<4>, r<12>;
    .reg .f32 d<4>;
    .reg .b32 lane, off;
    .reg .b64 rp, op, ap;
    ld.param.u64 rp, [regs];
    ld.param.u64 op, [out];
    mov.u32 lane, %tid.x;
    mul.wide.u32 ap, lane, 24;
    add.s64 rp, rp, ap;
    ld.global.b32 a0, [rp];
    ld.global.b32 a1, [rp+4];
    ld.global.b32 a2, [rp+8];
    ld.global.b32 a3, [rp+12];
    ld.global.b32 b0, [rp+16];
    ld.global.b32 b1, [rp+20];
    mov.f32 d0, 0f00000000;
    mov.f32 d1, 0f00000000;
    mov.f32 d2, 0f00000000;
    mov.f32 d3, 0f00000000;
    mma.sync.aligned.m16n8k32.row.col{kind}.f32.{a}.{b}.f32 {{d0, d1, d2, d3}}, {{a0, a1, a2, a3}}, {{b0, b1}}, {{d0, d1, d2, d3}};
    mul.wide.u32 ap, lane, 16;
    add.s64 op, op, ap;
    st.global.f32 [op], d0;
    st.global.f32 [op+4], d1;
    st.global.f32 [op+8], d2;
    st.global.f32 [op+12], d3;
    ret;
}}
"""


def finite_codes(name: str) -> np.ndarray:
    """Every code of the format that is a finite number, as an integer array."""
    codes = np.arange(1 << BITS[name], dtype=np.uint8)
    return codes[np.isfinite(decode(name, codes))]


def decode(name: str, codes: np.ndarray) -> np.ndarray:
    """The float64 of each code (one to a byte, low bits)."""
    dtype = KINDS[name]
    return codes.astype(np.uint8).view(dtype).astype(np.float64)


def container(name: str, codes: np.ndarray, shift: int) -> np.ndarray:
    """The byte an operand of this format takes in a fragment: its code, moved up by `shift` bits."""
    return (codes.astype(np.uint8) << shift).astype(np.uint8)


def fragments(a_bytes: np.ndarray, b_bytes: np.ndarray) -> np.ndarray:
    """The 32 lanes' registers (4 for A, 2 for B) of A (16x32) and B (32x8) bytes, by the documented layout."""
    regs = np.zeros((32, 6), np.uint32)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for r in range(4):
            row = g + 8 * (r & 1)
            col0 = 4 * t + 16 * (r >> 1)
            regs[lane, r] = int.from_bytes(a_bytes[row, col0 : col0 + 4].tobytes(), "little")
        for r in range(2):
            k0 = 4 * t + 16 * r
            regs[lane, 4 + r] = int.from_bytes(b_bytes[k0 : k0 + 4, g].tobytes(), "little")
    return regs


def run(arch: str, form: str, a_name: str, b_name: str, shift_a: int, shift_b: int, trials: int = 8) -> tuple[bool, str]:
    ptx = ptx_text(arch, form, a_name, b_name)
    try:
        cubin = bytes(Program(ptx, "ptx", ProgramOptions(arch=arch)).compile("cubin").code)
    except Exception as error:  # noqa: BLE001 - a probe reports what the toolchain says
        return False, f"compile: {str(error).strip().splitlines()[-1][:160]}"
    module = check(cu.cuModuleLoadData(cubin))
    function = check(cu.cuModuleGetFunction(module, b"probe"))
    rng = np.random.default_rng(0)
    a_codes, b_codes = finite_codes(a_name), finite_codes(b_name)
    worst = 0.0
    for _ in range(trials):
        a = rng.choice(a_codes, (16, 32))
        b = rng.choice(b_codes, (32, 8))
        want = decode(a_name, a) @ decode(b_name, b)
        regs = fragments(container(a_name, a, shift_a), container(b_name, b, shift_b))
        regs_d = check(cu.cuMemAlloc(regs.nbytes))
        out_d = check(cu.cuMemAlloc(32 * 16))
        check(cu.cuMemcpyHtoD(regs_d, regs.ctypes.data, regs.nbytes))
        args = (int(regs_d), int(out_d)), (ctypes.c_void_p, ctypes.c_void_p)
        check(cu.cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, args, 0))
        check(cu.cuCtxSynchronize())
        out = np.zeros((32, 4), np.float32)
        check(cu.cuMemcpyDtoH(out.ctypes.data, out_d, out.nbytes))
        got = np.zeros((16, 8), np.float64)
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            got[g, 2 * t], got[g, 2 * t + 1] = out[lane, 0], out[lane, 1]
            got[g + 8, 2 * t], got[g + 8, 2 * t + 1] = out[lane, 2], out[lane, 3]
        worst = max(worst, float(np.abs(got - want).max() / (np.abs(want).max() or 1.0)))
        check(cu.cuMemFree(regs_d))
        check(cu.cuMemFree(out_d))
    check(cu.cuModuleUnload(module))
    return worst < 1e-5, f"max relative error {worst:.3g}"


def main() -> None:
    check(cu.cuInit(0))
    device = check(cu.cuDeviceGet(0))
    context = check(cu.cuDevicePrimaryCtxRetain(device))
    check(cu.cuCtxSetCurrent(context))
    major = check(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device))
    minor = check(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device))
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    forms = sys.argv[1:] or ["plain", "kind"]
    print(f"device sm_{major}{minor}, compiling for {arch}")
    for form in forms:
        pairs = itertools.product(("e4m3", "e5m2"), repeat=2) if form == "plain" else itertools.product(KINDS, repeat=2)
        for a_name, b_name in pairs:
            shifts = {"e2m1": (0, 2)}
            for shift_a, shift_b in itertools.product(shifts.get(a_name, (0,)), shifts.get(b_name, (0,))):
                ok, why = run(arch, form, a_name, b_name, shift_a, shift_b)
                print(f"{form:5s} {a_name}x{b_name} shifts {shift_a},{shift_b}: {'MATCH' if ok else 'DIFFERS'} {why}")


if __name__ == "__main__":
    main()
