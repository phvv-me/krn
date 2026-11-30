"""The block-scaled mma.sync forms of sm_120a on raw PTX: which lane supplies which row's and column's scale, and
whether the instruction computes (A * scale_A) (B * scale_B) + C with one scale for each block of k.

python scale_probe.py [mxf8 | mxf4 | nvf4] ...
"""

import ctypes
import faulthandler
import sys

import ml_dtypes
import numpy as np
from cuda.bindings import driver as cu
from cuda.core import Program, ProgramOptions

faulthandler.enable()

FORMS = {
    # name: (instruction head, k, scale block, e2m1 packed, scale type, a and b types)
    "mxf8": ("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0", 32, 32, False, "ue8m0"),
    "mxf4": ("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0", 64, 32, True, "ue8m0"),
    "nvf4": ("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3", 64, 16, True, "ue4m3"),
    "nvf4x": ("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0", 64, 32, True, "ue8m0"),
}


def check(result):
    code = result[0]
    if code != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{code}: {cu.cuGetErrorString(code)}")
    return result[1] if len(result) == 2 else result[1:]


def ptx_text(arch: str, head: str, bid: tuple[int, int], tid: tuple[int, int]) -> str:
    return f"""
.version 8.8
.target {arch}
.address_size 64

.visible .entry probe(.param .u64 regs, .param .u64 out)
{{
    .reg .b32 a<4>, b<2>, sa, sb, lane;
    .reg .f32 d<4>;
    .reg .b16 bida, tida, bidb, tidb;
    .reg .b64 rp, op, ap;
    ld.param.u64 rp, [regs];
    ld.param.u64 op, [out];
    mov.u32 lane, %tid.x;
    mul.wide.u32 ap, lane, 32;
    add.s64 rp, rp, ap;
    ld.global.b32 a0, [rp];
    ld.global.b32 a1, [rp+4];
    ld.global.b32 a2, [rp+8];
    ld.global.b32 a3, [rp+12];
    ld.global.b32 b0, [rp+16];
    ld.global.b32 b1, [rp+20];
    ld.global.b32 sa, [rp+24];
    ld.global.b32 sb, [rp+28];
    mov.b16 bida, {bid[0]};
    mov.b16 tida, {tid[0]};
    mov.b16 bidb, {bid[1]};
    mov.b16 tidb, {tid[1]};
    mov.f32 d0, 0f00000000;
    mov.f32 d1, 0f00000000;
    mov.f32 d2, 0f00000000;
    mov.f32 d3, 0f00000000;
    {head} {{d0, d1, d2, d3}}, {{a0, a1, a2, a3}}, {{b0, b1}}, {{d0, d1, d2, d3}}, sa, {{bida, tida}}, sb, {{bidb, tidb}};
    mul.wide.u32 ap, lane, 16;
    add.s64 op, op, ap;
    st.global.f32 [op], d0;
    st.global.f32 [op+4], d1;
    st.global.f32 [op+8], d2;
    st.global.f32 [op+12], d3;
    ret;
}}
"""


def ue4m3(byte: int) -> float:
    exponent, mantissa = byte >> 3, byte & 7
    if exponent == 0:
        return mantissa / 8 * 2.0**-6
    return (1 + mantissa / 8) * 2.0 ** (exponent - 7)


def scale_value(kind: str, byte: int) -> float:
    return 2.0 ** (byte - 127) if kind == "ue8m0" else ue4m3(byte)


def scale_bytes(kind: str, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Scale bytes that are finite, near 1 and distinct enough to tell apart: ue8m0 exponents -3..3, ue4m3 around 1."""
    if kind == "ue8m0":
        return rng.integers(127 - 3, 127 + 4, size=shape).astype(np.uint8)
    return rng.choice([0x30, 0x34, 0x38, 0x3C, 0x40, 0x44, 0x28, 0x2C], size=shape).astype(np.uint8)


def main() -> None:
    check(cu.cuInit(0))
    device = check(cu.cuDeviceGet(0))
    context = check(cu.cuDevicePrimaryCtxRetain(device))
    check(cu.cuCtxSetCurrent(context))
    arch = "sm_120a"
    names = sys.argv[1:] or list(FORMS)
    rng = np.random.default_rng(0)
    for name in names:
        head, k, block, packed, stype = FORMS[name]
        for bid, tid in (((0, 0), (0, 0)),):
            try:
                cubin = bytes(Program(ptx_text(arch, head, bid, tid), "ptx", ProgramOptions(arch=arch)).compile("cubin").code)
            except Exception as error:  # noqa: BLE001
                print(f"{name}: refused: {str(error).strip().splitlines()[-1][:200] if str(error).strip() else error!r}")
                continue
            module = check(cu.cuModuleLoadData(cubin))
            function = check(cu.cuModuleGetFunction(module, b"probe"))
            worst = 0.0
            for _ in range(6):
                # operand codes: 4-bit codes 0..15 or finite 8-bit codes, as arrays of codes
                if packed:
                    a_codes = rng.integers(0, 16, size=(16, k)).astype(np.uint8)
                    b_codes = rng.integers(0, 16, size=(k, 8)).astype(np.uint8)
                    a_vals = a_codes.view(ml_dtypes.float4_e2m1fn).astype(np.float64)
                    b_vals = b_codes.view(ml_dtypes.float4_e2m1fn).astype(np.float64)
                else:
                    a_dtype = ml_dtypes.float8_e4m3fn
                    all_a = np.arange(256, dtype=np.uint8)
                    all_a = all_a[np.isfinite(all_a.view(a_dtype).astype(np.float64))]
                    all_b = np.arange(256, dtype=np.uint8)
                    all_b = all_b[np.isfinite(all_b.view(ml_dtypes.float8_e4m3fn).astype(np.float64))]
                    a_codes = rng.choice(all_a, (16, k))
                    b_codes = rng.choice(all_b, (k, 8))
                    a_vals = a_codes.view(a_dtype).astype(np.float64)
                    b_vals = b_codes.view(ml_dtypes.float8_e4m3fn).astype(np.float64)
                # per-lane scale registers: byte j of lane l is the scale of block j
                blocks = k // block
                sa_lane = scale_bytes(stype, rng, (32, 4))
                sb_lane = scale_bytes(stype, rng, (32, 4))
                # the hypothesis: lane i supplies row i // 4 + 8 * (i % 2) of A and column i // 4 of B
                a_scale = np.zeros((16, blocks))
                b_scale = np.zeros((8, blocks))
                for lane in range(32):
                    for j in range(blocks):
                        if lane % 4 < 2:  # lanes 4g and 4g + 1 supply rows g and g + 8; the other two are not read
                            a_scale[lane // 4 + 8 * (lane % 4), j] = scale_value(stype, int(sa_lane[lane, j]))
                        if lane % 4 == 0:  # lane 4c supplies column c
                            b_scale[lane // 4, j] = scale_value(stype, int(sb_lane[lane, j]))
                want = np.zeros((16, 8))
                for j in range(blocks):
                    cols = slice(j * block, (j + 1) * block)
                    want += (a_vals[:, cols] * a_scale[:, [j]]) @ (b_vals[cols, :] * b_scale[:, j][None, :])
                regs = np.zeros((32, 8), np.uint32)
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    for r in range(4):
                        row = g + 8 * (r & 1)
                        if packed:
                            base = 8 * t + 32 * (r >> 1)
                            nibbles = a_codes[row, base : base + 8].astype(np.uint32)
                            regs[lane, r] = sum(int(n) << (4 * i) for i, n in enumerate(nibbles))
                        else:
                            base = 4 * t + 16 * (r >> 1)
                            regs[lane, r] = int.from_bytes(a_codes[row, base : base + 4].tobytes(), "little")
                    for r in range(2):
                        if packed:
                            base = 8 * t + 32 * r
                            nibbles = b_codes[base : base + 8, g].astype(np.uint32)
                            regs[lane, 4 + r] = sum(int(n) << (4 * i) for i, n in enumerate(nibbles))
                        else:
                            base = 4 * t + 16 * r
                            regs[lane, 4 + r] = int.from_bytes(b_codes[base : base + 4, g].tobytes(), "little")
                    regs[lane, 6] = int.from_bytes(sa_lane[lane].tobytes(), "little")
                    regs[lane, 7] = int.from_bytes(sb_lane[lane].tobytes(), "little")
                regs_d = check(cu.cuMemAlloc(regs.nbytes))
                out_d = check(cu.cuMemAlloc(32 * 16))
                check(cu.cuMemcpyHtoD(regs_d, regs.ctypes.data, regs.nbytes))
                check(cu.cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, ((int(regs_d), int(out_d)), (ctypes.c_void_p, ctypes.c_void_p)), 0))
                check(cu.cuCtxSynchronize())
                out = np.zeros((32, 4), np.float32)
                check(cu.cuMemcpyDtoH(out.ctypes.data, out_d, out.nbytes))
                got = np.zeros((16, 8))
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    got[g, 2 * t], got[g, 2 * t + 1] = out[lane, 0], out[lane, 1]
                    got[g + 8, 2 * t], got[g + 8, 2 * t + 1] = out[lane, 2], out[lane, 3]
                worst = max(worst, float(np.abs(got - want).max() / (np.abs(want).max() or 1.0)))
                check(cu.cuMemFree(regs_d))
                check(cu.cuMemFree(out_d))
            print(f"{name} bid {bid} tid {tid}: {'MATCH' if worst < 1e-5 else 'DIFFERS'} max relative error {worst:.3g}   [{head.split('.f32')[0]}]")


if __name__ == "__main__":
    main()
