"""Which rows of A and columns of B a lane's scale register scales, byte by byte, for each block-scaled form: every
operand is 1, every scale register is 2^0 but one byte of one lane, which is 2^3; the rows (columns) of the output that
change are the ones that byte scales."""

import ctypes
import sys

import numpy as np
from cuda.bindings import driver as cu
from cuda.core import Program, ProgramOptions

import scale_probe as sp

FORMS = {name: sp.FORMS[name] for name in ("mxf8", "mxf4", "nvf4")}


def one_code(name: str, packed: bool) -> tuple[int, int]:
    """The byte holding the value 1.0 of the A and B codes: e4m3 0x38, or two e2m1 nibbles 0x2 (1.0)."""
    return (0x22, 0x22) if packed else (0x38, 0x38)


def run(function, regs: np.ndarray) -> np.ndarray:
    regs_d = sp.check(cu.cuMemAlloc(regs.nbytes))
    out_d = sp.check(cu.cuMemAlloc(32 * 16))
    sp.check(cu.cuMemcpyHtoD(regs_d, regs.ctypes.data, regs.nbytes))
    sp.check(cu.cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, ((int(regs_d), int(out_d)), (ctypes.c_void_p, ctypes.c_void_p)), 0))
    sp.check(cu.cuCtxSynchronize())
    out = np.zeros((32, 4), np.float32)
    sp.check(cu.cuMemcpyDtoH(out.ctypes.data, out_d, out.nbytes))
    got = np.zeros((16, 8))
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        got[g, 2 * t], got[g, 2 * t + 1] = out[lane, 0], out[lane, 1]
        got[g + 8, 2 * t], got[g + 8, 2 * t + 1] = out[lane, 2], out[lane, 3]
    sp.check(cu.cuMemFree(regs_d))
    sp.check(cu.cuMemFree(out_d))
    return got


def main() -> None:
    sp.check(cu.cuInit(0))
    device = sp.check(cu.cuDeviceGet(0))
    context = sp.check(cu.cuDevicePrimaryCtxRetain(device))
    sp.check(cu.cuCtxSetCurrent(context))
    arch = "sm_120a"
    for name in sys.argv[1:] or list(FORMS):
        head, k, block, packed, stype = FORMS[name]
        bid_tid = ((0, 0), (0, 0))
        if len(sys.argv) > 2 and False:
            pass
        cubin = bytes(Program(sp.ptx_text(arch, head, *bid_tid), "ptx", ProgramOptions(arch=arch)).compile("cubin").code)
        module = sp.check(cu.cuModuleLoadData(cubin))
        function = sp.check(cu.cuModuleGetFunction(module, b"probe"))
        a_one, b_one = one_code(name, packed)
        unit = 127 if stype == "ue8m0" else 0x38  # scale 1.0
        big = 130 if stype == "ue8m0" else 0x48  # 2^3 = 8.0 in both encodings (ue4m3 0x48: exponent 9, 2^(9-7) = 4? checked below)
        factor = sp.scale_value(stype, big) / sp.scale_value(stype, unit)
        base = np.zeros((32, 8), np.uint32)
        for lane in range(32):
            for r in range(4):
                base[lane, r] = int.from_bytes(bytes([a_one] * 4), "little")
            for r in range(2):
                base[lane, 4 + r] = int.from_bytes(bytes([b_one] * 4), "little")
            base[lane, 6] = int.from_bytes(bytes([unit] * 4), "little")
            base[lane, 7] = int.from_bytes(bytes([unit] * 4), "little")
        want = run(function, base)
        print(f"{name}: baseline D = {want[0, 0]} (every entry {np.unique(want)}), a scale factor of {factor}")
        blocks = k // block
        for operand, column in (("A", 6), ("B", 7)):
            for byte in range(4):
                found = {}
                for lane in range(32):
                    regs = base.copy()
                    value = [unit] * 4
                    value[byte] = big
                    regs[lane, column] = int.from_bytes(bytes(value), "little")
                    got = run(function, regs)
                    changed = np.argwhere(~np.isclose(got, want))
                    if len(changed):
                        axis = 0 if operand == "A" else 1
                        row, col = changed[0]
                        found[lane] = (sorted(set(int(x) for x in changed[:, axis])), float(got[row, col] - want[row, col]))
                if found:
                    summary = "; ".join(f"lane {lane}: {rows} (+{delta:g})" for lane, (rows, delta) in found.items())
                    print(f"  {operand} byte {byte}: {summary}")
                else:
                    print(f"  {operand} byte {byte}: no lane changes the output")
        # the block each byte scales: the share of k it moves
        print(f"  ({blocks} blocks of {block} along k)")


if __name__ == "__main__":
    main()
