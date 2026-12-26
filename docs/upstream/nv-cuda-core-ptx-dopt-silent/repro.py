"""device_code_optimize is ignored without a warning when cuda.core's Program compiles PTX, where numba_debug warns."""

import hashlib
import warnings

from cuda.core import Device, Program, ProgramOptions

SOURCE = r"""
extern "C" __global__ void scale(float *x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < 64; ++k) acc += a * x[(i + k) % n];
    if (i < n) x[i] = acc;
}
"""

Device(0).set_current()
arch = f"sm_{Device(0).arch}"
ptx = bytes(Program(SOURCE, "c++", ProgramOptions(arch=arch)).compile("ptx").code).decode()
cases = {
    "default": {},
    "device_code_optimize=False": {"device_code_optimize": False},
    "debug=True": {"debug": True},
    "debug=True, device_code_optimize=True": {"debug": True, "device_code_optimize": True},
    "numba_debug=True": {"numba_debug": True},
}
for name, options in cases.items():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cubin = bytes(Program(ptx, "ptx", ProgramOptions(arch=arch, **options)).compile("cubin").code)
    warned = [str(w.message)[:60] for w in caught if issubclass(w.category, UserWarning)]
    print(f"{name:40} {len(cubin):6} bytes {hashlib.sha256(cubin).hexdigest()[:12]} warnings={warned}")
