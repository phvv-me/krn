"""Whether where a scan's output lands in device memory changes its time on a GPU.

`scan_whole_rows` and `scan_rows` hold the same loop in PTX, and a cumprod of 10,000 rows of 10,000 float16 took 859
us of device time with the first and 759 with the second on a quarter GH200 (PBS 4427061). The second's call
allocates the chunks' folds, 40 kB, before its output, so the output's address differs. This times the library's row
scan with an allocation of `pad` bytes made and kept before the first output, and logs the addresses of the input and
of an output, their distance and its remainders.

argv: the scan (`product`, `reverse`, `exclusive`), the NumPy element type, rows, length, then the pads in bytes; each
pad runs in the order given, in one process, so a later pad meets the buffers the earlier ones left: run one pad a
process for a clean read. Run from a tree's root with `PYTHONPATH=src:.`."""

import logging
import sys

import numpy as np

import krn
from krn import T
from krn.lib import tensor_scan
from krn.profile import profile_call

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("scan-placement")
PAGE = 1 << 21  # a large page of device memory


def main() -> None:
    scan, element, rows, length, *pads = sys.argv[1:]
    device = next(each for each in krn.devices() if each.kind == "gpu")
    values = np.random.default_rng(7).uniform(0.5, 1.5, (int(rows), int(length))).astype(element)
    x = krn.tensor(values, device=device)
    options = {"product": scan == "product", "reverse": scan == "reverse", "exclusive": scan == "exclusive"}
    kept = []
    for pad in map(int, pads):
        if pad:
            kept.append(krn.empty((pad,), dtype=T.u8, device=device))
        out = tensor_scan.row_scan(x, x.dtype, **options)
        distance = out.pointer - x.pointer
        del out
        profile = profile_call(lambda: tensor_scan.row_scan(x, x.dtype, **options), device=device, label=scan, calls=20)
        log.info(
            "%s %s %s by %s after %d bytes: device %.1f us; input at %#x, output %+d bytes from it, %d past a 2 MiB "
            "page, %d past 64 KiB, %d past 4 KiB",
            scan,
            element,
            rows,
            length,
            pad,
            profile.device_us or 0.0,
            x.pointer,
            distance,
            distance % PAGE,
            distance % 65536,
            distance % 4096,
        )


if __name__ == "__main__":
    main()
