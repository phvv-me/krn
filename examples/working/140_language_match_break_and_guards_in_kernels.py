"""Control flow in kernels: match on runtime values, types and the target, break with else, guards and a running maximum

A `match` captures only the arm that matches, so `match x.dtype` picks the width of a type at capture, and `match
target` picks the family of the card the kernel runs on. The float64 arm runs only on a target with 64-bit floats;
elsewhere the widths are checked for float16 and float32. A `match` on a runtime integer is a branch on the device, and
the first matching arm runs. `break` leaves a loop early and its `else` runs only when no `break` happened. A
short-circuit guard such as `i + 1 < n and x[i + 1] > 0` reads `x[i + 1]` only inside the view: the example reads a
prefix view of a longer buffer whose next value is a positive sentinel, so a dropped guard would read the sentinel and
fail. The running maximum starts from -inf so the first element always wins.

Milestone: 1
Topics: match, runtime branches, break and for-else, short-circuit guards, running maximum, target match
Needs: 135_language_fold_and_zip_with_python_vocabulary
"""

import logging

import numpy as np

import krn
from krn import Feature, Vector, items, kernel, math, target, targets
from krn import types as T

log = logging.getLogger("140_language_match_break_and_guards_in_kernels")


@kernel
def classify(x: T.vu32, out: T.vu32) -> None:
    """A runtime integer picks its arm: the first matching arm runs, and the wildcard catches the rest."""
    for i in items(out.shape[0]):
        match x[i] % 4:
            case 0 | 1:
                out[i] = 10
            case 2:
                out[i] = 20
            case _:
                out[i] = 30


@kernel
def width[F: T.fp](x: Vector[F], bits: T.vu32) -> None:
    """The width of the element type in bits, from the type alone: only the matching arm is captured."""
    for i in items(bits.shape[0]):
        match x.dtype:
            case T.f16 | T.bf16:
                bits[i] = 16
            case T.f32:
                bits[i] = 32
            case _:
                bits[i] = 64


@kernel
def lanes(out: T.vu32) -> None:
    """The family of the target is a fact of the capture: 2 on NVIDIA, 3 on any other target."""
    for i in items(out.shape[0]):
        match target:
            case targets.NV():
                out[i] = 2
            case _:
                out[i] = 3


@kernel
def first_hit(x: T.vf32, keys: T.vf32, out: T.vu32) -> None:
    """The first even index whose value is the key, found by `break`; the `else` runs only when no index matches."""
    for i in items(out.shape[0]):
        for j in range(x.shape[0]):
            if j % 2 == 1:
                continue
            if x[j] == keys[i]:
                out[i] = T.u32(j)
                break
        else:
            out[i] = T.u32(99)


@kernel
def guarded_next(x: T.vf32, out: T.vf32) -> None:
    """Keep `x[i]` when the next value is positive, else 0. The view is the first `out.shape[0]` values of a longer
    buffer, so the last element's successor lies past the view, and the guard must not read it."""
    n = out.shape[0]
    for i in items(n):
        out[i] = x[i] if i + 1 < n and x[i + 1] > 0.0 else 0.0


@kernel
def running_max(x: T.vf32, out: T.vf32) -> None:
    """A running maximum from -inf, so the first element always wins, in one thread."""
    for _ in items(1):
        m = T.f32(-math.inf)
        for k in range(x.shape[0]):
            m = max(m, x[k])
            out[k] = m


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(61)

    codes = rng.integers(0, 100, 300).astype(np.uint32)
    arms = np.zeros(300, np.uint32)
    classify[device](codes, arms)
    np.testing.assert_array_equal(arms, np.select([codes % 4 <= 1, codes % 4 == 2], [10, 20], 30))
    log.info("%s runtime match on %d codes agrees with numpy", level, codes.size)

    types: list[tuple[str, type[np.floating]]] = [("f16", np.float16), ("f32", np.float32)]
    if device.target.has(Feature.FLOAT64):
        types.append(("f64", np.float64))
    else:
        log.info("%s has no f64, so the f64 arm is not captured and f32 is the widest type checked", level)
    for name, dtype in types:
        sample, bits = np.zeros(1, dtype), np.zeros(300, np.uint32)
        width[device](sample, bits)
        assert bits.tolist() == [sample.itemsize * 8] * 300
        log.info("%s match on the type: %s is %d bits", level, name, bits[0])

    taken = np.zeros(300, np.uint32)
    lanes[device](taken)
    arm = 2 if isinstance(device.target, targets.NV) else 3
    assert taken.tolist() == [arm] * 300, taken.tolist()
    log.info("%s match on the target: the %s target took arm %d", level, device.target.vendor, arm)

    hits = rng.integers(0, 6, 24).astype(np.float32)
    keys = rng.integers(0, 12, 300).astype(np.float32)
    found = np.zeros(300, np.uint32)
    first_hit[device](hits, keys, found)
    want = [next((j for j in range(0, 24, 2) if hits[j] == key), 99) for key in keys]
    np.testing.assert_array_equal(found, np.array(want, np.uint32))
    log.info("%s break and for-else: first even hits for 300 keys agree with numpy", level)

    buffer = np.append(rng.standard_normal(300), 5.0).astype(np.float32)  # the 301st value is a positive sentinel
    short = buffer[:300]
    kept = np.zeros(300, np.float32)
    guarded_next[device](buffer, kept)
    np.testing.assert_array_equal(kept, np.where(np.append(short[1:], 0.0) > 0.0, short, 0.0))
    log.info("%s short-circuit guard agrees with numpy on a 300-value view of a 301-value buffer", level)

    running = np.zeros(300, np.float32)
    running_max[device](short, running)
    np.testing.assert_array_equal(running, np.maximum.accumulate(short))
    log.info("%s running max from -inf agrees with numpy.maximum.accumulate", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
