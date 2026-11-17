"""The `match` forms a kernel admits, and the Python forms it refuses by name

A runtime `match` admits literals, `|`, `as` bindings with guards, a bare capture name and `_`; a `None` arm on a
runtime value is refused. A `match` on a capture-time value follows Python: `match 1` with `case True` or `case None`
does not match, so the wildcard arm runs. A register sequence (`match (1, 2)`), a dict pattern and a string pattern are
refused at capture, each with its own message. The same holds for the vocabulary a kernel does not take: a `break`
in a loop over a generator, a returned array, a module variable and a view of a tensor passed as an argument. A
`continue` in a loop over a generator is admitted, and each refusal below is checked by its message.

Milestone: 1
Topics: match forms, capture-time match, refused patterns, generators, module variables, returned values
Needs: 140_language_match_break_and_guards_in_kernels
"""

import logging
from functools import partial

import numpy as np

import krn
from krn import host, items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("146_language_match_forms_and_refused_vocabulary")
GLOBAL_SCALE = [2.0]


@kernel
def runtime_arms(x: T.vu32, out: T.vu32) -> None:
    """`as` binds the value and a guard narrows the arm; a bare name catches what the arms before it did not."""
    for i in items(out.shape[0]):
        match x[i]:
            case k if k > 2:
                out[i] = 5
            case v:
                out[i] = v


@kernel
def capture_time_arms(out: T.vu32) -> None:
    """A capture-time subject matches as Python does: 1 is not True and not None, so the wildcard arms run."""
    for i in items(out.shape[0]):
        match 1:
            case True:
                out[i] = 1
            case _:
                out[i] = 2
        match 1:
            case None:
                out[i] = out[i] + 10
            case _:
                out[i] = out[i] + 20


@kernel
def runtime_none(x: T.vu32, out: T.vu32) -> None:
    for i in items(out.shape[0]):
        match x[i]:
            case None:
                out[i] = 1
            case _:
                out[i] = 2


@kernel
def tuple_subject(out: T.vu32) -> None:
    for i in items(out.shape[0]):
        match (1, 2):
            case (a, b):
                out[i] = a + b


@kernel
def dict_pattern(out: T.vu32) -> None:
    for i in items(out.shape[0]):
        match 1:
            case {"a": v}:
                out[i] = v


@kernel
def string_pattern(out: T.vu32) -> None:
    for i in items(out.shape[0]):
        match 1:
            case "a":
                out[i] = 1


def gen_values(x: T.vf32, n: T.u32):
    for j in range(n):
        yield x[j]


@kernel
def generator_continue(x: T.vf32, out: T.vu32) -> None:
    """A `continue` in a loop over a generator is admitted: the skipped values are not counted."""
    for i in items(out.shape[0]):
        out[i] = 0
        for v in gen_values(x, T.u32(x.shape[0])):
            if v < 0.0:
                continue
            out[i] = out[i] + 1


@kernel
def generator_break(x: T.vf32, out: T.vu32) -> None:
    for i in items(out.shape[0]):
        out[i] = 0
        for v in gen_values(x, T.u32(x.shape[0])):
            if v < 0.0:
                break
            out[i] = out[i] + 1


@kernel
def returns_array(x: T.vf32) -> T.vf32:
    return x


@kernel
def reads_module_variable(out: T.vf32) -> None:
    for i in items(out.shape[0]):
        out[i] = GLOBAL_SCALE[0]


@kernel
def takes_view(x: T.vf32, out: T.vf32) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i]


def launch_view(device: host.Device, values: np.ndarray) -> None:
    """Passes a view of a tensor to a kernel: the slice itself is refused on the host."""
    takes_view[device](krn.tensor(values, device=device)[1:], krn.zeros(3, dtype=T.f32, device=device))


def refused(launch: partial, error_class: type[BaseException], fragment: str) -> None:
    """Runs one launch that must be refused, and checks the refusal names its construct."""
    try:
        launch()
    except error_class as error:
        assert fragment in str(error), str(error)
        log.info("refused, as its message says: %s", fragment)
    else:
        raise AssertionError(f"the construct was admitted, but it must be refused: {fragment}")


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"

        x = np.array([1, 3, 2], np.uint32)
        out = krn.zeros(3, dtype=T.u32, device=device)
        runtime_arms[device](krn.tensor(x, device=device), out)
        np.testing.assert_array_equal(out.numpy(), np.array([1, 5, 2], np.uint32))
        log.info("%s runtime match: %s", level, out.numpy().tolist())

        out = krn.zeros(2, dtype=T.u32, device=device)
        capture_time_arms[device](out)
        np.testing.assert_array_equal(out.numpy(), np.array([22, 22], np.uint32))
        log.info("%s capture-time match: True and None do not match 1, so the wildcard arms ran", level)

        refused(
            partial(runtime_none[device], krn.tensor(x, device=device), krn.zeros(3, dtype=T.u32, device=device)),
            CaptureError,
            "unsupported pattern `None` in a runtime match",
        )
        refused(
            partial(tuple_subject[device], krn.zeros(3, dtype=T.u32, device=device)),
            CaptureError,
            "`(1, 2)` is a register sequence: unpack it with `a, b = ...` and match the parts",
        )
        refused(
            partial(dict_pattern[device], krn.zeros(3, dtype=T.u32, device=device)),
            CaptureError,
            "unsupported pattern `{'a': v}` in a capture-time match; supported: literal, dtype, `None`/`True`/`False`, "
            "`|`, `as`, `_`, and target classes without arguments",
        )
        refused(
            partial(string_pattern[device], krn.zeros(3, dtype=T.u32, device=device)),
            CaptureError,
            "a string pattern is not supported in a capture-time match",
        )

        values = np.array([1, -1, 2, 3], np.float32)
        counts = krn.zeros(1, dtype=T.u32, device=device)
        generator_continue[device](krn.tensor(values, device=device), counts)
        np.testing.assert_array_equal(counts.numpy(), np.array([3], np.uint32))
        log.info("%s continue over a generator counted the 3 kept values", level)

        refused(
            partial(
                generator_break[device], krn.tensor(values, device=device), krn.zeros(1, dtype=T.u32, device=device)
            ),
            CaptureError,
            "`break` is not supported in a loop over a generator (its body is expanded at each `yield`); "
            "loop with `range` and index the data",
        )
        refused(
            partial(returns_array[device], krn.tensor(values, device=device)),
            CaptureError,
            "a kernel cannot return a value yet: write the result to an output parameter",
        )
        refused(
            partial(reads_module_variable[device], krn.zeros(2, dtype=T.f32, device=device)),
            CaptureError,
            "module variable `GLOBAL_SCALE` is not visible in a kernel",
        )
        refused(
            partial(launch_view, device, values),
            NotImplementedError,
            "Tensor.__getitem__ is lowered by the kernel compiler",
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
