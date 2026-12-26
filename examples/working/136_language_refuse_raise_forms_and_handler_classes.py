"""Raise forms and handler classes that a kernel refuses at capture, each named by the message that says why

A kernel raises classes it names by their plain name, with arguments it can read on the device. A raise of an attribute
(`errors.CaptureError`), of a value that is not a class, of an instance held in a variable, of a call with keywords or
star arguments, of a Vector, of `KeyboardInterrupt`, and a bare `raise` outside any handler are each refused before
anything runs. A handler that names a host class such as `OSError`, or a kernel-local class that is not device safe, is
refused the same way. The refusals name the form, and the example checks each message. A type checker refuses three of
the raises as well, so the example holds those kernels as text (`krn.debug.from_text`).

Milestone: 1
Topics: raise forms, payload rule, host classes in handlers, device-safe classes, refusal messages
Needs: 166_language_refused_handlers_and_barriers
"""

import logging

import numpy as np

import krn
from krn import debug, items, kernel, testing
from krn import types as T
from krn.errors import CaptureError

REFUSED = debug.from_text(
    """
    import krn.errors as errors
    from krn import items, kernel
    from krn import types as T


    @kernel
    def attribute_raise(x: T.vf32, out: T.vf32) -> None:
        for _ in items(out):
            raise errors.CaptureError("bad")


    @kernel
    def value_raise(x: T.vf32, out: T.vf32) -> None:
        for _ in items(out):
            message = "boom"
            raise message


    @kernel
    def keyword_raise(x: T.vf32, out: T.vf32) -> None:
        for _ in items(out):
            raise ValueError("x", code=1)
    """,
    "refused_raise_forms",
)

log = logging.getLogger("136_language_refuse_raise_forms_and_handler_classes")


class Mine(ValueError):
    """A kernel-local class with a property, which the device cannot construct, so a handler on it is refused."""

    @property
    def code(self) -> int:
        return 1


@kernel
def instance_raise(x: T.vf32, out: T.vf32) -> None:
    for _ in items(out):
        error = ValueError("x")
        raise error


@kernel
def vector_payload(x: T.vf32, out: T.vf32) -> None:
    for i in items(out):
        if x[i] < 0.0:
            raise ValueError(x)


@kernel
def keyboard_raise(x: T.vf32, out: T.vf32) -> None:
    for _ in items(out):
        raise KeyboardInterrupt()


@kernel
def bare_raise_outside_handler(x: T.vf32, out: T.vf32) -> None:
    for _ in items(out):
        raise


@kernel
def host_handler(x: T.vf32, out: T.vf32) -> None:
    for i in items(out):
        try:
            out[i] = 1.0
        except OSError:
            out[i] = -1.0


@kernel
def local_class_handler(x: T.vf32, out: T.vf32) -> None:
    for i in items(out):
        try:
            out[i] = 1.0
        except Mine:
            out[i] = -1.0


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        x = krn.tensor(np.array([1, -1], np.float32))
        out = krn.zeros(2, dtype=T.f32)
        cases = [
            ("import the class by name", REFUSED.attribute_raise),
            ("unsupported literal 'boom'", REFUSED.value_raise),
            ("unsupported call", instance_raise),
            ("a raise passes positional arguments only", REFUSED.keyword_raise),
            ("cannot be a raise argument", vector_payload),
            ("KeyboardInterrupt", keyboard_raise),
            ("no active exception", bare_raise_outside_handler),
            ("host resources", host_handler),
            ("Mine.code is a property", local_class_handler),
        ]
        for fragment, kern in cases:
            with testing.refuses(CaptureError, fragment):
                kern(x, out)
        assert not out.numpy().any(), out.numpy()


if __name__ == "__main__":
    main()
