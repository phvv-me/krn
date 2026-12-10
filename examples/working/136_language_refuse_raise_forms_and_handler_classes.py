"""Raise forms and handler classes that a kernel refuses at capture, each named by the message that says why

A kernel raises classes it names by their plain name, with arguments it can read on the device. A raise of an attribute
(`errors.CaptureError`), of a value that is not a class, of an instance held in a variable, of a call with keywords or
star arguments, of a Vector, of `KeyboardInterrupt`, and a bare `raise` outside any handler are each refused before
anything runs. A handler that names a host class such as `OSError`, or a kernel-local class that is not device safe, is
refused the same way. The refusals name the form, and the example checks each message.

Milestone: 1
Topics: raise forms, payload rule, host classes in handlers, device-safe classes, refusal messages
Needs: 166_language_refused_handlers_and_barriers
"""

import logging

import numpy as np

import krn
import krn.errors as errors
from krn import items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("136_language_refuse_raise_forms_and_handler_classes")


class Mine(ValueError):
    """A kernel-local class with a property, which the device cannot construct, so a handler on it is refused."""

    @property
    def code(self) -> int:
        return 1


@kernel
def attribute_raise(x, out) -> None:
    for _ in items(out):
        raise errors.CaptureError("bad")


@kernel
def value_raise(x, out) -> None:
    for _ in items(out):
        message = "boom"
        raise message


@kernel
def instance_raise(x, out) -> None:
    for _ in items(out):
        error = ValueError("x")
        raise error


@kernel
def keyword_raise(x, out) -> None:
    for _ in items(out):
        raise ValueError("x", code=1)


@kernel
def vector_payload(x, out) -> None:
    for i in items(out):
        if x[i] < 0.0:
            raise ValueError(x)


@kernel
def keyboard_raise(x, out) -> None:
    for _ in items(out):
        raise KeyboardInterrupt()


@kernel
def bare_raise_outside_handler(x, out) -> None:
    for _ in items(out):
        raise


@kernel
def host_handler(x, out) -> None:
    for i in items(out):
        try:
            out[i] = 1.0
        except OSError:
            out[i] = -1.0


@kernel
def local_class_handler(x, out) -> None:
    for i in items(out):
        try:
            out[i] = 1.0
        except Mine:
            out[i] = -1.0


def refused(name: str, fragment: str, launch) -> None:
    """The launch must raise a CaptureError whose message holds `fragment`; capture runs before any device write."""
    try:
        launch()
    except CaptureError as error:
        message = str(error).splitlines()[0]
        assert fragment in str(error), str(error)
        log.info("%s is refused: %s", name, message)
    else:
        raise AssertionError(f"expected a CaptureError for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = krn.tensor(np.array([1, -1], np.float32))
        out = krn.zeros(2, dtype=T.f32)
        cases = [
            ("errors.CaptureError", "import the class by name", attribute_raise),
            ("a string held in a variable", "unsupported literal 'boom'", value_raise),
            ("an instance built in a variable", "unsupported call", instance_raise),
            ("keywords in raise", "a raise passes positional arguments only", keyword_raise),
            ("a Vector payload", "cannot be a raise argument", vector_payload),
            ("KeyboardInterrupt", "KeyboardInterrupt", keyboard_raise),
            ("bare raise outside a handler", "no active exception", bare_raise_outside_handler),
            ("OSError handler", "host resources", host_handler),
            ("device-unsafe Mine handler", "Mine.code is a property", local_class_handler),
        ]
        for name, fragment, kern in cases:
            refused(f"{level} {name}", fragment, lambda kern=kern: kern(x, out))
        assert not out.numpy().any(), out.numpy()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
