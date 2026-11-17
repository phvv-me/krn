"""
`full` is a kernel construct: called on the host it refuses by name and explains the host spelling, instead of computing

`full(T.f32, 2.0, n)` makes a register tile or a returned array, and it exists only while capture runs a kernel body.
Called on the host it raises a TypeError that names `full` and says what the host spelling is, so the misuse is
explained rather than silently computed. The example asserts that refusal's text, since it names the API. Inside a
kernel the same name captures, which examples 655 and 720 already show, so it is not repeated here.

Milestone: 3
Topics: kernel constructs, host calls, honest refusals
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging
from collections.abc import Callable

import krn
from krn import full
from krn import types as T

log = logging.getLogger("307_diagnostics_refuse_a_placeholder_on_the_host")


def refused(level: str, fragment: str, launch: Callable[[], object]) -> None:
    """The host call must raise TypeError whose message holds `fragment`."""
    try:
        launch()
    except TypeError as error:
        assert fragment in str(error), str(error)
        log.info("%s full(...) on the host is refused: %s", level, fragment)
    else:
        raise AssertionError("expected TypeError for full on the host")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    refused(level, "`full(dtype, value, *extent)` makes a register tile", lambda: full(T.f32, 1.0, 2, 2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
