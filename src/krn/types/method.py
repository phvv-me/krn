"""The version of a function that a call picks with `method=`.

A function with versions has up to 3 for a type on a device. `"native"` is the device's own function of that type,
what its vendor's compiler calls. `"precise"` is krn's exact path: a body of krn's where one is kept, else the
native function. `"approx"` is a faster path within 2**-11 of the value. A call that names none (`method=None`)
takes the fastest of them. A call that names one the type does not have on the device is not implemented, and
fails when the kernel is compiled: an integer has no native tanh."""

from typing import Literal

type Method = Literal["native", "precise", "approx"]
