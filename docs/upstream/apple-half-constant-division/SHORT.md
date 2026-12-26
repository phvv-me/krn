Title: Dividing a half by a constant is not correctly rounded on the Apple GPU

Area: Developer Technologies & SDKs > Metal

In a compute kernel, `x / 1.5h` returns the neighbor of the correctly rounded quotient for a third of the normal
values, in the safe math mode and through `precise::divide` too. Dividing by the same value read from a buffer is
right for every `x`. It looks as if the division by a constant becomes a product with the rounded reciprocal.

The Metal Shading Language Specification, version 4.1, gives `x / y` as "Correctly rounded" for half in table 8.3.

Steps (1 attached file):

    swift main.swift

Seen, the same on every run:

    by_constant wrong 20178 of 60416 1.001 / 1.5 = 0.667, exact 0.6675
    by_precise wrong 20178 of 60416 1.001 / 1.5 = 0.667, exact 0.6675
    by_value wrong 0 of 60416

Expected: `wrong 0 of 60416` on the 3 lines.

Apple M4 Pro, macOS 27.2.1 (26B131). The same counts on an Apple M5 Ultra, macOS 27.3.1.
