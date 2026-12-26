Title: precise::pow(0.99999994, y) gives infinity for y below -8.49e8 on the Apple GPU

Area: Developer Technologies & SDKs > Metal

For the largest `float` below 1, `precise::pow` returns infinity once `y` is below about -8.49e8, where the exact
power is about 1e22 and fits a `float` easily. The same base with a positive `y` of the same size is right, and so
is every other base next to 1. `precise::powr` does the same, in the safe and in the fast math mode.

The Metal Shading Language Specification, version 4.1, gives `pow` at most 16 ulp with fast math disabled.

Steps (1 attached file):

    swift main.swift

Seen, the same on every run:

    precise::pow(0.99999994, -8.4e+08) = 5.548991e+21, exact 5.5489915e+21
    precise::pow(0.99999994, -8.5e+08) = inf, exact 1.0071026e+22
    precise::pow(0.99999994, -1.2e+09) = inf, exact 1.156546e+31

Expected: about 1.0071e22 and 1.15655e31 on the last 2 lines.

Apple M4 Pro, macOS 27.2.1 (26B131). The same on an Apple M5 Ultra, macOS 27.3.1.
