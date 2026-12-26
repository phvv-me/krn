# fbtriton 3.7.4: a transposed buffer passed to a function aborts the compiler

`tlx.local_trans` of a shared-memory buffer of 128 rows and 32 or 16 columns compiles where it is made, and kills the
process as soon as another jitted function takes the result:

> error: block shape along the contiguous dimension 0 is too small for the swizzle byte size 128 in an
> NVMMASharedLayout, got 32 but expected at least 64

then an assertion of `StorageUniquerSupport.h:180`, so no exception reaches Python. With 64 columns both forms work.

Run on a Jetson AGX Thor (`sm_110a`), 2026-12-24, twice each:

| Columns | `repro.py direct` | `repro.py called` |
|---|---|---|
| 64 | right | right |
| 32 | right | aborted |
| 16 | right | aborted |

The leaderboard's attention passed such a buffer to a helper and died for heads of 32 values. It now makes and uses the
transposed keys in one function, and those heads are right within 0.3 spacings of the type. Heads of 16 values are
refused, since TLX's product wants 32 columns or more.
