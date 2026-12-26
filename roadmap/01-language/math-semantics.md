# [~] Math and library semantics {#math-semantics .decision}

Update this file and the docstring together under CONTRIBUTING rule 7. [SYRK](../../docs/syrk.md) checks the original inputs against a compensated device reference. Integer MX products require explicit selection.

## Decided

1. **Names follow Python and NumPy.** A krn function with a Python or NumPy name has that function's semantics, except for floating-point errors, which follow IEEE (rule 12) as NumPy's ufuncs do (NaN and inf, not Python's `math` exceptions). A different vendor or C semantics gets its own name, never a flag:
   - `round` rounds half to even, and `round_away` rounds half away from zero;
   - `max` and `min` propagate NaN, and an `fmax` or `fmin` that returns the number, if one is ever added, is a separate function;
   - `checked_*` and `saturating_*` keep Rust's names for integers;
   - a flag is the number 0 or 1 in arithmetic, so `True + True` is 2 in i32 and a sum of flags counts (owner, 2026-12-24).
2. **One spelling per behavior, no switches.** Correct behavior is the only path (CONTRIBUTING rule 6). A second behavior is a second function, not a keyword or a mode.

## Implementation

- IEEE docstrings (rule 12): #math-ieee-docstrings.
- Cheaper explicit checks: #checked-cost.
