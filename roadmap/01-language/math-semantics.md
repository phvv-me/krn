# [~] Math and library semantics {#math-semantics .decision}

The owner asked on 2026-11-09 for one formal decision on how math functions and the library behave, so that styles and patterns never contradict each other. Each question has one rule here. A function that needs an exception names it in its docstring and in this file. CONTRIBUTING rule 7 links here, and a change to a rule edits both.

## Decided

1. **Names follow Python and NumPy.** A krn function with a Python or NumPy name has that function's semantics, except for floating-point errors, which follow IEEE (rule 12) as NumPy's ufuncs do (NaN and inf, not Python's `math` exceptions). A different vendor or C semantics gets its own name, never a flag:
   - `round` rounds half to even, and `round_away` rounds half away from zero;
   - `max` and `min` propagate NaN, and an `fmax` or `fmin` that returns the number, if one is ever added, is a separate function;
   - `wrapping_*`, `checked_*` and `saturating_*` keep Rust's names for integers.
2. **One spelling per behavior, no switches.** Correct behavior is the only path (CONTRIBUTING rule 6). A second behavior is a second function, not a keyword or a mode.

## Implementation

- Integers unchecked (rule 6): the lane after MG24. Capture stops wrapping integer `+ - * neg <<` and integer narrowing in checks. Division keeps its zero check. `checked_*` and `saturating_*` stay explicit, and `wrapping_*` is removed. Tests and examples that expect `OverflowError` from plain operators move to `checked_*`.
- IEEE docstrings (rule 12): #math-ieee-docstrings.
- Cheaper explicit checks: #checked-cost.
