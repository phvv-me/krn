# [~] Math and library semantics {#math-semantics .decision}

The owner asked on 2026-11-09 for one formal decision on how math functions and the library behave, so that styles and patterns never contradict each other. Each question has one rule here. A function that needs an exception names it in its docstring and in this file. CONTRIBUTING rule 7 links here, and a change to a rule edits both.

## Decided

1. **Names follow Python and NumPy.** A krn function with a Python or NumPy name has that function's semantics, except for floating-point errors, which follow IEEE (rule 12) as NumPy's ufuncs do (NaN and inf, not Python's `math` exceptions). A different vendor or C semantics gets its own name, never a flag:
   - `round` rounds half to even, and `round_away` rounds half away from zero;
   - `max` and `min` propagate NaN, and an `fmax` or `fmin` that returns the number, if one is ever added, is a separate function;
   - `wrapping_*`, `checked_*` and `saturating_*` keep Rust's names for integers.
2. **One spelling per behavior, no switches.** Correct behavior is the only path (CONTRIBUTING rule 6). A second behavior is a second function, not a keyword or a mode.
3. **Result types.** An elementwise function returns its operand's dtype, and so does a reduction (`Tile[f16].sum()` is `Tile[f16]`). Accumulators are independent of the result:
   - the default is f32 for floats of 32 bits or fewer, f64 for f64 and the operand type for integers;
   - `Acc=` changes only the accumulator and `D=` only the result, both through checked conversions;
   - nothing widens implicitly; Python literals adopt the other operand's dtype under range checks.
4. **Precision.** A precise form meets its stated ULP bound on every target, measured exhaustively over float32:
   - a target's native function is used when its measured error is within the bound; otherwise a composite from published algorithms (fdlibm, musl, CORE-MATH, libdevice) replaces it;
   - Metal's tan at 5 ULP on huge arguments is the one accepted excess (owner, 2026-11-09);
   - the stated accuracy is the measured worst case from the precision benchmark (#math-precision-metric), with the vendor's figure beside it, never the vendor figure alone.
5. **Fast forms.** `krn.fast` holds a function only where a target has a hardware approximation. Elsewhere the fast name resolves to the precise form or is refused by name. Its docstring states the bound per target, measured as in rule 4.
6. **Integers wrap, as ISO two's complement and the hardware do** (owner, 2026-11-09: "we should keep int unchecked because this kind of slowdown is unnaceptable. If we can make this cheaper, then do it", after checked tile `a + b` measured 2.1×). This supersedes the checked default of 2026-11-08.
   - `+`, `-`, `*`, unary `-` and `<<` wrap modulo 2^n. Integer narrowing (`.to(T.u8)` from i32) keeps the low bits, as ISO does for unsigned types and the hardware does for both signednesses.
   - Shifts take NVIDIA's behavior (rule 11): a shift of the bit width or more gives 0 for `<<` and for unsigned `>>`, and the sign fill for signed `>>`.
   - `//` and `%` keep Python's floor semantics: the operators are Python's floor division by name (rule 1), and the floor costs a couple of instructions on top of a division that already costs about twenty.
   - Integer sum and prod reductions wrap, as their element arithmetic does.
   - Shifts by a compile-time constant below the width emit the plain instruction; only a runtime count pays the select.
   - Signed `MIN // -1` and `MIN % -1` raise `OverflowError` (rule 13: LLVM's sdiv overflow is poison, so the hardware result is undefined).
   - Division or modulo by zero still raises `ZeroDivisionError` (rule 13). The hardware results differ (NVIDIA returns all ones; Metal leaves it undefined), and the check is small next to the division.
   - The explicit forms are `checked_*` (raise `OverflowError`) and `saturating_*` (clamp). #checked-cost makes them as cheap as possible. `wrapping_*` goes, since the plain operators wrap.
   - Python literals are still range-checked at capture, which costs nothing at run time.
7. **Masked lanes.** A lane never evaluates an operation it does not take. `math.where(c, a, b)` evaluates each arm only on its own lanes, exactly like `a if c else b` (lane MG22).
8. **Subnormals.** Whether float32 subnormals flush is a target fact (Apple flushes, NVIDIA keeps them). A flushing target raises a `PrecisionWarning` that names the operation. Tests and benchmarks read the fact, never a vendor name.
9. **Refusals.** An operation a target cannot run is refused at capture. The error names the operation, the target, why, and what to use instead. f64 on the Apple GPU is refused.
10. **Docstrings.** Every math function states: its domain; its tie rule where rounding is involved; its NaN and infinity behavior; its accuracy per target (rule 4); and which function has the other behavior (rule 1).
11. **Performance first: the device's own behavior, and IEEE 754 and ISO wherever possible** (owner, 2026-11-09: "lets ensure we follow IEEE or ISO as much as possible, most of the time"). The owner, 2026-11-09: "our general vision is to apply the device own behavior unless it deeply breaks our rules or creates some deeper issue. We want to provide consistent behavior across vendors, with nvidia behavior preferred in general, but of course this cannot be done if it loses performance that much." So:
    - where vendors differ, krn takes NVIDIA's behavior, and matches it on the other vendors only when that costs little;
    - a guarantee that costs measurable throughput on the common path is not a default.
12. **Floating point is IEEE.** Float arithmetic and transcendentals return IEEE results: inf on overflow, NaN on an invalid operation, and inf or NaN for `x / 0.0`.
    - No NaN or overflow checks run by default. A raise-on-NaN check measured 2 to 7% on memory-bound kernels (lane R5), which rule 11 rejects.
    - This supersedes the floating-point part of `#math-domain-policy` (basic-math.md) and the interim CONTRIBUTING 7 line.
    - The tools are explicit: `math.isnan`, `math.isinf`, `math.isfinite` and `math.replace_nan` (nan_to_num).
    - NaN hunting belongs to the debugger and sanitizer work (#kernel-log, #metal-sanitizer; a `breakpoint()` implies debug), never to a switch.
13. **Where IEEE stays checked.** A check survives only where the hardware result is undefined or differs across vendors, and only off the hot path:
    - converting a NaN or out-of-range float to an integer raises (`ValueError`, `OverflowError`), since NVIDIA saturates and Metal leaves it undefined;
    - the existing per-row checks stay: softmax of a non-finite row, and mean over an empty axis (one check per row).
    - Host-side launch checks cost no device time, so they stay: argument extents that must agree (#api-shapes, lane E5).
    - Device index bounds are not checked by default: a check on every access sits on the hot path (rule 11). Out-of-bounds accesses are found with the sanitizer (compute-sanitizer on NVIDIA, Metal shader validation on Apple), so examples 405 and 445 demonstrate that path instead of a default refusal (manager, 2026-11-09).
14. **NaN in max and min.** `math.max` and `math.min` propagate NaN, as NumPy's `maximum` does. On NVIDIA this costs nothing, since sm_80+ has a native NaN-propagating `max.NaN.f32`; on Apple it costs one select. Float atomic max and min follow NVIDIA's `atom.max.f32` on every target, which drops a NaN contribution: a NaN-keeping atomic needs a compare-and-swap loop that costs throughput under contention (rule 11; card round C4).

## Implementation

- Integers unchecked (rule 6): the lane after MG24. Capture stops wrapping integer `+ - * neg <<` and integer narrowing in checks. Division keeps its zero check. `checked_*` and `saturating_*` stay explicit, and `wrapping_*` is removed. Tests and examples that expect `OverflowError` from plain operators move to `checked_*`.
- IEEE docstrings (rule 12): #math-ieee-docstrings.
- Cheaper explicit checks: #checked-cost.
