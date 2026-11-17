# Scientific surface ledger

Milestone 1, task `#scientific-surface-ledger` (roadmap/01-language/basic-math.md). The ledger classifies the NumPy,
SciPy and torch arithmetic that krn may admit, and records the domain, shape, dtype, acc, error, oracle and target
requirement of each operation before admission. Admission is a separate act: no operation here is admitted by being
listed. A row is admitted only when its named feature passes its own check.

## Sources and what was verified

- NumPy 2.5.4 (the floor `numpy>=2.5.4` in pyproject.toml) is installed in the krn environment. Its 106 ufunc names were
  read from the installed package, and each name appears below in backticks or in the out-of-scope table. The routine
  names in the routine tables were checked against the installed package the same way.
- SciPy and torch are not installed in the krn environment. Their names come from the reference index
  (`scipy.integrate`, `scipy.special`, `torch` in roadmap/references.md, refs 222, 236, 237). They are unverified
  against an installed version and must be checked before admission.
- Python `math` edge cases and NumPy edge cases were run in the krn environment (Python 3.14): they fix the divergence
  table at the end.
- Oracles named as mpmath are not dependencies yet (pyproject.toml has no mpmath). Admission of any row that needs one
  goes through `#math-oracles`.

## Common rules

These rules apply to every row of the class in which they are stated. A row overrides a rule only in its own Domain or
Error cell.

- Scalar elementwise: shape follows broadcasting within the admitted rank. dtype is the admitted real float set (f16,
  bf16, f32, and f64 only where the target has it; Metal refuses f64 with `TargetError`). acc equals the result dtype,
  since no wider intermediate is used without an explicit policy. Complex and integer transcendental rows wait for
  `#complex-arithmetic` and an explicit integer policy. Target: every target that admits the dtype; the vendor math
  library bound is recorded per target in the receipt.
- Reduction: shape takes an explicit axis set and `keepdims`. dtype is the element type for integer `sum` and `prod`
  and the float tile type otherwise. acc defaults to f32 for float operands of at most 32 bits and f64 operands need an
  explicit `acc=` (`#acc-defaults`). Integer `sum` and `prod` keep the element type and wrap. `mean`,
  `var`, `std` and `norm` need a float tile. Target: every target that admits the dtype, and the reduction order is part
  of the contract (`#reduce-canonical`).
- Sampled integration: shape takes one declared axis, with x of the same length along it. dtype is the float tile type
  of y and x. acc defaults to f32 for inputs of at most 32 bits (`#acc-defaults`). Target: every target that admits the
  dtype.
- Adaptive algorithm: shape is a fixed problem size with an explicit evaluation budget. dtype and target follow the
  sampled-integration rule. acc is named in the row. Nonconvergence is a returned status, never a silently returned
  estimate.
- Solver: shape is a fixed matrix size with explicit rows, columns and batch. dtype is the matrix element type, and
  target is every target that admits it. acc is named by the factorization's accumulator (`#acc-family-contract`).
  Nonconvergence and rank deficiency are reported statuses (Proposed), as nonconvergence is for adaptive rows. The
  oracle is a residual against an independent factorization, never the device's own output.
- Error: the first invalid executed operation in a lane fails it, under `krn.errors` (src/krn/errors.py, the math
  domain contract). `OverflowError` for finite range overflow, `ZeroDivisionError` for division by zero, `ValueError`
  for an argument outside the real domain, and `FloatingPointError` (Proposed) for any other NaN-producing operation or
  NaN operand.
- Pole rule (Proposed): a point where a real function has a pole is an argument outside its domain, so it raises
  `ValueError` (as `math.atanh(1)` does) and not `ZeroDivisionError`. The non-finite value that NumPy and SciPy return
  is a divergence, recorded below.
- Oracle: closed forms or exact rationals where they exist; mpmath at high precision for transcendental and special
  rows; a residual and a backward error for solvers. A kernel is never its own oracle.
- Admission: `planned #<id>` names the feature that admits the row. `research #<id>` means the feature is a study and
  admits nothing until its decision. `no task` means no roadmap task admits the row yet. `refused` names the reason.
  `out of scope` names the owner of the row.

## Scalar elementwise

### Arithmetic

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `add`, `subtract` | numpy ufunc | any finite or infinite operands | `OverflowError` on finite overflow; `FloatingPointError` for `inf + -inf` and `inf - inf` | exact rational | planned #math-surface |
| `multiply` | numpy ufunc | any operands | `OverflowError`; `FloatingPointError` for `0 * inf` | exact rational | planned #math-surface |
| `divide`, `true_divide` | numpy ufunc | divisor not zero | `ZeroDivisionError` for a zero divisor, including `0 / 0`; `FloatingPointError` for `inf / inf` | exact rational | planned #math-surface |
| `floor_divide` | numpy ufunc | integer or float, divisor not zero | `ZeroDivisionError`; `OverflowError` for minimum-signed `/ -1` | exact integer | planned #math-surface |
| `remainder`, `mod` | numpy ufunc | divisor not zero; sign follows the divisor | `ZeroDivisionError` | exact integer or rational | planned #math-surface |
| `fmod` | numpy ufunc | divisor not zero; sign follows the dividend | `ZeroDivisionError` | exact rational | planned #math-surface |
| `divmod` | numpy ufunc | two outputs, divisor not zero | `ZeroDivisionError` | exact integer | planned #math-surface |
| `float_power` | numpy ufunc | computes in f64 by definition | refused until an explicit wider policy exists (`#checked-widening`) | mpmath | planned #checked-widening |
| `power`, `pow` | numpy ufunc | a negative base needs an integer exponent | `ValueError` for a negative base with a non-integer exponent; `ZeroDivisionError` for zero to a negative power; `OverflowError` | closed form | planned #math-surface |
| `square` | numpy ufunc | any | `OverflowError` | exact rational | planned #math-surface |
| `recip` | numpy ufunc | nonzero | `ZeroDivisionError` at zero | exact rational | planned #math-surface |
| `sqrt` | numpy ufunc | nonnegative; a negative input is complex only under the explicit complex policy | `ValueError` for a negative input | mpmath | planned #math-surface |
| `cbrt` | numpy ufunc | any real | none beyond overflow | mpmath | planned #math-surface |
| `positive`, `negative`, `absolute`, `abs`, `fabs`, `conjugate`, `conj` | numpy ufunc | real; complex only with `#complex-arithmetic` | none; a NaN operand is `FloatingPointError` | exact | planned #math-surface |
| `sign`, `heaviside` | numpy ufunc | any real | `FloatingPointError` for a NaN operand | exact | planned #math-surface |
| `copysign` | numpy ufunc | any real | none; a NaN operand is `FloatingPointError` | exact | planned #math-surface |
| `nextafter`, `spacing` | numpy ufunc | finite argument | `ValueError` for an infinite argument of `spacing` | exact bit comparison | planned #math-surface |
| `ldexp` | numpy ufunc | any finite mantissa | `OverflowError` on finite overflow | exact | planned #math-surface |
| `frexp`, `modf` | numpy ufunc | finite argument | `ValueError` for an infinite argument | exact | planned #math-surface |
| `gcd`, `lcm` | numpy ufunc | integer dtype | `OverflowError` for `lcm` beyond the dtype | exact integer | planned #math-surface |

### Exponential, logarithm and hypot

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `exp`, `exp2` | numpy ufunc | any real | `OverflowError` for a finite argument whose result overflows | mpmath | planned #math-surface |
| `expm1` | numpy ufunc | any real | `OverflowError` | mpmath | planned #math-surface |
| `log`, `log2`, `log10` | numpy ufunc | positive; zero is a pole | `ValueError` at zero and below | mpmath | planned #math-surface |
| `log1p` | numpy ufunc | greater than -1 | `ValueError` at and below -1 | mpmath | planned #math-surface |
| `logaddexp`, `logaddexp2` | numpy ufunc | any real | `OverflowError` on overflow of the result | mpmath | planned #math-surface |
| `hypot` | numpy ufunc | any real | `OverflowError` on overflow of the result | mpmath | planned #math-surface |

### Trigonometric and hyperbolic

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `sin`, `cos`, `tan` | numpy ufunc | finite argument | `ValueError` for an infinite argument (as `math.sin(inf)`) | mpmath | planned #math-surface |
| `arcsin`, `arccos`, `asin`, `acos` | numpy ufunc | in `[-1, 1]` | `ValueError` outside | mpmath | planned #math-surface |
| `arctan`, `atan` | numpy ufunc | any real | none | mpmath | planned #math-surface |
| `arctan2`, `atan2` | numpy ufunc | any real pair, including `(0, 0)` | none; a NaN operand is `FloatingPointError` | mpmath | planned #math-surface |
| `sinh`, `cosh` | numpy ufunc | any real | `OverflowError` for a large finite argument | mpmath | planned #math-surface |
| `tanh` | numpy ufunc | any real | none | mpmath | planned #math-surface |
| `arcsinh`, `asinh` | numpy ufunc | any real | none | mpmath | planned #math-surface |
| `arccosh`, `acosh` | numpy ufunc | at least 1 | `ValueError` below 1 | mpmath | planned #math-surface |
| `arctanh`, `atanh` | numpy ufunc | open interval `(-1, 1)` | `ValueError` at and beyond `+-1` (pole rule) | mpmath | planned #math-surface |
| `degrees`, `radians`, `rad2deg`, `deg2rad` | numpy ufunc | any finite real | `OverflowError` on finite overflow | exact | planned #math-surface |

### Rounding, extrema and predicates

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `rint`, `floor`, `ceil`, `trunc` | numpy ufunc | any real; an infinite operand is valid and maps to itself | `FloatingPointError` for a NaN operand | exact | planned #math-surface |
| `maximum`, `minimum` | numpy ufunc | any real | `FloatingPointError` for a NaN operand | exact | planned #math-surface |
| `fmax`, `fmin` | numpy ufunc | any real | `FloatingPointError` for a NaN operand unless the NaN-ignoring policy is explicit (Proposed) | exact | planned #math-surface |
| `clip` | numpy routine | `lo <= hi` | `ValueError` when `lo > hi` | exact | planned #math-surface |
| `equal`, `not_equal`, `greater`, `greater_equal`, `less`, `less_equal` | numpy ufunc | any; a NaN operand gives false | none; comparisons do not raise on NaN (they return false) | exact | planned #math-surface |
| `isfinite`, `isinf`, `isnan`, `signbit` | numpy ufunc | any, including NaN | none; these are the inspection predicates and are exempt from the NaN-operand rule | exact | planned #math-surface |
| `logical_and`, `logical_or`, `logical_xor`, `logical_not` | numpy ufunc | boolean | none | exact | planned #math-surface |

Note on comparisons: a NaN operand in a comparison returns false here, as in NumPy. The NaN-operand rule of the domain
contract covers arithmetic only; the ordering of a NaN is not an arithmetic result, so a checked comparison that
returns false is not an error. The one exception is `maximum` and `minimum`, which return a value and so raise.

### Special functions (SciPy, scalar)

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `gamma`, `gammaln` | `scipy.special` | not at a non-positive integer (pole) | `ValueError` at a pole (pole rule); `OverflowError` for `gamma` beyond the range | mpmath | planned #special-function-domains |
| `beta`, `betaln` | `scipy.special` | both arguments positive | `ValueError` for a non-positive argument | mpmath | planned #special-function-domains |
| `erf`, `erfc`, `erfcx` | `scipy.special` | any real | `OverflowError` for `erfcx` on overflow | mpmath | planned #special-function-domains |
| `erfinv` | `scipy.special` | open interval `(-1, 1)` | `ValueError` outside, and at `+-1` (pole rule) | mpmath | planned #special-function-domains |
| `i0`, `i1` | `scipy.special` | any real | `OverflowError` for a large argument | mpmath | planned #special-i0 |
| `i0e`, `i1e` | `scipy.special` | any real; scaled, so no overflow for large `abs(x)` | none beyond the scaled range | mpmath | planned #special-i0e |
| `xlogy`, `xlog1py`, `entr` | `scipy.special` | `0 * log(0) = 0` by convention; negative inputs to the log are `ValueError` | `ValueError` for a negative log argument | exact | planned #special-function-domains |
| `expit`, `logit`, `ndtr`, `log_ndtr` | `scipy.special` | `logit` open interval `(0, 1)` | `ValueError` for `logit` outside (pole rule) | mpmath | planned #special-function-domains |

Probability primitives built on these (log-density and log-CDF kernels) are `research #probability-primitives` and admit
nothing yet.

## Torch counterparts

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `torch.special.*` | torch (ref 237) | as the SciPy row of the same name | as the SciPy row | mpmath | planned #special-function-domains |
| `torch.div` with `rounding_mode` | torch (ref 237) | divisor not zero | `ZeroDivisionError` (torch returns inf or nan for floats) | exact | planned #math-surface |
| `torch.linalg.*` | torch (ref 124) | as the solver rows | as the solver rows | residual | planned #la-basic-lu, #la-qr, #la-svd, #la-eigen (see Solver) |

## Reduction

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `sum`, `cumsum` | numpy routine | empty reduction is zero; `cumsum` is per prefix | `OverflowError` for integer overflow; float overflow `OverflowError` | exact rational; compensated sum | planned #reductions, #acc-defaults |
| `prod`, `cumprod` | numpy routine | empty reduction is one | `OverflowError` | exact rational | planned #reductions, #acc-defaults |
| `mean` | numpy routine | nonempty; a float tile | `ZeroDivisionError` for an empty reduction (checked, not NaN) | exact rational | planned #reductions, #acc-defaults |
| `var`, `std` | numpy routine | `n - ddof > 0` | `ZeroDivisionError` when `n - ddof <= 0` (Proposed; NumPy returns nan with a warning) | exact rational | planned #reductions |
| `min`, `max` | numpy routine | nonempty | `ValueError` for an empty reduction (as NumPy and the fold check) | exact | planned #reductions |
| `nansum`, `nanprod`, `nanmean` | numpy routine | NaN operands are skipped by definition | refused without an explicit NaN-skipping policy (Proposed); a NaN operand otherwise is `FloatingPointError` | exact rational | planned #reductions, explicit policy (Proposed) |
| `norm` | `numpy.linalg.norm` | float tile; vector and Frobenius norms | `OverflowError` on overflow of the result; the operand is converted to acc before squaring | exact rational | planned #acc-defaults-capture |
| `logsumexp` | `scipy.special` | float tile; per axis | `OverflowError` on overflow of the result; a NaN operand is `FloatingPointError` | mpmath | planned #acc-defaults-capture |

## Other NumPy routines

These routines are arithmetic or NaN-policy routines that the tables above do not name. Each row follows the common rules
of its class, and the same admission vocabulary applies.

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `around`, `round` | numpy routine | `decimals` must be zero; other values are refused until the scaled result is defined | `OverflowError` when scaling a finite operand overflows | exact | no task (`rint` is planned #math-surface) |
| `fix` | numpy routine | any real; rounds toward zero as `trunc` does | `FloatingPointError` for a NaN operand | exact | planned #math-surface |
| `diff`, `ediff1d` | numpy routine | one declared axis; `order` differences | `OverflowError` on finite overflow | exact | no task |
| `gradient` | numpy routine | uniform or sampled spacing; at least `edge_order + 1` samples along each axis | `ZeroDivisionError` for a zero spacing | exact rational | no task |
| `cumulative_sum`, `cumulative_prod` | numpy routine | the array-API names of `cumsum` and `cumprod` | as `cumsum` and `cumprod` | exact rational | planned #reductions, #acc-defaults |
| `nancumsum`, `nancumprod` | numpy routine | NaN operands are skipped by definition | refused without an explicit NaN-skipping policy (Proposed) | exact rational | planned #reductions, explicit policy (Proposed) |
| `amax`, `amin` | numpy routine | nonempty; synonyms of `max` and `min` | `ValueError` for an empty reduction | exact | planned #reductions |
| `nanmax`, `nanmin` | numpy routine | NaN operands are skipped by definition | refused without an explicit NaN-skipping policy (Proposed) | exact | planned #reductions, explicit policy (Proposed) |
| `ptp` | numpy routine | nonempty | `ValueError` for an empty reduction | exact | planned #reductions |
| `nanvar`, `nanstd` | numpy routine | NaN skipped; the non-NaN count minus `ddof` is positive | `ZeroDivisionError` when that count is not positive (Proposed) | exact rational | planned #reductions, explicit policy (Proposed) |
| `median`, `nanmedian`, `percentile`, `average` | numpy routine | nonempty; the interpolation method is explicit; `average` needs a nonzero weight sum | `ValueError` for an empty reduction; `ZeroDivisionError` for a zero weight sum (Proposed) | exact rational | no task |
| `cov`, `corrcoef` | numpy routine | at least two observations with the count minus `ddof` positive | `ZeroDivisionError` when that count is not positive, and for `corrcoef` a zero variance (Proposed) | exact rational | no task |
| `sinc` | numpy routine | any real; `sinc(0)` is 1 | none | mpmath | no task |
| `angle`, `real`, `imag` | numpy routine | real operands: `real` is the operand, `imag` is zero; complex only with `#complex-arithmetic` | none | exact | planned #complex-arithmetic |
| `unwrap` | numpy routine | one declared axis and a declared period | `ValueError` for a nonpositive period | exact | no task |
| `nan_to_num` | numpy routine | explicit replacement values for NaN and each infinity | refused without the replacement values (Proposed) | exact | no task (the explicit form is `replace_nan` in roadmap/01-language/fluent-chains.md) |
| `interp` | numpy routine | `xp` increasing; points outside `xp` take an explicit endpoint policy | `ValueError` for `xp` that is not increasing | exact | no task |
| `real_if_close` | numpy routine | the result type depends on the values | refused: a value-dependent result type cannot be typed before launch | none | refused (value-dependent result type) |

## Sampled integration

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `trapezoid` | numpy routine | one declared axis; `x` in any order, not sorted; decreasing `x` keeps orientation | `OverflowError` on overflow; `FloatingPointError` for a NaN sample or abscissa | constant and linear integrals exact; mpmath quadrature | planned #integrate-trapezoid |
| `torch.trapezoid` | torch (ref 237) | as `trapezoid` on `dim` | as `trapezoid` | as `trapezoid` | planned #integrate-trapezoid |
| `cumulative_trapezoid`, `torch.cumulative_trapezoid` | `scipy.integrate`, torch | as `trapezoid`, one output per sample | as `trapezoid` | as `trapezoid` | no task |
| `simpson` | `scipy.integrate` | one declared axis; even sample counts need a stated correction | as `trapezoid` | polynomial exactness to degree 3 | no task |
| `fixed_quad` (fixed-order Gauss-Legendre from explicit nodes and weights) | `scipy.integrate` | a vectorized, compiled integrand; no capture of host callbacks | `OverflowError`; `FloatingPointError` for a NaN node | polynomial exactness; mpmath | planned #integrate-fixed |

## Adaptive algorithm

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `quad` (QUADPACK adaptive) | `scipy.integrate` | finite interval; a callback is a typed pure callable | nonconvergence is a returned status with the estimate and count, never silent | closed form; mpmath | research #integrate-adaptive-study |
| `quad_vec` | `scipy.integrate` | as `quad`, vector-valued | as `quad` | as `quad` | research #integrate-adaptive-study |
| `romberg` | `scipy.integrate` | as `quad`; extrapolation of fixed trapezoid levels | as `quad` | as `quad` | research #integrate-adaptive-study |
| `solve_ivp`, `odeint` | `scipy.integrate` | adaptive time stepping | as `quad` | reference solution | no task (outside milestone 1) |

## Solver

Linear solvers are owned by the dense and solver features. Each row names the feature that admits it.

| Operation | Source | Domain | Error | Oracle | Admission |
|---|---|---|---|---|---|
| `numpy.linalg.solve`, `torch.linalg.solve`, `scipy.linalg.solve` | numpy, torch, scipy | square and nonsingular | `ZeroDivisionError` for an exact zero pivot in the factorization (Proposed); a singular or ill-conditioned input is refused with its condition estimate | residual norm of Ax - b against extra precision | planned #la-basic-lu, #la-refine |
| `cholesky` | numpy, torch | symmetric positive definite | `ValueError` when the matrix is not positive definite (Proposed) | residual norm of LL^T - A | planned #la-basic-cholesky, #la-cholesky |
| `qr` | numpy, torch | any shape | none beyond overflow | orthogonality and reconstruction residuals | planned #la-qr |
| `svd` | numpy, torch | any shape | none beyond overflow; nonconvergence is a status | singular values against a reference; reconstruction residual | planned #la-svd |
| `eig`, `eigh`, `eigvalsh` | numpy, torch | square; Hermitian for `eigh` | nonconvergence is a reported status (Proposed) | residual norm of Av - lambda v, and orthogonality | planned #la-eigen, #la-small-hermitian |
| `inv`, `det`, `slogdet`, `matrix_rank`, `cond` | numpy, torch | square for `inv`, `det`, `slogdet` | `ZeroDivisionError` for a singular `inv` (Proposed) | residual; exact rational for small sizes | planned #la-inverse, #la-determinant, #la-rank, #la-condition |
| `lstsq` | numpy, torch | overdetermined or underdetermined | rank deficiency is a status | normal-equation residual; mpmath | planned #la-extended |
| sparse solve (`scipy.sparse.linalg`) | scipy | sparse square | nonconvergence is a status | residual | planned #la-sparse-solve |

## Out of scope for this ledger

| Operation | Owner | Reason |
|---|---|---|
| `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `bitwise_invert`, `invert`, `bitwise_count`, `bitwise_left_shift`, `left_shift`, `bitwise_right_shift`, `right_shift` | numerics (`roadmap/01-language/numerics.md`) | integer bit surface, not arithmetic |
| `matmul`, `matvec`, `vecdot`, `vecmat`, `cross`, `convolve`, `correlate` | dense algebra (`#la-basic-gemm`) | products belong to the dense feature |
| `isnat` | refused | datetime dtypes are not admitted |

Strings, object dtypes and host callbacks inside a kernel are refused by the capture rules, not by this ledger.

## Divergences from NumPy, SciPy and torch

Each row is a deliberate krn choice under the math domain contract. Python `math` and NumPy values were checked in the
krn environment (Python 3.14, NumPy 2.5.4).

| Case | NumPy | Python `math` or `float` | krn |
|---|---|---|---|
| `1.0 / 0.0` | `inf` with a warning | `ZeroDivisionError` | `ZeroDivisionError` |
| `0.0 ** -1` | `inf` with a warning | `ZeroDivisionError` | `ZeroDivisionError` |
| `sqrt(-1)` | `nan` with a warning | `ValueError` | `ValueError` |
| `log(0)` | `-inf` with a warning | `ValueError` | `ValueError` (pole rule) |
| `sin(inf)` | `nan` with a warning | `ValueError` | `ValueError` |
| `arccos(2)` | `nan` with a warning | `ValueError` | `ValueError` |
| `atanh(1)` | `inf` with a warning | `ValueError` | `ValueError` (pole rule) |
| `exp(1000)` on f32 or f64 | `inf` with a warning | `OverflowError` | `OverflowError` |
| `inf - inf` | `nan` | `nan` | `FloatingPointError` (Proposed) |
| `max(nan, 1)` | `nan` | not applicable | `FloatingPointError` (Proposed; see Decisions) |
| `fmax(nan, 1)` | `1.0`, the NaN is ignored | not applicable | `FloatingPointError` unless the NaN-ignoring policy is explicit (Proposed) |
| `spacing(inf)` | `nan` | not applicable | `ValueError` |
| `frexp(inf)` | `(inf, 0)` | `(inf, 0)` | `ValueError` |
| `clip` with `lo > hi` | `hi` in every element | not applicable | `ValueError` |
| `lcm` of int8 `100` and `99` | `-84`, wrapped | not applicable | `OverflowError` |
| `floor_divide` of int8 `-128` by `-1` | `-128`, wrapped | not applicable | `OverflowError` |
| `mean` of an empty array | `nan` with a warning | not applicable | `ZeroDivisionError` |
| `max` of an empty array | `ValueError` | not applicable | `ValueError` |
| `var(ddof >= n)` | `nan` with a warning | not applicable | `ZeroDivisionError` (Proposed) |
| `nansum` | skips NaN | not applicable | refused without an explicit policy (Proposed) |
| `solve` of a singular matrix | `LinAlgError` | not applicable | `ZeroDivisionError` or a refusal with a condition estimate (Proposed) |
| torch float division by zero | `inf` (not checked in this environment) | not applicable | `ZeroDivisionError` |

## Decisions and open items

- Decision (Proposed, for the owner): `FloatingPointError` is the class for NaN-producing operations on admitted
  operands. It is in the admitted set of roadmap/01-language/errors.md, and NumPy uses it for invalid operations under
  `seterr`.
- Decision (Proposed): the pole rule. A pole is a `ValueError`, following `math`, and not `ZeroDivisionError`.
- Decision (Proposed): comparisons and the NaN predicates accept NaN, as the text emitter already does for `<` and `!=`
  (roadmap/03-compiler/intel-gpu.md).
- Open (owner): `maximum`, `minimum`, `fmax` and `fmin` with a NaN operand. roadmap/01-language/numerics.md lists
  NaN-propagating minimum and maximum among the portable IEEE entries, and src/krn/math/__init__.py documents
  NaN-propagating `max`. This ledger follows the basic-math rule that NaN data cannot silently flow through a checked
  operation, so these rows raise. The owner chooses one before `#math-surface`; the other rows do not depend on it.
- Open: the mpmath dependency for oracles (`#math-oracles`).
- Open: `simpson`, `cumulative_trapezoid` and the ODE integrators have no admitting task; a task must be added to
  roadmap/08-numeric-formats/scientific-math.md before admission (the roadmap is read-only for this agent).
- Open: SciPy and torch names are unverified against an installed version.
- Open: `fmax` and `fmin` with a NaN operand; the NaN-ignoring policy must be explicit.
