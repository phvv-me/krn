"""Decide every cell of the compatibility matrix by compiling a probe kernel for each target.

A probe is a feature, the kernel source that calls it (None when the row is read from the tables alone), and a judge.
For each target the analyzer captures and emits the kernel. The outcome is:
- a TargetError: REFUSED, with the error's reason and alternative;
- any other CaptureError: REFUSED, with the message as the reason and `ALTERNATIVE` as the alternative, since krn's own
  refusal names no alternative of its own;
- NotImplementedError or ValueError: UNKNOWN, with the message, because krn has not classified it as a refusal;
- success: the judge decides NATIVE or COMPOSED, from the lowering table or the dispatcher.

A compiled cell is COMPILE_TESTED, and a probe with no source is read from the tables alone, so its cell is DECLARED.

Warnings are silenced: the analysis reads the outcome, and a fallback warning reports the same fact in another form.
"""

import inspect
import tempfile
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import FunctionType, ModuleType

from krn import math
from krn import types as number_types
from krn._internals import operation
from krn._internals.annotations import signature
from krn._internals.dataclass import value
from krn._internals.forms import underlying
from krn.compiler import narrow
from krn.compiler.api import CaptureError, capture, emit
from krn.compiler.dtypes import (
    BF16,
    F16,
    F32,
    F64,
    I8X4,
    I16X2,
    I32,
    U1,
    U8,
    U8X4,
    U16,
    U16X2,
    U32,
    U64,
    Dtype,
    from_sketch,
    sint,
)
from krn.compiler.fold import fold as fold_expr
from krn.compiler.fold import operations
from krn.compiler.ir import Binary, Cast, Expr, Fn, Intrinsic, Math, Op, Reduction, Serves, Var
from krn.errors import Span, TargetError
from krn.facts import catalog
from krn.facts.targets import AMD, NV, Apple, Intel, Target
from krn.fast import math as fast_math
from krn.lang import nv as nv_lang

from .model import Evidence, Feature, Hardware, Matrix, Result, Status, Support
from .requires import requirement

ALTERNATIVE = "write the operation in a type the target computes natively, or convert the operands to f16, bf16 or f32"
SPAN = Span("<compat>", 1, 1)
CDNA = {"gfx942": "CDNA3", "gfx950": "CDNA4"}
SAMPLES = (
    U8, U16, U32, U64, sint(8), sint(16), sint(32), sint(64), F16, BF16, F32, F64, I8X4, U8X4, I16X2, U16X2,
)  # fmt: skip  # the dtypes every krn.math function is judged on, one probe for each
COMPARISONS = frozenset({Op.EQ, Op.NE, Op.LT, Op.LE, Op.GT, Op.GE})
EXCLUDED = frozenset({"kernel", "sum"})  # not functions a kernel calls on values
PREDICATES = ("isnan", "isfinite")  # a boolean result, stored as one byte
NUMBER_TYPES = (
    "f64", "f32", "f16", "bf16", "f8e4m3fn", "f8e5m2", "f8e4m3fnuz", "f8e5m2fnuz", "f6e2m3", "f6e3m2", "f4e2m1",
    "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64",
)  # fmt: skip
PACKED_TYPES = ("u8x4", "i8x4", "u16x2", "i16x2")
OPERATIONS = {
    "convert": "convert to f32 and back",
    "load_store": "load one element and store it",
    "arithmetic": "add two elements (a packed word also subtracts them, lane by lane)",
    "matmul": "multiply and accumulate a 32 by 32 tile into float32",
    "lanes": "unpack the lanes of a word and pack them again",
}


type Judge = Callable[[Target], Support]


@value
class Probe:
    """A feature, its kernel (`entry` names the function in `source`) and the judge of a compile that succeeded."""

    feature: Feature
    judge: Judge
    source: str | None = None
    entry: str = "probe"


def combine(supports: Iterable[Support]) -> Support:
    """One support for the parts of a feature: the first refusal or unknown, else NATIVE, else COMPOSED with the sum."""
    parts = list(supports)
    for part in parts:
        if part.status not in (Status.NATIVE, Status.COMPOSED):
            return part
    composed = [part for part in parts if part.status is Status.COMPOSED]
    if not composed:
        return Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)
    notes = "; ".join(dict.fromkeys(part.note for part in composed))
    return Support(
        status=Status.COMPOSED,
        evidence=Evidence.COMPILE_TESTED,
        result=Result.PASS,
        note=notes,
        length=sum(part.length or 0 for part in composed) or None,
    )


def spelled(entry: catalog.Entry, target: Target) -> Support:
    """The catalog's row on the target. No lowering is a refusal, a software sequence is composed with no length (the
    table holds no IR for it), and a direct lowering is native."""
    if isinstance(target, NV) and target.sm < entry.sm:
        note = f"`{entry.name}` needs sm_{entry.sm} or later"
    elif entry.feature is not None and not target.has(entry.feature):
        note = f"`{entry.name}` needs {entry.feature.value}, which {target.arch} lacks"
    elif not entry.lowers(target):
        note = f"`{entry.name}` has no lowering for {target.arch}: {entry.note or 'no instruction in this backend'}"
    else:
        note = ""
    if note:
        instead = "use a portable expression or a target with this intrinsic"
        return Support(
            status=Status.REFUSED,
            evidence=Evidence.COMPILE_TESTED,
            result=Result.EXPECTED_FAILURE,
            note=note,
            instead=instead,
        )
    if target.vendor not in entry.composed:
        return Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)
    note = f"`{entry.name}` is a software sequence on {target.arch}"
    return Support(status=Status.COMPOSED, evidence=Evidence.COMPILE_TESTED, result=Result.PASS, note=note)


def catalog_judge(entry: catalog.Entry) -> Judge:
    """The judge of a catalog row: the spelling of the row, or the combined spellings of the rows it is made of."""
    parts = [catalog.BY_NAME[name] for name in entry.parts] or [entry]
    return lambda target: combine(spelled(part, target) for part in parts)


class _Shape(operation.Services):
    """The IR shape of a lowering, for judging it: each operation is kept as written, with no capture, so the judge
    reads the operations a builder emits without running a kernel."""

    def binary(self, op: Op, lhs: Expr, rhs: Expr) -> Expr:
        return Binary(U1 if op in COMPARISONS else lhs.dtype, op, lhs, rhs, span=SPAN)

    def checked(self, result: Expr, explicit: bool = False) -> Expr:
        return result

    def coerce(self, value: Expr, dtype: Dtype) -> Expr:
        return value

    def convert(self, dtype: Dtype, value: Expr) -> Expr:
        return Cast(dtype, value, span=SPAN)

    def hold(self, value: Expr, name: str) -> Expr:
        return value

    def lane_bits(self, value: Expr, lane: Dtype) -> Expr:
        return Cast(U32, value, span=SPAN)

    def lane_value(self, bits: Expr, lane: Dtype) -> Expr:
        return Cast(lane, bits, span=SPAN)

    def bound(self, name: str) -> Dtype | None:
        return None

    def math(self, fn: Fn, operands: Sequence[Expr]) -> Expr:
        return Math(operands[0].dtype, fn, tuple(operands), span=SPAN)

    def reduce(
        self,
        op: Reduction,
        operand: Expr,
        axis: int,
        keepdims: bool,
        dtype: Dtype | None = None,
        serves: Serves | None = None,
    ) -> Expr:
        return operand if dtype is None else Cast(dtype, operand, span=SPAN)

    def row_maximum(self, operand: Expr, axis: int, name: str) -> Expr:
        return operand

    def temporary(self, value: Expr) -> Expr:
        return value


def dispatched(function: FunctionType, operands: tuple[Dtype, ...]) -> Judge:
    """The judge of an operation on one operand signature, from the operation table's own lowering: a refusal names its
    way out, a printed name is one native instruction, a Python body expands to IR, and a built value is native unless
    it takes a software sequence of several operations."""
    name = function.__name__
    dtype = operands[0]

    def judge(target: Target) -> Support:
        match operation.resolve(operation.signature(function, target, operands)):
            case operation.Refused(reason=reason, instead=instead):
                return Support(
                    status=Status.REFUSED,
                    evidence=Evidence.COMPILE_TESTED,
                    result=Result.EXPECTED_FAILURE,
                    note=reason,
                    instead=instead,
                )
            case operation.Native():
                return Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)
            case operation.Body():
                note = f"{name} is a Python body that expands to IR on {target.arch}"
                return Support(status=Status.COMPOSED, evidence=Evidence.COMPILE_TESTED, result=Result.PASS, note=note)
            case operation.Built(build=build) | operation.Aligned(build=build):
                values = tuple(Var(d, f"operand{k}", span=SPAN) for k, d in enumerate(operands))  # run-time values
                try:
                    lowered = build(_Shape(), values, None, SPAN)
                except CaptureError as error:  # a builder refuses an operand by name, as capture would
                    return Support(
                        status=Status.REFUSED,
                        evidence=Evidence.COMPILE_TESTED,
                        result=Result.EXPECTED_FAILURE,
                        note=error.message,
                        instead="convert the operands as the note says",
                    )
                if not isinstance(lowered, Expr):  # a general function returns one value, never a packed tuple
                    return Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)
                expr = fold_expr(lowered)
                size = operations(expr)
                if isinstance(expr, Intrinsic) or size <= 1:
                    return Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)
                note = f"{name} on {dtype} is a software sequence on {target.arch}"
                return Support(
                    status=Status.COMPOSED,
                    evidence=Evidence.COMPILE_TESTED,
                    result=Result.PASS,
                    note=note,
                    length=size,
                )

    return judge


def simd(name: str) -> Judge:
    """The judge of a `krn.lang.nv` SIMD call: the catalog row of the instruction, which lowers on NVIDIA only."""
    entry = catalog.FUNCTIONS[f"simd.{name}"]

    def judge(target: Target) -> Support:
        if not entry.lowers(target):
            return Support(
                status=Status.REFUSED,
                evidence=Evidence.COMPILE_TESTED,
                result=Result.EXPECTED_FAILURE,
                note=f"`{name}` is one NVIDIA SIMD instruction and {target.arch} has no such instruction",
                instead=f"use krn.math on the packed word: it computes these lanes on {target.arch} where a row exists",
            )
        return Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)

    return judge


def conversion(dtype: Dtype) -> Judge:
    """Conversion to and from f32: a narrow float is decoded or encoded in software without its instruction."""

    def judge(target: Target) -> Support:
        parts = []
        for source, dest in ((dtype, F32), (F32, dtype)):
            for side in (source, dest):
                if narrow.is_narrow(side) and not narrow.native(target, side):
                    note = f"{narrow.label(side)} converts in software on {target.arch}"
                    parts.append(
                        Support(status=Status.COMPOSED, evidence=Evidence.COMPILE_TESTED, result=Result.PASS, note=note)
                    )
        return combine(parts or [Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)])

    return judge


def matmul(dtype: Dtype) -> Judge:
    """A tile product into float32: native where a matrix unit multiplies this type, else composed on the vector units.
    A type the compiler refuses never reaches this judge."""
    label, accumulator = narrow.label(dtype), narrow.label(F32)

    def judge(target: Target) -> Support:
        # the registry names its dtypes with facts tokens (`Dtype.F16`, value `f16`), so the match is by label
        if any(a.value == label and b.value == label and acc.value == accumulator for a, b, acc in target.tensor_core):
            return Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)
        return Support(
            status=Status.COMPOSED,
            evidence=Evidence.COMPILE_TESTED,
            result=Result.PASS,
            note=f"{dtype} multiplies on the vector units of {target.arch}",
        )

    return judge


def native(target: Target) -> Support:
    """A load, a store, or a library or instruction call that the lowering emits directly."""
    return Support(status=Status.NATIVE, evidence=Evidence.COMPILE_TESTED, result=Result.PASS)


def type_probes() -> list[Probe]:
    """Four operations on every number type of `krn.types`, each a kernel over that type. A packed word has
    no matrix multiply: its rows are the lane functions instead."""
    probes = []
    for name in NUMBER_TYPES:
        dtype = from_sketch(getattr(number_types, name))
        judges: dict[str, Judge] = {
            "convert": conversion(dtype),
            "load_store": native,
            "arithmetic": native,
            "matmul": matmul(dtype),
        }
        probes += [_type_probe(name, operation, judge) for operation, judge in judges.items()]
    for name in PACKED_TYPES:
        judges = {"convert": native, "load_store": native, "arithmetic": native, "lanes": native}
        probes += [_type_probe(name, operation, judge) for operation, judge in judges.items()]
    return probes


def _type_probe(name: str, operation: str, judge: Judge) -> Probe:
    feature = Feature(id=f"{name}.{operation}", module="types", group=name, name=operation, doc=OPERATIONS[operation])
    return Probe(feature=feature, source=_type_source(name, operation), judge=judge)


def _type_source(name: str, operation: str) -> str:
    header = "from krn import T, Matrix, Vector, block, grid, kernel, math, zeros\n@kernel\n"
    guard = "    i = grid.thread_rank()\n    if i < out.shape[0]:\n"
    if operation == "arithmetic" and name in PACKED_TYPES:
        body = (
            f"def probe(a: Vector[T.{name}], b: Vector[T.{name}], out: Vector[T.{name}], diff: Vector[T.{name}])"
            " -> None:\n"
            f"{guard}        out[i] = a[i] + b[i]\n        diff[i] = a[i] - b[i]\n"
        )
    elif operation == "lanes":
        lanes = ", ".join(f"w{k}" for k in range(4 if name.endswith("x4") else 2))
        body = (
            f"def probe(a: Vector[T.{name}], out: Vector[T.{name}]) -> None:\n"
            f"{guard}        {lanes} = math.unpack(a[i])\n        out[i] = math.pack({lanes})\n"
        )
    elif operation == "matmul":
        body = (
            f"def probe(a: Matrix[T.{name}], b: Matrix[T.{name}], c: Matrix[T.f32]) -> None:\n"
            "    rows, cols = block.tile(32, 32)\n    acc = zeros(T.f32, 32, 32)\n"
            "    for ks in range(0, a.shape[1], 32):\n"
            "        acc += a[rows, slice(ks, ks + 32)] @ b[slice(ks, ks + 32), cols]\n"
            "    c[rows, cols] = acc.to(T.f32)\n"
        )
    elif operation == "arithmetic":
        body = (
            f"def probe(a: Vector[T.{name}], b: Vector[T.{name}], out: Vector[T.{name}]) -> None:\n"
            f"{guard}        out[i] = a[i] + b[i]\n"
        )
    elif operation == "convert":
        body = (
            f"def probe(a: Vector[T.{name}], out: Vector[T.{name}]) -> None:\n"
            f"{guard}        x = T.f32(a[i])\n        out[i] = T.{name}(x)\n"
        )
    else:
        body = f"def probe(a: Vector[T.{name}], out: Vector[T.{name}]) -> None:\n{guard}        out[i] = a[i]\n"
    return header + body


def function_probes() -> list[Probe]:
    """The public functions of `krn.math` and `krn.fast.math`, each called on each operand type of its row, and the
    `krn.lang.nv` SIMD functions on u32."""
    probes = [
        _call_probe(module, name, operand)
        for module in (math, fast_math)
        for name in _public(module)
        for operand in _operand_types(module, name)
    ]
    probes += [_call_probe(nv_lang, name, "u32") for name in _public(nv_lang) if f"simd.{name}" in catalog.FUNCTIONS]
    return probes


def _public(module: ModuleType) -> list[str]:
    """The operations a module defines, a plain function or the function of a form, by name."""
    functions = ((name, underlying(value)) for name, value in inspect.getmembers(module))
    return sorted(
        name
        for name, function in functions
        if not name.startswith("_")
        and function is not None
        and function.__module__ == module.__name__
        and name not in EXCLUDED
    )


def _operand_types(module: ModuleType, name: str) -> tuple[str, ...]:
    match name:
        case "pack":
            return ("u8", "i8", "u16", "i16")
        case "unpack":
            return ("u8x4", "i8x4", "u16x2", "i16x2")
        case _ if module is math or module is fast_math:
            return tuple(str(dtype) for dtype in SAMPLES)
        case _:
            return ("u32",)


def _arity[R](function: Callable[..., R]) -> int:
    """The positional parameters a call must pass: those without a default, not the variadic one."""
    return sum(
        1
        for parameter in signature(function).parameters.values()
        if parameter.default is parameter.empty and parameter.kind is not parameter.VAR_POSITIONAL
    )


def _operands(module: ModuleType, name: str, dtype: Dtype) -> tuple[Dtype, ...]:
    """The operand types a probe of `module.name` passes on one element type: a packed call takes its lanes, `ldexp` an
    i32 exponent, and every other function one value for each of its positional parameters."""
    match name:
        case "pack":
            return (dtype,) * (4 if dtype.bits == 8 else 2)
        case "unpack":
            return (dtype,)
        case "ldexp":
            return (dtype, I32)
    return (dtype,) * _arity(getattr(module, name))


def _call_probe(module: ModuleType, name: str, operand: str) -> Probe:
    leaf = module.__name__.rpartition(".")[2]
    function = getattr(module, name)
    feature = Feature(
        id=f"{module.__name__}.{name}[{operand}]",
        module=module.__name__,
        group=leaf,
        name=name,
        signature=str(signature(function)),
        doc=_summary(function),
    )
    if module is math or module is fast_math:
        judge = dispatched(function, _operands(module, name, next(d for d in SAMPLES if str(d) == operand)))
    else:
        judge = simd(name)
    return Probe(feature=feature, source=_call_source(module, name, operand), judge=judge)


def _call_source(module: ModuleType, name: str, operand: str) -> str:
    """A kernel that calls `module.name` on one operand type and stores the result in `out`."""
    leaf = module.__name__.rpartition(".")[2]
    if name == "pack":
        lanes = 4 if operand.endswith("8") else 2
        params = [f"a{i}: Vector[T.{operand}]" for i in range(lanes)]
        statement = f"out[i] = {leaf}.pack({', '.join(f'a{i}[i]' for i in range(lanes))})"
        out = f"out: Vector[T.{operand}x{lanes}]"
    elif name == "unpack":
        lanes = int(operand[-1])
        names = ", ".join(f"w{i}" for i in range(lanes))
        params = [f"a0: Vector[T.{operand}]"]
        statement = f"{names} = {leaf}.unpack(a0[i])\n        out[i] = w0"
        out = f"out: Vector[T.{operand[: -len(f'x{lanes}')]}]"
    else:
        arity = _arity(getattr(module, name))
        types = [operand, "i32"] if name == "ldexp" else [operand] * arity
        params = [f"a{i}: Vector[T.{t}]" for i, t in enumerate(types)]
        result = _result(name, operand)
        call = f"{leaf}.{name}({', '.join(f'a{i}[i]' for i in range(arity))})"
        statement = f"out[i] = T.{result}({call})" if name in PREDICATES else f"out[i] = {call}"
        out = f"out: Vector[T.{result}]"
    signature = ", ".join([*params, out])
    package = module.__name__.rpartition(".")[0]
    imports = (
        f"from krn import T, Vector, grid, kernel\nfrom krn.fast import {leaf}"
        if module is fast_math
        else f"from krn import T, Vector, grid, kernel, {leaf}"
        if package == "krn"
        else f"from krn import T, Vector, grid, kernel\nfrom {package} import {leaf}"
    )
    return (
        f"{imports}\n@kernel\ndef probe({signature}) -> None:\n"
        f"    i = grid.thread_rank()\n    if i < out.shape[0]:\n        {statement}\n"
    )


def _result(name: str, operand: str) -> str:
    """The element type a call stores: `u8` for a predicate, the unsigned twin of a signed magnitude, else the
    operand."""
    if name in PREDICATES:
        return "u8"
    return "u" + operand[1:] if name == "abs_diff" and operand.startswith("i") else operand


def _summary[R](function: Callable[..., R]) -> str:
    return (inspect.getdoc(function) or "").partition("\n")[0]


def catalog_module(name: str) -> str:
    """The surface a catalog row is reached through: `fast.*` rows are the krn.fast.math calls and `general.*` rows the
    krn.math general functions. Every other row is the catalog itself, reached through krn.lang.nv or krn.math."""
    if name.startswith("fast."):
        return "krn.fast.math"
    return "catalog"


def catalog_feature(entry: catalog.Entry, dtypes: Sequence[str] = ()) -> Feature:
    """The row of a catalog entry, with its operand types in the id when the entry has one row per type."""
    suffix = f"[{','.join(dtypes)}]" if dtypes else ""
    signature = ""
    if entry.signature is not None:
        params = ", ".join(f"{p.name}: {p.kind}" for p in entry.signature.params)
        signature = f"({params}) -> {entry.signature.result}"
    return Feature(
        id=f"{entry.name}{suffix}",
        module=catalog_module(entry.name),
        group=entry.name.split(".")[0],
        name=entry.name,
        signature=signature,
        doc=entry.summary,
    )


def family(target: Target) -> str:
    """The family that decides what the target has, as a name a reader knows: sm_90, CDNA3, Apple family 9, x86-64."""
    match target:
        case NV():
            return f"sm_{target.sm}"
        case AMD():
            return CDNA.get(target.arch, target.arch)
        case Apple():
            return f"Apple family {target.family}"
        case Intel():
            return "Xe-LP"
        case _:
            return "x86-64"


def _cell(probe: Probe, source: Path | None, target: Target) -> Support:
    """The support of a probe on a target. A probe with a source was compiled for the target, so its cell is compile
    tested. A probe with none is read from the tables, which is an inspection, so its cell is declared only."""
    evidence = Evidence.DECLARED if source is None else Evidence.COMPILE_TESTED
    try:
        if source is not None:
            emit(capture(source, probe.entry, target=target), target)
        support = probe.judge(target)
    except TargetError as error:
        support = Support(
            status=Status.REFUSED,
            evidence=evidence,
            result=Result.EXPECTED_FAILURE,
            note=error.reason,
            instead=error.instead,
        )
    except CaptureError as error:
        support = Support(
            status=Status.REFUSED,
            evidence=evidence,
            result=Result.EXPECTED_FAILURE,
            note=error.message,
            instead=ALTERNATIVE,
        )
    except (NotImplementedError, ValueError) as error:
        result = Result.FAIL if source is not None else Result.UNKNOWN
        support = Support(status=Status.UNKNOWN, evidence=evidence, result=result, note=str(error))
    else:
        support = replace(support, evidence=evidence)
    if support.status is Status.NATIVE:
        return replace(support, requires=requirement(target))
    return support


def analyze(probes: Sequence[Probe], targets: Sequence[Target], generated_from: Mapping[str, str]) -> Matrix:
    """The matrix of `probes` on `targets`. A feature id that is listed twice is an error."""
    features: dict[str, Feature] = {}
    cells: dict[str, dict[str, Support]] = {}
    with tempfile.TemporaryDirectory() as scratch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for index, probe in enumerate(probes):
            if probe.feature.id in features:
                raise ValueError(f"feature {probe.feature.id} is listed twice")
            features[probe.feature.id] = probe.feature
            source = None
            if probe.source is not None:
                source = Path(scratch) / f"probe{index}.py"
                source.write_text(probe.source)
            cells[probe.feature.id] = {target.arch: _cell(probe, source, target) for target in targets}
    return Matrix(
        features=tuple(features[key] for key in sorted(features)),
        targets=tuple(Hardware(arch=t.arch, vendor=t.vendor, family=family(t)) for t in targets),
        cells=cells,
        generated_from=dict(generated_from),
    )
