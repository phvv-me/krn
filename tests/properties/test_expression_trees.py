"""Expression trees over one element type, generated as krn source and checked on every device `krn.devices()` lists.

Hypothesis builds a tree of elementwise operations over the inputs of one element type (f16, bf16, f32, i32, u32 or u1),
on ragged shapes from 1 to 40, and optionally sums each row of the tree with `Acc=` and `D=`. The kernel source is
written from the tree and imported. The oracle evaluates the same tree in NumPy float64 for floats and in Python
integers wrapped to the type for integers and u1, so the tree is the specification and krn's IR is never the oracle.
Integer results must be equal bit for bit. A float result must lie within the bound of its evaluation: one rounding per
operation and per summed term, in the accumulator and in the result type."""

import hashlib
import importlib.util
import sys
from collections.abc import Callable
from functools import partial

import ml_dtypes
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import krn
from krn import Tiles
from krn._internals.dataclass import value
from krn.errors import TargetError
from krn.frontend.kernel import Kernel
from krn.runtime.api import Device
from tests.helpers.named_refusals import checked, not_run

DTYPES: dict[str, type[np.generic]] = {
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "f32": np.float32,
    "i32": np.int32,
    "u32": np.uint32,
    "u1": np.bool_,
}
TILE = (1, 64)  # one block per row, wide enough for every ragged row of 1 to 40 columns
ARITHMETIC = frozenset({"add", "sub", "mul"})  # the operations that round; min, max, neg and abs are exact
UNIT = {"f16": 2.0**-11, "bf16": 2.0**-8, "f32": 2.0**-24}  # unit roundoff of each float type
TINY = {"f16": 2.0**-24, "bf16": 2.0**-133, "f32": 2.0**-149}  # the least subnormal of each float type
EXPRESSION = {
    "add": "({0} + {1})",
    "sub": "({0} - {1})",
    "mul": "({0} * {1})",
    "min": "math.min({0}, {1})",
    "max": "math.max({0}, {1})",
    "and": "({0} & {1})",
    "or": "({0} | {1})",
    "xor": "({0} ^ {1})",
    "neg": "(-{0})",
    "abs": "abs({0})",
}
UFUNC = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "min": np.minimum, "max": np.maximum}
BIT_UFUNC = {"and": np.bitwise_and, "or": np.bitwise_or, "xor": np.bitwise_xor}
UNARY_UFUNC = {"neg": np.negative, "abs": np.abs}


@value
class Spec:
    """One element type: its krn name, the binary and unary operations it offers, its accumulator for a sum, and its
    bit width and signedness for wrapping integers."""

    name: str
    binary: tuple[str, ...]
    unary: tuple[str, ...]
    accumulator: str
    bits: int
    signed: bool

    @property
    def floating(self) -> bool:
        return self.name in UNIT


_ARITH = ("add", "sub", "mul", "min", "max")
SPECS = (
    Spec(name="f16", binary=_ARITH, unary=("neg", "abs"), accumulator="f32", bits=16, signed=True),
    Spec(name="bf16", binary=_ARITH, unary=("neg", "abs"), accumulator="f32", bits=16, signed=True),
    Spec(name="f32", binary=_ARITH, unary=("neg", "abs"), accumulator="f32", bits=32, signed=True),
    Spec(name="i32", binary=_ARITH, unary=("neg", "abs"), accumulator="i64", bits=32, signed=True),
    Spec(name="u32", binary=_ARITH, unary=(), accumulator="u64", bits=32, signed=False),
    Spec(name="u1", binary=("and", "or", "xor"), unary=(), accumulator="u32", bits=1, signed=False),
)


@value
class Leaf:
    """An input array, by its position in the kernel's parameters."""

    index: int


@value
class Unary:
    """A unary operation of a subtree."""

    op: str
    operand: Tree


@value
class Binary:
    """A binary operation of two subtrees."""

    op: str
    lhs: Tree
    rhs: Tree


type Tree = Leaf | Unary | Binary


@value
class Case:
    """One generated program: its element type, its tree, its ragged shape and the seed of its inputs."""

    spec: Spec
    tree: Tree
    rows: int
    cols: int
    inputs: int
    seed: int


def trees(spec: Spec, inputs: int) -> st.SearchStrategy[Tree]:
    """Trees of at most six leaves, over the operations the element type offers."""
    leaf = st.integers(0, inputs - 1).map(lambda index: Leaf(index=index))

    def extend(children: st.SearchStrategy[Tree]) -> st.SearchStrategy[Tree]:
        binary = st.tuples(st.sampled_from(spec.binary), children, children).map(
            lambda t: Binary(op=t[0], lhs=t[1], rhs=t[2])
        )
        if not spec.unary:
            return binary
        unary = st.tuples(st.sampled_from(spec.unary), children).map(lambda t: Unary(op=t[0], operand=t[1]))
        return st.one_of(unary, binary)

    return st.recursive(leaf, extend, max_leaves=6)


@st.composite
def cases(draw: st.DrawFn) -> Case:
    spec = draw(st.sampled_from(SPECS))
    inputs = draw(st.integers(1, 2))
    return Case(
        spec=spec,
        tree=draw(trees(spec, inputs)),
        rows=draw(st.integers(1, 40)),
        cols=draw(st.integers(1, 40)),
        inputs=inputs,
        seed=draw(st.integers(0, 2**31 - 1)),
    )


def _expression(tree: Tree) -> str:
    """The krn expression of a tree over the tiles of its inputs."""
    match tree:
        case Leaf(index=index):
            return f"x{index}[rows, cols]"
        case Unary(op=op, operand=operand):
            return EXPRESSION[op].format(_expression(operand))
        case Binary(op=op, lhs=lhs, rhs=rhs):
            return EXPRESSION[op].format(_expression(lhs), _expression(rhs))
    raise ValueError(f"no expression for {tree}")


def source(case: Case, reduce: bool) -> str:
    """The module of one program: an elementwise kernel, or a row sum of its tree with `Acc=` and `D=`."""
    name = case.spec.name
    params = ", ".join(f"x{i}: Matrix[T.{name}]" for i in range(case.inputs))
    expression = _expression(case.tree)
    if reduce:
        body = (
            f"    out[rows, slice(0, 1)] = ({expression}).sum(axis=1, keepdims=True, "
            f"Acc=T.{case.spec.accumulator}, D=T.{name})"
        )
    else:
        body = f"    out[rows, cols] = {expression}"
    return (
        "from krn import Matrix, block, kernel, math\n"
        "from krn import types as T\n\n\n"
        "@kernel\n"
        f"def tree({params}, out: Matrix[T.{name}]) -> None:\n"
        f"    rows, cols = block.tile({TILE[0]}, {TILE[1]})\n"
        f"{body}\n"
    )


@pytest.fixture(scope="session")
def kernels(tmp_path_factory: pytest.TempPathFactory) -> Callable[[Case, bool], Kernel[..., None]]:
    """The kernel of a generated module, imported once per distinct source."""
    folder = tmp_path_factory.mktemp("expression_trees")
    loaded: dict[str, Kernel[..., None]] = {}

    def load(case: Case, reduce: bool) -> Kernel[..., None]:
        text = source(case, reduce)
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        if digest not in loaded:
            path = folder / f"tree_{digest}.py"
            path.write_text(text)
            name = f"krn_tree_{digest}"
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module  # krn reads a kernel's annotations from its module
            spec.loader.exec_module(module)
            loaded[digest] = module.tree
        return loaded[digest]

    return load


def _operations(tree: Tree) -> frozenset[str]:
    """The operations a tree applies."""
    match tree:
        case Leaf():
            return frozenset()
        case Unary(op=op, operand=operand):
            return _operations(operand) | {op}
        case Binary(op=op, lhs=lhs, rhs=rhs):
            return _operations(lhs) | _operations(rhs) | {op}
    raise ValueError(f"no operations for {tree}")


def _named_refusal(case: Case, reduce: bool, message: str) -> str | None:
    """The feature a refusal names when the contract admits it for this case, else None. Half-precision min and max are
    not admitted: Metal has them, so that refusal is a defect that tests/integration/test_half_min_max.py keeps red. The
    CPU backend has no error transport yet, and refuses a row sum for its warp shuffle."""
    if "cpu backend" in message and "error record transport" in message:
        return "error record transport"
    if reduce and "cpu backend" in message and "warp shuffle" in message:
        return "warp shuffle"
    return None


def _launch_or_refuse(device: Device, case: Case, reduce: bool, launch: Callable[[], None]) -> bool:
    """Whether the launch ran. A refusal by name must be one `_named_refusal` admits, and then counts as not run; any
    other refusal propagates, so a defect fails the case."""
    try:
        launch()
    except TargetError as error:
        feature = _named_refusal(case, reduce, str(error))
        assert feature is not None, f"{device}: {error}"
        not_run(device, feature)
        return False
    checked(device)
    return True


def _inputs(case: Case) -> tuple[np.ndarray, ...]:
    """The input arrays of a case, drawn from its seed: floats of magnitude 0.5 to 2 with random signs, so no product
    underflows, and full-range integers and bits. The first element of each i32 input is the signed minimum, the one
    value whose absolute value wraps, so every i32 case exercises the wrap."""
    rng = np.random.default_rng(case.seed)
    spec = case.spec
    shape = (case.rows, case.cols)
    arrays = []
    for _ in range(case.inputs):
        if spec.floating:
            magnitude = rng.uniform(0.5, 2.0, shape)
            arrays.append((magnitude * rng.choice((-1.0, 1.0), shape)).astype(DTYPES[spec.name]))
        elif spec.name == "u1":
            arrays.append(rng.integers(0, 2, shape).astype(np.bool_))
        else:
            low, high = (-(2**31), 2**31) if spec.signed else (0, 2**32)
            array = rng.integers(low, high, shape, dtype=np.int64).astype(DTYPES[spec.name])
            if spec.name == "i32":
                array[0, 0] = np.iinfo(np.int32).min
            arrays.append(array)
    return tuple(arrays)


def _wrap(spec: Spec) -> Callable[[np.ndarray], np.ndarray]:
    """Python integers wrapped to the type, element by element."""
    modulus = 1 << spec.bits
    half = modulus >> 1
    if spec.signed:
        return np.vectorize(lambda v: (int(v) + half) % modulus - half, otypes=[object])
    return np.vectorize(lambda v: int(v) % modulus, otypes=[object])


def _settle(spec: Spec, value: np.ndarray, wrap: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """A result as its type: floats are kept in float64, integers are wrapped."""
    return value if spec.floating else wrap(value)


def _evaluate(
    tree: Tree, arrays: tuple[np.ndarray, ...], spec: Spec, wrap: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """The tree evaluated over the arrays: float64 for floats, wrapped Python integers otherwise."""
    match tree:
        case Leaf(index=index):
            return arrays[index]
        case Unary(op=op, operand=operand):
            return _settle(spec, UNARY_UFUNC[op](_evaluate(operand, arrays, spec, wrap)), wrap)
        case Binary(op=op, lhs=lhs, rhs=rhs):
            table = BIT_UFUNC if op in BIT_UFUNC else UFUNC
            result = table[op](_evaluate(lhs, arrays, spec, wrap), _evaluate(rhs, arrays, spec, wrap))
            return _settle(spec, result, wrap)
    raise ValueError(f"no value for {tree}")


def _magnitude(tree: Tree, arrays: tuple[np.ndarray, ...]) -> np.ndarray:
    """The tree with every operation's absolute value propagated: the scale of each rounding in its evaluation."""
    match tree:
        case Leaf(index=index):
            return np.abs(arrays[index].astype(np.float64))
        case Unary(operand=operand):
            return _magnitude(operand, arrays)
        case Binary(op="mul", lhs=lhs, rhs=rhs):
            return _magnitude(lhs, arrays) * _magnitude(rhs, arrays)
        case Binary(op="min" | "max", lhs=lhs, rhs=rhs):
            return np.maximum(_magnitude(lhs, arrays), _magnitude(rhs, arrays))
        case Binary(lhs=lhs, rhs=rhs):
            return _magnitude(lhs, arrays) + _magnitude(rhs, arrays)
    raise ValueError(f"no magnitude for {tree}")


def _roundings(tree: Tree) -> int:
    """The arithmetic operations of a tree: each rounds once in the element type."""
    match tree:
        case Leaf():
            return 0
        case Unary(operand=operand):
            return _roundings(operand)
        case Binary(op=op, lhs=lhs, rhs=rhs):
            return (op in ARITHMETIC) + _roundings(lhs) + _roundings(rhs)
    raise ValueError(f"no count for {tree}")


def _element_bound(case: Case, arrays: tuple[np.ndarray, ...]) -> np.ndarray:
    """The error bound of each element of the tree: one unit roundoff per rounding, at the scale of its magnitude."""
    name = case.spec.name
    return (_roundings(case.tree) + 1) * (UNIT[name] * _magnitude(case.tree, arrays) + TINY[name])


def _check_elementwise(case: Case, got: np.ndarray, arrays: tuple[np.ndarray, ...]) -> None:
    wrap = _wrap(case.spec)
    exact = _evaluate(case.tree, arrays, case.spec, wrap)
    if case.spec.floating:
        error = np.abs(got.astype(np.float64) - exact)
        bound = _element_bound(case, arrays)
        assert (error <= bound).all(), (case.spec.name, case.tree, float(np.max(error - bound)))
    else:
        np.testing.assert_array_equal(
            got.astype(np.int64).astype(object), exact, err_msg=f"{case.spec.name} {case.tree}"
        )


def _check_row_sums(case: Case, got: np.ndarray, arrays: tuple[np.ndarray, ...]) -> None:
    spec = case.spec
    wrap = _wrap(spec)
    values = _evaluate(case.tree, arrays, spec, wrap)
    got = got.reshape(-1)
    if spec.name == "u1":
        exact = values.astype(np.int64).sum(axis=1) % 2  # the low bit of the count, as Acc=u32 then D=u1 keep it
        np.testing.assert_array_equal(got.astype(np.int64), exact, err_msg=f"u1 {case.tree}")
    elif spec.floating:
        exact = values.astype(np.float64).sum(axis=1)
        magnitude = _magnitude(case.tree, arrays)
        accumulate = case.cols * UNIT["f32"] * magnitude.sum(axis=1)  # a float of 32 bits or fewer sums in f32
        bound = (
            _element_bound(case, arrays).sum(axis=1) + accumulate + UNIT[spec.name] * np.abs(exact) + TINY[spec.name]
        )
        error = np.abs(got.astype(np.float64) - exact)
        assert (error <= bound).all(), (spec.name, case.tree, float(np.max(error - bound)))
    else:
        exact = wrap(values.sum(axis=1))
        np.testing.assert_array_equal(got.astype(object), exact.reshape(-1), err_msg=f"{spec.name} {case.tree}")


@settings(max_examples=40, deadline=None)
@given(cases())
def test_an_elementwise_tree_equals_its_numpy_evaluation_on_every_device(
    kernels: Callable[[Case, bool], Kernel[..., None]], case: Case
) -> None:
    arrays = _inputs(case)
    kernel_fn = kernels(case, False)
    for device in krn.devices():
        out = np.zeros((case.rows, case.cols), DTYPES[case.spec.name])
        launch = partial(kernel_fn[device], *arrays, out, launch=Tiles(out.shape, TILE))
        if _launch_or_refuse(device, case, False, launch):
            _check_elementwise(case, out, arrays)


@settings(max_examples=40, deadline=None)
@given(cases())
def test_a_row_sum_of_a_tree_with_explicit_accumulator_matches_its_evaluation_on_every_device(
    kernels: Callable[[Case, bool], Kernel[..., None]], case: Case
) -> None:
    arrays = _inputs(case)
    kernel_fn = kernels(case, True)
    for device in krn.devices():
        out = np.zeros((case.rows, 1), DTYPES[case.spec.name])
        launch = partial(kernel_fn[device], *arrays, out, launch=Tiles((case.rows, case.cols), TILE))
        if _launch_or_refuse(device, case, True, launch):
            _check_row_sums(case, out, arrays)
