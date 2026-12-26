"""Explicit block-scaled row snapshots shared by Gram and rectangular products."""

from dataclasses import replace
from time import perf_counter_ns
from typing import Literal

from ... import Blocks, Matrix, T, Tensor, block, kernel, storage, struct, tracing
from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import value
from ...errors import TargetError
from ...facts.targets import NV, Dtype
from ...la.sparse import Coo, PackedRows
from ...runtime.api import Device
from ...runtime.held_calls import active
from ...structure import Decision, Structure, structure
from ...types import MXFP8, NVFP4
from ..held import held, selected
from ..launch import Launch
from .arguments import call_device
from .gram import _triangle, store_symmetric
from .scaled_gram import (
    BY_SCALE,
    PANELS,
    Panel,
    Scaled,
    gram_output,
    packed_gram,
    packed_product,
    packing_group,
    packing_parameters,
    panel_group,
    product_output,
    scaled_words,
    word_parameters,
)

type Parameters = list[tuple[str, str | int]]


@storage("rows", "columns")
@struct
class ScaledRows:
    """An independent snapshot of packed E2M1 or E4M3 rows and their block scales."""

    values: Tensor
    scales: Tensor
    rows: int
    columns: int
    cover: bool

    def __post_init__(self) -> None:
        if type(self.rows) is not int or type(self.columns) is not int or min(self.rows, self.columns) <= 0:
            raise ValueError("expected positive integer dimensions")
        if type(self.cover) is not bool:
            raise TypeError("expected a boolean cover flag")
        if self.values.dtype is not T.u32 or self.scales.dtype not in BY_SCALE:
            raise TypeError("expected u32 words and u8 MXFP8, u16 MXFP4 or u32 NVFP4 scales")
        count = ceildiv(self.rows, 64) * 64 * self.panels
        if self.values.shape != (count, 8) or self.scales.shape != (count,):
            raise ValueError("packed buffers do not match the padded dimensions")
        call_device(self.values, self.scales)

    @property
    def _panel(self) -> Panel:
        return BY_SCALE[self.scales.dtype]

    @property
    def dtype(self) -> type[Scaled]:
        """The logical element format, including its block scale."""
        return type(self._panel.fmt)

    @property
    def format(self) -> type[Scaled]:
        return self.dtype

    @property
    def bits(self) -> int:
        return self._panel.fmt.elem.bits

    @property
    def panels(self) -> int:
        return self._panel.count(ceildiv(self.columns, 64))

    def storage_parameters(self) -> dict[str, int]:
        return {"code_bits": self.bits, "scale_width": self._panel.fmt.block[1], "cover": int(self.cover)}

    @classmethod
    def pack(
        cls,
        x: PackedRows | Coo,
        *,
        storage: type[Scaled],
        scaling: Literal["floor", "cover"] = "floor",
    ) -> ScaledRows:
        """Pack live compressed rows once. Pack again to see subsequent input edits."""
        if not isinstance(x, (PackedRows, Coo)) or storage not in PANELS:
            raise TypeError("expected compressed rows and MXFP4, MXFP8 or NVFP4 storage")
        if scaling not in ("floor", "cover"):
            raise ValueError("expected floor or cover scaling")
        n, k = int(x.rows), int(x.columns)
        if min(n, k) <= 0:
            raise ValueError("expected nonempty rows and columns")
        source = x.by_row() if isinstance(x, Coo) else x
        words, factors = _pack(source, storage, scaling)
        return cls(words, factors, n, k, scaling == "cover")

    @property
    def T(self) -> _Transpose:
        """Transpose the logical operand without moving words or scales."""
        return _Transpose(rows=self)

    def __matmul__(self, other: _Transpose) -> Tensor:
        if not isinstance(other, _Transpose):
            raise TypeError("multiply packed rows as a @ b.T")
        y = other.rows
        if self.columns != y.columns or self.dtype is not y.dtype:
            raise ValueError("packed operands require matching inner dimensions and formats")
        return _matmul(
            self.values,
            self.scales,
            self.rows,
            self.columns,
            self.cover,
            y.values,
            y.scales,
            y.rows,
            y.cover,
            y is self,
        )


@value
class _Transpose:
    rows: ScaledRows


@held
def _pack(source: PackedRows, storage: type[Scaled], scaling: str) -> tuple[Tensor, Tensor]:
    n, k = int(source.rows), int(source.columns)
    device = call_device(source.values)
    fmt = storage()
    instruction = _instruction(device, fmt)
    start = perf_counter_ns()
    panels = ceildiv(k, 64)
    rows = ceildiv(n, 64) * 64
    facts: Parameters = []
    group, striped = packing_group(device, panels, True, facts)
    grid = Blocks(rows, ceildiv(panels, group), threads=32 * group)
    cover = scaling == "cover"
    launch, words, factors = scaled_words(source, grid, panels * 64, fmt, cover, False)
    if tracing.active() or active.get() is not None:
        result = ScaledRows(words, factors, n, k, cover)
        facts.extend(packing_parameters(True, group * 64, group, striped, panels, grid))
        facts.extend(
            (
                ("instruction", instruction),
                ("scaling", "amax / 6" if storage is NVFP4 and not cover else scaling),
                ("packing_zero_check", "warp positive-zero bits"),
                ("packing_skip_columns", 32),
                ("row_padding", rows - n),
                ("padding", panels * 64 - k),
                ("output_bytes", structure(result).nbytes),
            )
        )
        _run(start, "pack", (structure(source),), result, facts, replace(launch, prefix="", grid=grid))
    else:
        launch()
    return words, factors


def _instruction(device: Device, fmt: Scaled) -> str:
    target = device.target
    code, bits = (Dtype.F8E4M3FN, 8) if isinstance(fmt, MXFP8) else (Dtype.F4E2M1, 4)
    form = target.matrix_scaled(code, code, fmt.scale, fmt.block[1])
    if (
        not isinstance(target, NV)
        or form is None
        or form.tensor_memory
        or form.code_bits != bits
        or form.depth != PANELS[type(fmt)].depth
    ):
        raise TargetError(
            fmt.name,
            target.arch,
            f"packed rows require native warp FP{bits} matrix instructions",
            "use a supported GPU",
        )
    return form.text


def _run(
    start: int, operation: str, inputs: tuple[Structure, ...], x: ScaledRows, facts: Parameters, launch: Launch
) -> None:
    name = launch.kernel.name
    algorithm = f"pack FP{x.bits} rows" if operation == "pack" else f"packed FP{x.bits} " + operation
    decision = Decision(
        operands=inputs,
        target=x.values.device.target.arch,
        mode="call",
        operation=operation,
        algorithm=algorithm,
        output_dtype=x.dtype.name if operation == "pack" else "f32",
        order=(algorithm,),
        refused=(),
        policy="declared storage",
        implementation=name,
        bodies=(name,),
        parameters=(
            ("storage", x.dtype.name),
            ("code_bits", x.bits),
            ("scale_width", x._panel.fmt.block[1]),
            ("panels", x.panels),
            *word_parameters(x._panel.fmt, ceildiv(x.columns, 64)),
            *facts,
            *launch.parameters(shared=True),
        ),
    )
    with selected(start, decision):
        launch()


@kernel
def _addend(
    c: Matrix[T.f32] | None, out: Matrix[T.f32], beta: T.f32, shift: T.f32, tiles: int, *, upper: bool, add: bool
) -> None:
    p, q = _triangle(T.i64(block.index().x), tiles)
    tid = T.i64(block.thread_rank())
    i, j = p * 16 + tid // 16, q * 16 + tid % 16
    if j <= i and i < out.shape[0]:
        store_symmetric(c, out, i, j, T.f32(0), beta, shift, upper, add)


@held
def gram(
    words: Tensor,
    factors: Tensor,
    n: int,
    k: int,
    cover: bool,
    c: Tensor | None,
    alpha: float,
    beta: float,
    shift: float,
    symmetry: str,
) -> Tensor:
    x = ScaledRows(words, factors, n, k, cover)
    return _multiply(x, None, c, alpha, beta, shift, symmetry)


@held
def _matmul(
    words: Tensor,
    factors: Tensor,
    n: int,
    k: int,
    cover: bool,
    other: Tensor,
    scales: Tensor,
    m: int,
    other_cover: bool,
    same: bool,
) -> Tensor:
    x = ScaledRows(words, factors, n, k, cover)
    y = x if same else ScaledRows(other, scales, m, k, other_cover)
    return _multiply(x, y, None, 1.0, 0.0, 0.0, "lower")


def _multiply(
    x: ScaledRows, y: ScaledRows | None, c: Tensor | None, alpha: float, beta: float, shift: float, symmetry: str
) -> Tensor:
    rhs = x if y is None else y
    same = rhs is x
    n, m = x.rows, rhs.rows
    describe = tracing.active() or active.get() is not None
    start = perf_counter_ns() if describe else 0
    device = call_device(x.values, rhs.values, c)
    fmt = x._panel.fmt
    instruction = _instruction(device, fmt)
    rows, cols, panels = ceildiv(n, 64), ceildiv(m, 64), x.panels
    out = device._empty(T.f32, n, m)
    plain = alpha == 1 and beta == 0 and shift == 0
    schedule: Parameters = []
    height = 32
    if alpha == 0:
        side = ceildiv(n, 16)
        grid = Blocks(side * (side + 1) // 2, threads=256)
        options = (("upper", symmetry == "upper"), ("add", beta != 0))
        stage = Launch("", _addend, (c, out, beta, shift, side), grid, options)
    elif same:
        grid = Blocks(rows * (rows + 1) // 2, threads=128)
        unroll = panel_group(device, fmt, grid.x, panels, "gram", schedule)
        update = (plain, c, alpha, beta, shift, symmetry == "upper", beta != 0)
        dest = gram_output(out, fmt, unroll, plain, schedule)
        stage = Launch("", packed_gram, (x.values, x.scales, dest, rows, panels, unroll, *update), grid)
    else:
        dest, unroll, height = product_output(out, fmt, rows, cols, panels, schedule)
        grid = Blocks(rows * cols // (height // 32), threads=128)
        stage = Launch(
            "",
            packed_product,
            (x.values, x.scales, rhs.values, rhs.scales, dest, rows, cols, panels, unroll, height),
            grid,
        )
    if describe:
        inputs: tuple[Structure, ...] = (structure(x),)
        size = inputs[0].nbytes
        if y is not None:
            right = structure(y)
            inputs += (right,)
            if not same:
                size += right.nbytes
        if c is not None:
            inputs += (structure(c),)
        facts: Parameters = [
            *schedule,
            ("instruction", instruction if alpha else "none"),
            ("read_x", int(alpha != 0)),
            ("compute", fmt.name if alpha else "none"),
            ("accumulation", "f32"),
            ("mapping", "folded lower triangle" if same else "row-major rectangle"),
            *([("tile_side", 64 if alpha else 16)] if same else [("tile_rows", 2 * height), ("tile_columns", 64)]),
            ("warp_tile_rows", height if alpha else 0),
            ("warp_tile_columns", 32 if alpha else 0),
            ("fragment_source", "packed registers" if alpha else "none"),
            ("operand_bytes", size),
            ("workspace_bytes", 0),
            ("packing", "explicit snapshot"),
            ("shared_operand", int(same)),
            ("read_c", int(beta != 0)),
            ("update_mode", "copy" if plain else "affine" if alpha else "addend"),
            ("symmetry", symmetry if same else "none"),
        ]
        _run(start, "syrk" if y is None else "matmul", inputs, x, facts, stage)
    else:
        stage()
    return out
