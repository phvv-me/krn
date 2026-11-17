"""The operations a portable request may rely on: each gives the same bits on every target that has measured its float32
subnormal behavior and does not flush it. Operations absent here (transcendental functions, rsqrt, `fast.*`, tensor-core
accumulation, float atomics, float reductions) are not portable. A NaN's payload and sign are unspecified;
a signed zero is exact."""

from collections.abc import Mapping
from types import MappingProxyType

from krn._internals.dataclass import value
from krn.compiler.dtypes import BF16, F16, F32, F64, Dtype, from_sketch, sint, uint
from krn.errors import SettingError
from krn.types.numbers.floating import FloatingPoint

from .targets import Target

# bfloat16 is portable for the elementwise entries. Portable sums admit f16, f32 and f64 only: a bfloat16 sum would
# share its reference dtype with float32 and needs its own rounding path before it can be admitted.
_FLOAT32 = frozenset({F32})
_FLOATS = frozenset({F16, BF16, F32, F64})
_INTEGERS = frozenset(uint(bits) for bits in (8, 16, 32, 64)) | frozenset(sint(bits) for bits in (8, 16, 32, 64))


@value
class PortableEntry:
    """One operation that is portable for `dtypes`, and where its guarantee comes from."""

    operation: str
    dtypes: frozenset[Dtype]
    source: str

    def covers(self, dtype: Dtype, target: Target) -> bool:
        """True when `dtype` is listed, and for a float the target has measured its denormal behavior and does not flush
        this operation's float32 subnormals. Integer arithmetic has no subnormals to measure."""
        flushes = target.denormal_flushes or {}
        measured = target.denormal_flushes is not None or not dtype.is_float
        return dtype in self.dtypes and measured and self.operation not in flushes


_ENTRIES = (
    PortableEntry(operation="add", dtypes=_FLOAT32, source="IEEE 754 addition, round to nearest even"),
    PortableEntry(operation="sub", dtypes=_FLOAT32, source="IEEE 754 subtraction, round to nearest even"),
    PortableEntry(operation="mul", dtypes=_FLOAT32, source="IEEE 754 multiplication, round to nearest even"),
    PortableEntry(operation="div", dtypes=_FLOAT32, source="IEEE 754 division, round to nearest even"),
    PortableEntry(operation="sqrt", dtypes=_FLOAT32, source="IEEE 754 square root, round to nearest even"),
    PortableEntry(operation="fma", dtypes=_FLOAT32, source="IEEE 754 fused multiply-add, one rounding"),
    PortableEntry(operation="neg", dtypes=_FLOATS, source="sign flip, exact"),
    PortableEntry(operation="abs", dtypes=_FLOATS, source="sign clear, exact"),
    PortableEntry(operation="compare", dtypes=_FLOAT32, source="IEEE 754 ordered comparisons"),
    PortableEntry(operation="minimum", dtypes=_FLOAT32, source="NaN-propagating minimum"),
    PortableEntry(operation="maximum", dtypes=_FLOAT32, source="NaN-propagating maximum"),
    PortableEntry(operation="convert", dtypes=_FLOATS, source="round-to-nearest-even conversion among the floats"),
    PortableEntry(operation="integer", dtypes=_INTEGERS, source="checked integer arithmetic"),
)
PORTABLE: Mapping[str, PortableEntry] = MappingProxyType({entry.operation: entry for entry in _ENTRIES})


@value
class Portable:
    """The set a portable request repeats its bits on: the architectures `targets`, each measured, the float types
    `dtypes` (krn types such as `T.f32`), and the names of `PORTABLE` that `operations` may use when given. Integer
    arithmetic is exact on every target, so only float types are named."""

    targets: tuple[str, ...]
    dtypes: tuple[type[FloatingPoint], ...]
    operations: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.targets or not self.dtypes:
            raise SettingError("numerics.portable", str(self), "at least one target and one float dtype")
        for arch in self.targets:
            try:
                Target.of(arch)
            except KeyError:
                raise SettingError("numerics.portable.targets", arch, "a known target architecture") from None
        if self.operations is not None and (unknown := set(self.operations) - PORTABLE.keys()):
            raise SettingError("numerics.portable.operations", ", ".join(sorted(unknown)), "names of PORTABLE")
        try:
            floats = self.float_types
        except TypeError:
            raise SettingError("numerics.portable.dtypes", str(self.dtypes), "float types such as T.f32") from None
        if not all(dtype.is_float for dtype in floats):
            raise SettingError("numerics.portable.dtypes", str(self.dtypes), "float types such as T.f32")

    @property
    def float_types(self) -> frozenset[Dtype]:
        """The compiler dtypes of `dtypes`."""
        return frozenset(from_sketch(sketch) for sketch in self.dtypes)
