from ...compiler.dtypes import Dtype
from ...compiler.ir import TileType, ValueType
from ._operand_sets import Shape


def _lanes(dtype: Dtype, shape: Shape) -> ValueType:
    return TileType(dtype, shape) if shape is not None else dtype
