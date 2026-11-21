from ...compiler.dtypes import Dtype
from ._operand_sets import ABSOLUTE_RESULT


def absolute_result(dtype: Dtype) -> Dtype:
    return ABSOLUTE_RESULT.get(dtype, dtype)
