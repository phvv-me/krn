"""Neural network operations on device tensors."""

from ..la.lines.functions import log_softmax, normalize, softmax
from ..ops.attention.call import attention
from ..ops.attention.masked import attn
from ..ops.attention.sparse import causal

__all__ = ["attention", "attn", "causal", "log_softmax", "normalize", "softmax"]
