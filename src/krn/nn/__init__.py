"""Neural network operations on device tensors."""

from ..la.lines.functions import log_softmax, normalize, softmax
from ..ops.attention.call import attention, explain_attention
from ..ops.attention.combine import and_masks, chain_scores, or_masks
from ..ops.attention.inputs import attn
from ..ops.attention.segments import segments
from ..ops.attention.sparse import causal, flex_attention
from ..ops.cross_entropy import cross_entropy

__all__ = [
    "and_masks",
    "attention",
    "attn",
    "causal",
    "chain_scores",
    "cross_entropy",
    "explain_attention",
    "flex_attention",
    "log_softmax",
    "normalize",
    "or_masks",
    "segments",
    "softmax",
]
