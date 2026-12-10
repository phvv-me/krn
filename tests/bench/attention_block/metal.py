import mlx.core as mx

from tests.bench.attention_block.common import HEAD_WIDTH


def finish(projected, out, *, causal, value=None):
    """Fused attention and output projection on the Metal GPU, returning a completed result."""
    tokens, hidden = projected.shape[0], out.shape[0]
    heads = hidden // HEAD_WIDTH
    if value is None:
        q, k, v = projected.reshape(tokens, 3, heads, HEAD_WIDTH).transpose(1, 2, 0, 3)
    else:
        q, k = projected.reshape(tokens, 2, heads, HEAD_WIDTH).transpose(1, 2, 0, 3)
        v = value.reshape(tokens, heads, HEAD_WIDTH).transpose(1, 0, 2)
    attended = mx.fast.scaled_dot_product_attention(
        q[None], k[None], v[None], scale=HEAD_WIDTH**-0.5, mask="causal" if causal else None
    )
    result = attended.transpose(0, 2, 1, 3).reshape(tokens, hidden) @ out
    mx.eval(result)
    return result
