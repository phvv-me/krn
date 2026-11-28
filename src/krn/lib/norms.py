from .. import block_op, kernel, math


@block_op(kind="reduce")
def rms(b):
    return math.sqrt((b * b).mean(axis=0, keepdims=True).mean(axis=1, keepdims=True))


@block_op(kind="reduce")
def l1(b):
    return math.abs(b).sum(axis=0, keepdims=True).sum(axis=1, keepdims=True)


@block_op(kind="reduce")
def l2(b):
    return math.sqrt((b * b).sum(axis=0, keepdims=True).sum(axis=1, keepdims=True))


@block_op(kind="reduce")
def frobenius(b):
    return math.sqrt((b * b).sum(axis=0, keepdims=True).sum(axis=1, keepdims=True))


@kernel
def group_norm(b):
    return (b - b.mean(axis=0, keepdims=True).mean(axis=1, keepdims=True)) / math.sqrt(
        (
            (b - b.mean(axis=0, keepdims=True).mean(axis=1, keepdims=True))
            * (b - b.mean(axis=0, keepdims=True).mean(axis=1, keepdims=True))
        )
        .mean(axis=0, keepdims=True)
        .mean(axis=1, keepdims=True)
        + 1e-5
    )


@kernel
def instance_norm(b):
    return (b - b.mean(axis=1, keepdims=True)) / math.sqrt(
        ((b - b.mean(axis=1, keepdims=True)) * (b - b.mean(axis=1, keepdims=True))).mean(axis=1, keepdims=True) + 1e-5
    )


@kernel
def batch_norm(b):
    return (b - b.mean(axis=0, keepdims=True)) / math.sqrt(
        ((b - b.mean(axis=0, keepdims=True)) * (b - b.mean(axis=0, keepdims=True))).mean(axis=0, keepdims=True) + 1e-5
    )
