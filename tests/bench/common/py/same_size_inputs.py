def prepare(dtype, inputs, **params):
    """Prepare packed inputs for a kernel whose output has as many elements as its first input."""
    from tests.bench.common.py.block_operands import prepare_decoded

    return prepare_decoded(dtype, inputs, inputs[0].size)
