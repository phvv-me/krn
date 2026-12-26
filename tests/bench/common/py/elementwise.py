def prepare(dtype, inputs, **params):
    from tests.bench.common.py.block_operands import prepare_inputs

    (x,) = inputs
    return prepare_inputs(dtype, inputs, x.size)


def check_packed(data, bench, device, fn):
    import krn
    from krn import T
    from tests.bench.common.py.block_operands import scaled_each

    (operand,) = data.encoded
    buffers = [krn.tensor(x, device=device) for x in (operand.codes, operand.scales, operand.table)]
    (x,) = data.inputs
    y = krn.empty(x.size, dtype=T.f32, device=device)
    bench(scaled_each)(*buffers, y, fn, operand.bits, operand.block, float(operand.tensor_scale))
    data.check(y.numpy().reshape(x.shape))


def check_each(data, bench, device, fn):
    import krn
    from krn import T
    from krn.ops.maps import each

    if data.encoded:
        check_packed(data, bench, device, fn)
        return
    (x,) = data.inputs
    held = krn.tensor(x, device=device).reshape(-1)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each)(held, y, fn=fn, acc=T.f32)
    data.check(y.numpy().reshape(x.shape))
