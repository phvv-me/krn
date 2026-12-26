from ... import Kernel, Tensor, items, kernel
from ... import types as T
from .window import Window


@kernel
def forward_index(position: T.i64, tap: T.i64, stride: T.i64, padding: T.i64, dilation: T.i64) -> T.i64:
    return position * stride - padding + tap * dilation


@kernel
def transposed_index(position: T.i64, tap: T.i64, stride: T.i64, padding: T.i64, dilation: T.i64) -> T.i64:
    offset = position + padding - tap * dilation
    return offset // stride if offset % stride == 0 else T.i64(-1)


@kernel
def strided[E: T.fp](
    x: Tensor[E, T.L[6]], w: Tensor[E, T.L[6]], out: Tensor[E, T.L[6]], window: Window, index: Kernel[..., T.Integer]
) -> None:
    """Gather the input corresponding to each output and filter tap. Missing coordinates contribute zero."""
    for image, group, filt, depth, row, col in items(out):
        total = T.f32(0).to(T.acc(out.dtype))
        for channel in range(x.shape[2]):
            for kd in range(w.shape[3]):
                z = index(depth, kd, window.scale_d, window.offset_d, window.dilation_d)
                if z >= 0 and z < x.shape[3]:
                    for kh in range(w.shape[4]):
                        y = index(row, kh, window.scale_h, window.offset_h, window.dilation_h)
                        if y >= 0 and y < x.shape[4]:
                            for kw in range(w.shape[5]):
                                i = index(col, kw, window.scale_w, window.offset_w, window.dilation_w)
                                if i >= 0 and i < x.shape[5]:
                                    sample = x[image, group, channel, z, y, i].to(T.acc(out.dtype))
                                    weight = w[group, filt, channel, kd, kh, kw].to(T.acc(out.dtype))
                                    total += sample * weight
        out[image, group, filt, depth, row, col] = total
