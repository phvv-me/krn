"""Shared by 17 Mojo versions of the leaderboard: CHANNELS, PIXELS, axis_taps, out_extent, tap_source."""


comptime PIXELS = 64
comptime CHANNELS = 64

def out_extent(size: Int, kernel: Int, stride: Int, pad: Int, dil: Int, out_pad: Int) -> Int:
    return (size - 1) * stride - 2 * pad + dil * (kernel - 1) + out_pad + 1


def tap_source(o: Int, pad: Int, stride: Int, dil: Int, tap: Int, size: Int) -> Int:
    var t = o + pad - tap * dil
    if t >= 0 and t % stride == 0 and t // stride < size:
        return t // stride
    return -1


def axis_taps(din: Int, dout: Int, stride: Int, pad: Int, dil: Int, k: Int, r: Int) -> List[Int]:
    # [j0, jn, count, u_1, a_1, ...]: the sub-grid start and length of residue r, and the taps (u, a) that reach it
    var x = pad - r
    var j0 = (x + stride - 1) // stride if x >= 0 else -((-x) // stride)
    var last = dout - 1 + pad - r
    var jn = 0
    if last >= 0:
        jn = max(0, last // stride - j0 + 1)
    var info = List[Int]()
    info.append(j0)
    info.append(jn)
    var taps = List[Int]()
    for u in range(k):
        var v = r - u * dil
        if ((v % stride) + stride) % stride == 0:
            taps.append(u)
            taps.append(v // stride)
    info.append(len(taps) // 2)
    for t in range(len(taps)):
        info.append(taps[t])
    return info^
