# Without padding every window lies inside the volume, so the gather is one table load and one add; padded geometry tests the bounds.
@inline function gather(x, tab, kg, base, iz0, iy0, ix0, width, height, depth_in)
    if PADDING[1] == 0 && PADDING[2] == 0 && PADDING[3] == 0
        return @inbounds(x[base + tab[1, kg + 1] + 1])
    end
    iz = iz0 + tab[2, kg + 1]
    iy = iy0 + tab[3, kg + 1]
    ix = ix0 + tab[4, kg + 1]
    return 0 <= iz < depth_in && 0 <= iy < height && 0 <= ix < width ? @inbounds(x[base + tab[1, kg + 1] + 1]) : 0f0
end
