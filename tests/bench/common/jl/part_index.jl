# Sub-grid position (img, jx, jy, jz) of pixel p, batch major over the sub-grid plane of one image.
@inline function locate(p, plane, sub::Sub)
    img, q = divrem(p, plane)
    jz, qq = divrem(q, Int(sub.dims[1]) * Int(sub.dims[2]))
    jy, jx = divrem(qq, Int(sub.dims[1]))
    return img, jx, jy, jz
end

# Linear index of the padded input at a sub-grid position, channel zero; the reduction table adds the channel and tap offsets.
@inline function input_base(x, sub::Sub, img, jx, jy, jz)
    w, h, d = size(x, 1), size(x, 2), size(x, 3)
    xx, xy, xz = Int(sub.origin[1]) + jx, Int(sub.origin[2]) + jy, Int(sub.origin[3]) + jz
    return xx + w * (xy + h * (xz + d * size(x, 4) * img))
end

# Linear index of the output at a sub-grid position and output channel co.
@inline function output_index(y, sub::Sub, img, jx, jy, jz, co)
    ox = Int(sub.off[1]) + Int(sub.step[1]) * jx
    oy = Int(sub.off[2]) + Int(sub.step[2]) * jy
    oz = Int(sub.off[3]) + Int(sub.step[3]) * jz
    return ox + size(y, 1) * (oy + size(y, 2) * (oz + size(y, 3) * (co + size(y, 4) * img))) + 1
end
