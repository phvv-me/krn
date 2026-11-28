# Per reduction index (channel, kernel depth, kernel row, kernel column), in the weights' order: the offset of its input element from the
# first element of its voxel's window, and its depth, row and column offsets (for the bounds test).
function reduction_table(c, kd, kh, kw, width, height, depth_in)
    tab = Matrix{Int32}(undef, 4, c * kd * kh * kw)
    for kg in 0:c * kd * kh * kw - 1
        ch, rest = divrem(kg, kd * kh * kw)
        uz, rest2 = divrem(rest, kh * kw)
        uy, ux = divrem(rest2, kw)
        dz, dy, dx = uz * DILATION[1], uy * DILATION[2], ux * DILATION[3]
        tab[1, kg + 1] = ch * width * height * depth_in + dz * width * height + dy * width + dx
        tab[2, kg + 1] = dz
        tab[3, kg + 1] = dy
        tab[4, kg + 1] = dx
    end
    tab
end
